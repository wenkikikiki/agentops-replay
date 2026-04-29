from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

from agentops.runs.run_manager import RunManager
from agentops.runtime.sbx_backend import (
    SBX_COMMAND_TIMEOUT_SECONDS,
    RelativeWorkspacePathError,
    SbxBackendError,
    SbxCommandError,
    SbxCommandRunner,
    SbxSandboxBackend,
)


class SbxDiagnosticError(RuntimeError):
    pass


@dataclass(frozen=True)
class SbxDoctorReport:
    run_id: UUID
    workspace_path: Path
    sandbox_name: str


@dataclass(frozen=True)
class SbxSmokeReport:
    run_id: UUID
    workspace_repo_path: Path
    sandbox_name: str
    smoke_file: Path


def run_sbx_doctor(
    root: Path,
    *,
    runner: SbxCommandRunner | None = None,
    backend_name: str = "sbx",
) -> SbxDoctorReport:
    if backend_name != "sbx":
        msg = f"runtime/eval mode requires sandbox backend 'sbx', got {backend_name}"
        raise SbxDiagnosticError(msg)
    run_id = uuid4()
    workspace_path = (root / ".agentops" / "doctor" / str(run_id) / "workspace").resolve()
    workspace_repo_path = workspace_path / "repo"
    workspace_repo_path.mkdir(parents=True, exist_ok=True)
    if not workspace_path.is_absolute():
        raise SbxDiagnosticError(f"workspace path is not absolute: {workspace_path}")

    backend = SbxSandboxBackend(runner=runner)
    handle = None
    sandbox_name = SbxSandboxBackend.sandbox_name(run_id)
    create_attempted = False
    diagnostic_error: SbxDiagnosticError | None = None
    try:
        backend._run_required(["sbx", "version"], timeout_seconds=SBX_COMMAND_TIMEOUT_SECONDS)
        create_attempted = True
        handle = backend.create(run_id, workspace_path)
        result = backend.exec(handle.name, ["pwd"], str(workspace_repo_path), timeout_seconds=30)
        if result.exit_code != 0:
            msg = f"sbx exec failed with exit code {result.exit_code}: {result.stderr}"
            diagnostic_error = SbxDiagnosticError(msg)
    except (SbxBackendError, SbxCommandError, RelativeWorkspacePathError) as exc:
        diagnostic_error = SbxDiagnosticError(str(exc))
    finally:
        if handle is not None:
            _remove_or_raise_diagnostic(backend, handle.name, diagnostic_error)
        elif diagnostic_error is not None and create_attempted:
            _remove_or_raise_diagnostic(backend, sandbox_name, diagnostic_error)
    if diagnostic_error is not None:
        raise diagnostic_error
    if handle is None:
        raise SbxDiagnosticError("sbx doctor did not create a sandbox")
    return SbxDoctorReport(run_id=run_id, workspace_path=workspace_path, sandbox_name=handle.name)


def run_sbx_smoke(
    root: Path,
    *,
    runner: SbxCommandRunner | None = None,
) -> SbxSmokeReport:
    run_manager = RunManager(root.resolve() / ".agentops" / "runs")
    record = run_manager.create_run(
        task_id="sbx_smoke",
        sandbox_backend="sbx",
        retrieval_mode="none",
    )
    workspace_path = run_manager.run_dir(record.run_id) / "workspace"
    workspace_repo_path = run_manager.workspace_repo_path(record.run_id)
    backend = SbxSandboxBackend(runner=runner)
    handle = None
    sandbox_name = SbxSandboxBackend.sandbox_name(record.run_id)
    create_attempted = False
    smoke_file = workspace_repo_path / ".agentops_sbx_smoke"
    diagnostic_error: SbxDiagnosticError | None = None
    try:
        create_attempted = True
        handle = backend.create(record.run_id, workspace_path)
        pwd_result = backend.exec(
            handle.name, ["pwd"], str(workspace_repo_path), timeout_seconds=30
        )
        if pwd_result.exit_code != 0:
            msg = f"sbx smoke pwd failed with exit code {pwd_result.exit_code}: {pwd_result.stderr}"
            diagnostic_error = SbxDiagnosticError(msg)
        expected_pwd = str(workspace_repo_path)
        if diagnostic_error is None and pwd_result.stdout.strip() != expected_pwd:
            msg = f"sbx smoke pwd returned {pwd_result.stdout.strip()!r}, expected {expected_pwd!r}"
            diagnostic_error = SbxDiagnosticError(msg)
        if diagnostic_error is None:
            write_result = backend.exec(
                handle.name,
                ["printf agentops-sbx-smoke > .agentops_sbx_smoke"],
                str(workspace_repo_path),
                timeout_seconds=30,
            )
            if write_result.exit_code != 0:
                msg = (
                    f"sbx smoke write failed with exit code {write_result.exit_code}: "
                    f"{write_result.stderr}"
                )
                diagnostic_error = SbxDiagnosticError(msg)
        if diagnostic_error is None and (
            not smoke_file.exists()
            or smoke_file.read_text(encoding="utf-8") != "agentops-sbx-smoke"
        ):
            msg = f"sbx smoke marker was not written to host workspace: {smoke_file}"
            diagnostic_error = SbxDiagnosticError(msg)
    except SbxBackendError as exc:
        diagnostic_error = SbxDiagnosticError(str(exc))
    finally:
        if handle is not None:
            _remove_or_raise_diagnostic(backend, handle.name, diagnostic_error)
        elif diagnostic_error is not None and create_attempted:
            _remove_or_raise_diagnostic(backend, sandbox_name, diagnostic_error)
    if diagnostic_error is not None:
        raise diagnostic_error
    if handle is None:
        raise SbxDiagnosticError("sbx smoke did not create a sandbox")
    return SbxSmokeReport(
        run_id=record.run_id,
        workspace_repo_path=workspace_repo_path,
        sandbox_name=handle.name,
        smoke_file=smoke_file,
    )


def _remove_or_raise_diagnostic(
    backend: SbxSandboxBackend,
    sandbox_name: str,
    existing_error: SbxDiagnosticError | None,
) -> None:
    try:
        if sandbox_name in backend.handles:
            backend.remove(sandbox_name)
        else:
            backend._run_required(
                ["sbx", "rm", sandbox_name],
                timeout_seconds=SBX_COMMAND_TIMEOUT_SECONDS,
            )
    except SbxBackendError as exc:
        if existing_error is not None:
            existing_error.add_note(f"Cleanup also failed: {exc}")
            return
        raise SbxDiagnosticError(f"sbx cleanup failed: {exc}") from exc
