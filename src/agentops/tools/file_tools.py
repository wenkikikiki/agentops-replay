from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from agentops.runs.checkpoints import GitCheckpointManager
from agentops.runs.records import CheckpointRecord
from agentops.runs.run_manager import RunManager
from agentops.runs.traces import TraceRecorder
from agentops.runs.workspace import WorkspacePathError
from agentops.tools.registry import ToolRunMismatchError


class PatchApplicationError(ValueError):
    pass


@dataclass(frozen=True)
class TextPatch:
    relative_path: Path
    old_text: str
    new_text: str


class WorkspaceFileTools:
    def __init__(
        self,
        *,
        run_manager: RunManager,
        checkpoint_manager: GitCheckpointManager,
        trace_recorder: TraceRecorder,
    ) -> None:
        self.run_manager = run_manager
        self.checkpoint_manager = checkpoint_manager
        self.trace_recorder = trace_recorder
        if checkpoint_manager.run_manager.runs_root.resolve(
            strict=False
        ) != run_manager.runs_root.resolve(strict=False):
            msg = "checkpoint manager and file tools must use the same runs root"
            raise ToolRunMismatchError(msg)

    def read_file(self, *, run_id: UUID, relative_path: Path) -> str:
        self._ensure_run_identity(run_id)
        file_path = self._resolve_workspace_file(run_id, relative_path)
        content = file_path.read_text(encoding="utf-8")
        self.trace_recorder.append_event(
            event_kind="tool_read",
            payload={"tool": "read_file", "path": relative_path.as_posix()},
        )
        return content

    def write_file(
        self,
        *,
        run_id: UUID,
        relative_path: Path,
        content: str,
    ) -> CheckpointRecord:
        self._ensure_run_identity(run_id)
        file_path = self._resolve_workspace_file(run_id, relative_path)
        checkpoint = self._checkpoint_for_tool(run_id, "write_file")
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        self._trace_mutation(
            tool_name="write_file",
            relative_path=relative_path,
            checkpoint=checkpoint,
        )
        return checkpoint

    def apply_patch(self, *, run_id: UUID, patch: TextPatch) -> CheckpointRecord:
        self._ensure_run_identity(run_id)
        file_path = self._resolve_workspace_file(run_id, patch.relative_path)
        original = file_path.read_text(encoding="utf-8")
        occurrences = original.count(patch.old_text)
        if occurrences != 1:
            msg = f"patch old_text must match exactly once; found {occurrences}"
            raise PatchApplicationError(msg)
        checkpoint = self._checkpoint_for_tool(run_id, "apply_patch")
        file_path.write_text(original.replace(patch.old_text, patch.new_text, 1), encoding="utf-8")
        self._trace_mutation(
            tool_name="apply_patch",
            relative_path=patch.relative_path,
            checkpoint=checkpoint,
        )
        return checkpoint

    def _checkpoint_for_tool(self, run_id: UUID, tool_name: str) -> CheckpointRecord:
        checkpoint = self.checkpoint_manager.create_checkpoint(run_id)
        self.trace_recorder.append_event(
            event_kind="checkpoint_created",
            checkpoint_id=checkpoint.checkpoint_id,
            payload={
                "tool": tool_name,
                "checkpoint_id": str(checkpoint.checkpoint_id),
                "git_commit": checkpoint.git_commit,
            },
        )
        return checkpoint

    def _trace_mutation(
        self, *, tool_name: str, relative_path: Path, checkpoint: CheckpointRecord
    ) -> None:
        self.trace_recorder.append_event(
            event_kind="tool_mutation",
            checkpoint_id=checkpoint.checkpoint_id,
            payload={
                "tool": tool_name,
                "path": relative_path.as_posix(),
                "checkpoint_id": str(checkpoint.checkpoint_id),
            },
        )

    def _resolve_workspace_file(self, run_id: UUID, relative_path: Path) -> Path:
        workspace_repo = self._safe_workspace_repo_path(run_id)
        if relative_path.is_absolute() or ".." in relative_path.parts or relative_path == Path():
            raise WorkspacePathError(relative_path, workspace_repo)
        destination = workspace_repo / relative_path
        _ensure_no_symlink_components(destination, workspace_repo)
        if not _is_relative_to(destination.resolve(strict=False), workspace_repo.resolve()):
            raise WorkspacePathError(destination, workspace_repo)
        return destination

    def _ensure_run_identity(self, run_id: UUID) -> None:
        if self.trace_recorder.run_id != run_id:
            msg = f"trace recorder run_id {self.trace_recorder.run_id} does not match {run_id}"
            raise ToolRunMismatchError(msg)
        expected_trace_path = self.run_manager.traces_path(run_id)
        if self.trace_recorder.trace_path.resolve(strict=False) != expected_trace_path.resolve(
            strict=False
        ):
            msg = (
                f"trace path {self.trace_recorder.trace_path} does not match {expected_trace_path}"
            )
            raise ToolRunMismatchError(msg)

    def _safe_workspace_repo_path(self, run_id: UUID) -> Path:
        workspace_repo = self.run_manager.workspace_repo_path(run_id)
        resolved_repo = workspace_repo.resolve(strict=False)
        resolved_runs_root = self.run_manager.runs_root.resolve(strict=False)
        if (
            workspace_repo.is_symlink()
            or not workspace_repo.is_dir()
            or not _is_relative_to(resolved_repo, resolved_runs_root)
            or _has_symlink_component(workspace_repo, self.run_manager.runs_root)
        ):
            raise WorkspacePathError(workspace_repo, self.run_manager.runs_root)
        return workspace_repo


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _has_symlink_component(path: Path, root: Path) -> bool:
    absolute_path = _absolute_path(path)
    absolute_root = _absolute_path(root)
    try:
        relative_parts = absolute_path.relative_to(absolute_root).parts
    except ValueError:
        return True
    current_path = absolute_root
    for part in relative_parts:
        current_path /= part
        if current_path.is_symlink():
            return True
    return False


def _ensure_no_symlink_components(path: Path, root: Path) -> None:
    absolute_path = _absolute_path(path)
    absolute_root = _absolute_path(root)
    try:
        relative_parts = absolute_path.relative_to(absolute_root).parts
    except ValueError as exc:
        raise WorkspacePathError(path, root) from exc
    current_path = absolute_root
    for part in relative_parts:
        current_path /= part
        if current_path.is_symlink():
            raise WorkspacePathError(path, root)


def _absolute_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return Path.cwd() / path
