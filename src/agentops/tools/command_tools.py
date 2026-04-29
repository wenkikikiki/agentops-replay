from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from uuid import UUID

from agentops.runs.checkpoints import GitCheckpointManager
from agentops.runs.records import CheckpointRecord
from agentops.runs.traces import TraceRecorder
from agentops.runtime.command_result import CommandResult
from agentops.runtime.sandbox_backend import SandboxBackend, SandboxHandle
from agentops.tools.registry import ToolRunMismatchError

DOCKER_SOCKET_FILE = "docker.sock"
DOCKER_SOCKET_PATH = "/".join(["", "var", "run", DOCKER_SOCKET_FILE])
FORBIDDEN_COMMAND_FRAGMENTS = (DOCKER_SOCKET_PATH, DOCKER_SOCKET_FILE)
DOCKER_COMMAND = "docker"
DOCKER_RUN_POLICY_NAME = "-".join([DOCKER_COMMAND, "run"])
SHELL_EXECUTABLES = frozenset({"bash", "busybox", "dash", "fish", "ksh", "sh", "zsh"})
WRAPPER_EXECUTABLES = frozenset({"env", "find", "xargs"})
INLINE_INTERPRETERS = frozenset({"awk", "lua", "node", "perl", "php", "ruby"})
PYTHON_EXECUTABLE = "python"
SIMPLE_COMMAND_TOKEN = re.compile(r"^[A-Za-z0-9_./:+@%=-]+$")


class CommandPolicyError(ValueError):
    pass


@dataclass(frozen=True)
class SandboxCommandRequest:
    run_id: UUID
    handle: SandboxHandle
    command: list[str]
    cwd: str
    timeout_seconds: int


class SandboxCommandTool:
    def __init__(
        self,
        *,
        backend: SandboxBackend,
        checkpoint_manager: GitCheckpointManager,
        trace_recorder: TraceRecorder,
    ) -> None:
        self.backend = backend
        self.checkpoint_manager = checkpoint_manager
        self.trace_recorder = trace_recorder

    def run_command(self, request: SandboxCommandRequest) -> CommandResult:
        self._ensure_run_identity(request)
        _validate_command_policy(request.command)
        checkpoint = self._checkpoint_for_command(request.run_id)
        result = self.backend.exec(
            sandbox_name=request.handle.name,
            command=request.command,
            cwd=request.cwd,
            timeout_seconds=request.timeout_seconds,
        )
        result = result.model_copy(update={"checkpoint_id": checkpoint.checkpoint_id})
        self.trace_recorder.append_event(
            event_kind="command_finished",
            checkpoint_id=checkpoint.checkpoint_id,
            payload={
                "tool": "run_command",
                "result": result.model_dump(mode="json"),
                "checkpointed": True,
            },
        )
        return result

    def _ensure_run_identity(self, request: SandboxCommandRequest) -> None:
        if request.handle.run_id != request.run_id:
            msg = f"sandbox handle run_id {request.handle.run_id} does not match {request.run_id}"
            raise ToolRunMismatchError(msg)
        if self.trace_recorder.run_id != request.run_id:
            msg = (
                f"trace recorder run_id {self.trace_recorder.run_id} "
                f"does not match {request.run_id}"
            )
            raise ToolRunMismatchError(msg)
        expected_trace_path = self.checkpoint_manager.run_manager.traces_path(request.run_id)
        if self.trace_recorder.trace_path.resolve(strict=False) != expected_trace_path.resolve(
            strict=False
        ):
            msg = (
                f"trace path {self.trace_recorder.trace_path} does not match {expected_trace_path}"
            )
            raise ToolRunMismatchError(msg)
        expected_workspace = (
            self.checkpoint_manager.run_manager.run_dir(request.run_id) / "workspace"
        )
        if request.handle.workspace_path.resolve(strict=False) != expected_workspace.resolve(
            strict=False
        ):
            msg = (
                f"sandbox workspace {request.handle.workspace_path} "
                f"does not match {expected_workspace}"
            )
            raise ToolRunMismatchError(msg)

    def _checkpoint_for_command(self, run_id: UUID) -> CheckpointRecord:
        checkpoint = self.checkpoint_manager.create_checkpoint(run_id)
        self.trace_recorder.append_event(
            event_kind="checkpoint_created",
            checkpoint_id=checkpoint.checkpoint_id,
            payload={
                "tool": "run_command",
                "checkpoint_id": str(checkpoint.checkpoint_id),
                "git_commit": checkpoint.git_commit,
            },
        )
        return checkpoint


def _validate_command_policy(command: list[str]) -> None:
    if not command:
        msg = "sandbox command must not be empty"
        raise CommandPolicyError(msg)
    if _uses_shell_command_form(command):
        msg = "shell command forms are not allowed for policy-gated sandbox commands"
        raise CommandPolicyError(msg)
    if _uses_wrapper_or_inline_interpreter(command):
        msg = "wrapper and inline interpreter command forms are not allowed"
        raise CommandPolicyError(msg)
    command_text = " ".join(command)
    if any(fragment in command_text for fragment in FORBIDDEN_COMMAND_FRAGMENTS):
        msg = "mounting the host Docker socket is forbidden"
        raise CommandPolicyError(msg)
    if _contains_docker_cli(command):
        msg = f"{DOCKER_RUN_POLICY_NAME} is not a valid AgentOps sandbox backend path"
        raise CommandPolicyError(msg)
    if not _is_supported_command_shape(command):
        msg = "unsupported sandbox command shape"
        raise CommandPolicyError(msg)


def _contains_docker_cli(command: list[str]) -> bool:
    return any(_token_is_docker_cli(token) for token in _command_tokens(command))


def _uses_shell_command_form(command: list[str]) -> bool:
    if len(command) == 1 and SIMPLE_COMMAND_TOKEN.fullmatch(command[0]) is None:
        return True
    return any(token.rsplit("/", maxsplit=1)[-1] in SHELL_EXECUTABLES for token in command)


def _uses_wrapper_or_inline_interpreter(command: list[str]) -> bool:
    executable = command[0].rsplit("/", maxsplit=1)[-1]
    if executable in WRAPPER_EXECUTABLES or executable in INLINE_INTERPRETERS:
        return True
    if command[0] == PYTHON_EXECUTABLE:
        return not _python_command_is_allowed(command)
    return False


def _is_supported_command_shape(command: list[str]) -> bool:
    return command[0] == PYTHON_EXECUTABLE and _python_command_is_allowed(command)


def _python_command_is_allowed(command: list[str]) -> bool:
    return command[1:] in (["--version"], ["-V"])


def _command_tokens(command: list[str]) -> tuple[str, ...]:
    tokens: list[str] = []
    for argument in [*command, " ".join(command)]:
        try:
            tokens.extend(shlex.split(argument, posix=True))
        except ValueError:
            tokens.extend(argument.split())
    return tuple(tokens)


def _token_is_docker_cli(token: str) -> bool:
    return token.rsplit("/", maxsplit=1)[-1] == DOCKER_COMMAND
