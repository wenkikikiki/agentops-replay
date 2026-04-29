from __future__ import annotations

import os
import shutil
from collections.abc import Iterable
from pathlib import Path
from uuid import UUID

from agentops.runs.checkpoints import GitCheckpointManager
from agentops.runs.records import CheckpointRecord
from agentops.runs.run_manager import RunManager

IGNORED_WORKSPACE_NAMES = {
    ".agentops",
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "node_modules",
}


class WorkspaceCopyError(RuntimeError):
    pass


class WorkspacePathError(ValueError):
    def __init__(self, path: Path, workspace_repo: Path) -> None:
        super().__init__(f"path {path} is outside workspace repo {workspace_repo}")
        self.path = path
        self.workspace_repo = workspace_repo


class WorkspaceManager:
    def __init__(self, run_manager: RunManager) -> None:
        self.run_manager = run_manager

    def copy_source_repo(self, *, source_repo: Path, run_id: UUID) -> Path:
        source_repo = source_repo.resolve()
        workspace_repo = self._safe_workspace_repo_path(run_id)
        if source_repo == workspace_repo.resolve():
            msg = "source repo and workspace repo must be different paths"
            raise WorkspaceCopyError(msg)
        if not source_repo.is_dir():
            msg = f"source repo does not exist: {source_repo}"
            raise WorkspaceCopyError(msg)
        if any(workspace_repo.iterdir()):
            msg = f"workspace repo is not empty: {workspace_repo}"
            raise WorkspaceCopyError(msg)
        self._reject_symlinks(source_repo)
        shutil.copytree(
            source_repo,
            workspace_repo,
            dirs_exist_ok=True,
            ignore=self._ignore_names,
            symlinks=True,
        )
        return workspace_repo

    @staticmethod
    def _ignore_names(_directory: str, names: list[str]) -> set[str]:
        return {name for name in names if name in IGNORED_WORKSPACE_NAMES}

    @staticmethod
    def _reject_symlinks(source_repo: Path) -> None:
        for root, directories, files in os.walk(source_repo):
            root_path = Path(root)
            directories[:] = [
                directory for directory in directories if directory not in IGNORED_WORKSPACE_NAMES
            ]
            copied_files = [
                file_name for file_name in files if file_name not in IGNORED_WORKSPACE_NAMES
            ]
            for name in [*directories, *copied_files]:
                path = root_path / name
                if path.is_symlink():
                    msg = f"source repo contains unsupported symlink: {path}"
                    raise WorkspaceCopyError(msg)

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
            msg = (
                "workspace repo must be a real directory under "
                f"{self.run_manager.runs_root}: {workspace_repo}"
            )
            raise WorkspaceCopyError(msg)
        return workspace_repo


class CheckpointingFileWriter:
    def __init__(self, run_manager: RunManager, checkpoint_manager: GitCheckpointManager) -> None:
        self.run_manager = run_manager
        self.checkpoint_manager = checkpoint_manager

    def write_text(
        self,
        *,
        run_id: UUID,
        relative_path: Path,
        content: str,
    ) -> CheckpointRecord:
        destination = self._resolve_workspace_file(run_id, relative_path)
        checkpoint = self.checkpoint_manager.create_checkpoint(run_id)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
        return checkpoint

    def _resolve_workspace_file(self, run_id: UUID, relative_path: Path) -> Path:
        workspace_repo = self.run_manager.workspace_repo_path(run_id).resolve()
        destination = (workspace_repo / relative_path).resolve(strict=False)
        if not _is_relative_to(destination, workspace_repo):
            raise WorkspacePathError(destination, workspace_repo)
        return destination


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


def _absolute_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return Path.cwd() / path


def should_ignore_workspace_name(
    name: str, ignored_names: Iterable[str] = IGNORED_WORKSPACE_NAMES
) -> bool:
    return name in ignored_names
