from __future__ import annotations

import json
import os
import shutil
import stat

# Bandit suppression rationale: subprocess is required to invoke git with shell disabled.
import subprocess  # nosec B404
import tempfile
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from agentops.runs.records import CheckpointRecord
from agentops.runs.run_manager import RunManager


class GitCommandError(RuntimeError):
    def __init__(
        self, args: list[str], cwd: Path, stdout: str, stderr: str, returncode: int
    ) -> None:
        super().__init__(
            f"git command failed with exit code {returncode}: {' '.join(args)}\n"
            f"cwd: {cwd}\nstdout: {stdout}\nstderr: {stderr}"
        )
        self.command_args = args
        self.cwd = cwd
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


class UnsafeWorkspaceRepoError(RuntimeError):
    def __init__(self, repo_path: Path, runs_root: Path) -> None:
        super().__init__(f"workspace repo must be a real directory under {runs_root}: {repo_path}")
        self.repo_path = repo_path
        self.runs_root = runs_root


class NestedGitRepoError(RuntimeError):
    def __init__(self, nested_git_path: Path, repo_path: Path) -> None:
        super().__init__(
            f"nested git repositories cannot be checkpointed exactly: {nested_git_path}"
        )
        self.nested_git_path = nested_git_path
        self.repo_path = repo_path


class UnsupportedWorkspaceEntryError(RuntimeError):
    def __init__(self, entry_path: Path, repo_path: Path) -> None:
        super().__init__(f"unsupported workspace entry cannot be checkpointed: {entry_path}")
        self.entry_path = entry_path
        self.repo_path = repo_path


@dataclass(frozen=True)
class CheckpointPaths:
    checkpoint_dir: Path
    bundle_path: Path
    metadata_path: Path


class GitCheckpointManager:
    def __init__(self, run_manager: RunManager) -> None:
        self.run_manager = run_manager

    def init_repo(self, run_id: UUID) -> None:
        repo_path = self._safe_workspace_repo_path(run_id)
        self._ensure_no_git_indirection(repo_path, allow_missing=True)
        self._ensure_no_nested_git_repos(repo_path)
        _run_git(repo_path, ["init"])
        self._ensure_workspace_git_dir(repo_path)
        _run_git(repo_path, ["config", "user.name", "AgentOps Replay"])
        _run_git(repo_path, ["config", "user.email", "agentops-replay@example.invalid"])
        self._commit_all(repo_path, "agentops initial workspace")

    def create_checkpoint(self, run_id: UUID) -> CheckpointRecord:
        repo_path = self._safe_workspace_repo_path(run_id)
        git_dir = repo_path / ".git"
        if git_dir.exists() or git_dir.is_symlink():
            self._ensure_workspace_git_dir(repo_path)
        else:
            self.init_repo(run_id)
        self._ensure_no_nested_git_repos(repo_path)
        checkpoint_seq = self._next_checkpoint_seq(run_id)
        parent = self._latest_checkpoint(run_id)
        self._commit_all(repo_path, f"agentops checkpoint {checkpoint_seq}")
        git_commit = _run_git(repo_path, ["rev-parse", "HEAD"]).stdout.strip()
        record = CheckpointRecord(
            run_id=run_id,
            parent_checkpoint_id=parent.checkpoint_id if parent is not None else None,
            checkpoint_seq=checkpoint_seq,
            git_commit=git_commit,
            empty_directories=tuple(_empty_workspace_dirs(repo_path)),
        )
        paths = self._paths_for(record)
        paths.checkpoint_dir.mkdir(parents=True, exist_ok=False)
        _run_git(repo_path, ["bundle", "create", str(paths.bundle_path), "HEAD"])
        paths.metadata_path.write_text(f"{record.model_dump_json(indent=2)}\n", encoding="utf-8")
        return record

    def restore_checkpoint(self, record: CheckpointRecord) -> None:
        repo_path = self._safe_workspace_repo_path(record.run_id)
        _validate_empty_directory_names(record.empty_directories, repo_path)
        self._ensure_workspace_git_dir(repo_path)
        _materialize_commit_tree(repo_path, record.git_commit, record.empty_directories)
        _set_head_commit(repo_path, record.git_commit)
        _reset_index_to_commit(repo_path, record.git_commit)

    def fork_checkpoint(self, record: CheckpointRecord, target_run_id: UUID) -> Path:
        paths = self._paths_for(record)
        target_repo = self.run_manager.workspace_repo_path(target_run_id)
        _ensure_path_under_runs_root(target_repo, self.run_manager.runs_root)
        _validate_empty_directory_names(record.empty_directories, target_repo)
        if target_repo.exists() and target_repo.is_symlink():
            raise UnsafeWorkspaceRepoError(target_repo, self.run_manager.runs_root)
        target_repo.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".agentops-fork-",
            dir=target_repo.parent,
        ) as temp_dir:
            temp_repo = Path(temp_dir) / "repo"
            _run_git(
                target_repo.parent,
                ["clone", "--no-checkout", str(paths.bundle_path), str(temp_repo)],
            )
            self._ensure_workspace_git_dir(temp_repo)
            _materialize_commit_tree(temp_repo, record.git_commit, record.empty_directories)
            _set_head_commit(temp_repo, record.git_commit)
            _reset_index_to_commit(temp_repo, record.git_commit)
            _run_git(temp_repo, ["config", "user.name", "AgentOps Replay"])
            _run_git(temp_repo, ["config", "user.email", "agentops-replay@example.invalid"])
            if target_repo.exists():
                shutil.rmtree(target_repo)
            temp_repo.rename(target_repo)
        return target_repo

    def materialize_checkpoint_snapshot(self, record: CheckpointRecord, target_repo: Path) -> Path:
        paths = self._paths_for(record)
        _validate_empty_directory_names(record.empty_directories, target_repo)
        if target_repo.exists() or target_repo.is_symlink():
            raise UnsafeWorkspaceRepoError(target_repo, self.run_manager.runs_root)
        target_repo.parent.mkdir(parents=True, exist_ok=True)
        _run_git(
            target_repo.parent,
            ["clone", "--no-checkout", str(paths.bundle_path), str(target_repo)],
        )
        self._ensure_workspace_git_dir(target_repo)
        _materialize_commit_tree(target_repo, record.git_commit, record.empty_directories)
        _set_head_commit(target_repo, record.git_commit)
        _reset_index_to_commit(target_repo, record.git_commit)
        return target_repo

    def load_checkpoint(self, run_id: UUID, checkpoint_id: UUID) -> CheckpointRecord:
        for metadata_path in self.run_manager.checkpoints_dir(run_id).glob("*/metadata.json"):
            record = CheckpointRecord.model_validate_json(metadata_path.read_text(encoding="utf-8"))
            if record.checkpoint_id == checkpoint_id:
                return record
        msg = f"checkpoint {checkpoint_id} not found for run {run_id}"
        raise FileNotFoundError(msg)

    def list_checkpoints(self, run_id: UUID) -> list[CheckpointRecord]:
        return sorted(self._checkpoint_records(run_id), key=lambda record: record.checkpoint_seq)

    def diff_between_checkpoints(
        self,
        *,
        base: CheckpointRecord,
        target: CheckpointRecord,
    ) -> str:
        if base.run_id != target.run_id:
            msg = "checkpoint diff requires checkpoints from the same run"
            raise ValueError(msg)
        repo_path = self._safe_workspace_repo_path(base.run_id)
        return _run_git(
            repo_path,
            ["diff", "--no-ext-diff", base.git_commit, target.git_commit],
        ).stdout

    def changed_files_between_checkpoints(
        self,
        *,
        base: CheckpointRecord,
        target: CheckpointRecord,
    ) -> tuple[str, ...]:
        if base.run_id != target.run_id:
            msg = "checkpoint file comparison requires checkpoints from the same run"
            raise ValueError(msg)
        repo_path = self._safe_workspace_repo_path(base.run_id)
        stdout = _run_git(
            repo_path,
            ["diff", "--name-only", "--no-ext-diff", base.git_commit, target.git_commit],
        ).stdout
        return tuple(line for line in stdout.splitlines() if line)

    def _paths_for(self, record: CheckpointRecord) -> CheckpointPaths:
        checkpoint_dir = (
            self.run_manager.checkpoints_dir(record.run_id)
            / f"{record.checkpoint_seq}_{record.checkpoint_id}"
        )
        return CheckpointPaths(
            checkpoint_dir=checkpoint_dir,
            bundle_path=checkpoint_dir / "repo.bundle",
            metadata_path=checkpoint_dir / "metadata.json",
        )

    def _next_checkpoint_seq(self, run_id: UUID) -> int:
        records = self._checkpoint_records(run_id)
        if not records:
            return 0
        return max(record.checkpoint_seq for record in records) + 1

    def _latest_checkpoint(self, run_id: UUID) -> CheckpointRecord | None:
        records = self._checkpoint_records(run_id)
        if not records:
            return None
        return max(records, key=lambda record: record.checkpoint_seq)

    def _checkpoint_records(self, run_id: UUID) -> list[CheckpointRecord]:
        return [
            CheckpointRecord.model_validate_json(metadata_path.read_text(encoding="utf-8"))
            for metadata_path in self.run_manager.checkpoints_dir(run_id).glob("*/metadata.json")
        ]

    def _commit_all(self, repo_path: Path, message: str) -> None:
        self._ensure_workspace_git_dir(repo_path)
        tree_id = _write_workspace_tree(repo_path)
        parent_commit = _current_head(repo_path)
        commit_args = ["commit-tree", tree_id, "-m", message]
        if parent_commit is not None:
            commit_args.extend(["-p", parent_commit])
        commit_id = _run_git(repo_path, commit_args).stdout.strip()
        _set_head_commit(repo_path, commit_id)
        _reset_index_to_commit(repo_path, commit_id)

    def _safe_workspace_repo_path(self, run_id: UUID) -> Path:
        repo_path = self.run_manager.workspace_repo_path(run_id)
        _ensure_path_under_runs_root(repo_path, self.run_manager.runs_root)
        if repo_path.is_symlink() or not repo_path.is_dir():
            raise UnsafeWorkspaceRepoError(repo_path, self.run_manager.runs_root)
        resolved_repo_path = repo_path.resolve()
        resolved_runs_root = self.run_manager.runs_root.resolve()
        if not _is_relative_to(resolved_repo_path, resolved_runs_root):
            raise UnsafeWorkspaceRepoError(repo_path, self.run_manager.runs_root)
        return repo_path

    def _ensure_no_git_indirection(self, repo_path: Path, *, allow_missing: bool) -> None:
        git_dir = repo_path / ".git"
        if git_dir.is_symlink():
            raise UnsafeWorkspaceRepoError(repo_path, self.run_manager.runs_root)
        if allow_missing and not git_dir.exists():
            return
        if not git_dir.is_dir():
            raise UnsafeWorkspaceRepoError(repo_path, self.run_manager.runs_root)

    def _ensure_workspace_git_dir(self, repo_path: Path) -> None:
        self._ensure_no_git_indirection(repo_path, allow_missing=False)
        _ensure_no_git_metadata_symlinks(repo_path, self.run_manager.runs_root)
        absolute_git_dir = Path(
            _run_git(repo_path, ["rev-parse", "--absolute-git-dir"]).stdout.strip()
        ).resolve()
        common_dir = _resolve_git_path(
            repo_path, _run_git(repo_path, ["rev-parse", "--git-common-dir"]).stdout.strip()
        )
        top_level = Path(_run_git(repo_path, ["rev-parse", "--show-toplevel"]).stdout.strip())
        git_dir = repo_path / ".git"
        if (
            absolute_git_dir != git_dir.resolve()
            or common_dir != git_dir.resolve()
            or top_level.resolve() != repo_path.resolve()
            or _exists_or_symlink(git_dir / "commondir")
            or _exists_or_symlink(git_dir / "objects" / "info" / "alternates")
            or _exists_or_symlink(git_dir / "refs" / "replace")
            or _packed_refs_contains_replace(git_dir / "packed-refs")
        ):
            raise UnsafeWorkspaceRepoError(repo_path, self.run_manager.runs_root)

    @staticmethod
    def _ensure_no_nested_git_repos(repo_path: Path) -> None:
        for root, directories, files in os.walk(repo_path):
            root_path = Path(root)
            if root_path == repo_path:
                if ".git" in directories:
                    directories.remove(".git")
                continue
            if ".git" in directories or ".git" in files:
                raise NestedGitRepoError(root_path / ".git", repo_path)


@dataclass(frozen=True)
class GitCommandResult:
    stdout: str
    stderr: str


def _run_git(
    cwd: Path,
    args: list[str],
    *,
    input_text: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> GitCommandResult:
    # Bandit suppression rationale: git is intentionally resolved from PATH; shell stays disabled.
    completed = subprocess.run(  # nosec B603 B607
        ["git", *args],
        cwd=cwd,
        env=_git_env(extra_env),
        input=input_text,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise GitCommandError(
            ["git", *args], cwd, completed.stdout, completed.stderr, completed.returncode
        )
    return GitCommandResult(stdout=completed.stdout, stderr=completed.stderr)


def _run_git_bytes(cwd: Path, args: list[str], *, extra_env: dict[str, str] | None = None) -> bytes:
    # Bandit suppression rationale: git is intentionally resolved from PATH; shell stays disabled.
    completed = subprocess.run(  # nosec B603 B607
        ["git", *args],
        cwd=cwd,
        env=_git_env(extra_env),
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise GitCommandError(
            ["git", *args],
            cwd,
            completed.stdout.decode("utf-8", errors="replace"),
            completed.stderr.decode("utf-8", errors="replace"),
            completed.returncode,
        )
    return completed.stdout


def _write_workspace_tree(repo_path: Path) -> str:
    entries = []
    for file_path in _iter_checkpointable_files(repo_path):
        relative_path = file_path.relative_to(repo_path).as_posix()
        mode = _git_file_mode(file_path)
        object_id = _run_git(
            repo_path,
            ["hash-object", "-w", "--no-filters", str(file_path)],
        ).stdout.strip()
        entries.append((relative_path, f"{mode} {object_id}\t{relative_path}\0"))
    return _write_tree_from_index_info(repo_path, entries)


def _write_tree_from_index_info(repo_path: Path, entries: list[tuple[str, str]]) -> str:
    with tempfile.NamedTemporaryFile(
        prefix="agentops-index-",
        dir=repo_path / ".git",
        delete=False,
    ) as index_file:
        index_path = Path(index_file.name)
    index_env = {"GIT_INDEX_FILE": str(index_path)}
    try:
        _run_git(repo_path, ["read-tree", "--empty"], extra_env=index_env)
        if entries:
            index_input = "".join(entry for _relative_path, entry in sorted(entries))
            _run_git(
                repo_path,
                ["update-index", "-z", "--index-info"],
                input_text=index_input,
                extra_env=index_env,
            )
        return _run_git(repo_path, ["write-tree"], extra_env=index_env).stdout.strip()
    finally:
        index_path.unlink(missing_ok=True)


def _iter_checkpointable_files(repo_path: Path) -> list[Path]:
    files = []
    for root, directories, filenames in os.walk(repo_path):
        root_path = Path(root)
        if root_path == repo_path and ".git" in directories:
            directories.remove(".git")
        for directory in list(directories):
            directory_path = root_path / directory
            if directory_path.is_symlink():
                raise UnsupportedWorkspaceEntryError(directory_path, repo_path)
        for filename in filenames:
            file_path = root_path / filename
            if root_path == repo_path and filename == ".git":
                raise UnsupportedWorkspaceEntryError(file_path, repo_path)
            if file_path.is_symlink():
                raise UnsupportedWorkspaceEntryError(file_path, repo_path)
            file_stat = file_path.stat(follow_symlinks=False)
            if not stat.S_ISREG(file_stat.st_mode):
                raise UnsupportedWorkspaceEntryError(file_path, repo_path)
            files.append(file_path)
    return files


def _git_file_mode(file_path: Path) -> str:
    file_stat = file_path.stat(follow_symlinks=False)
    executable_bits = stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    if file_stat.st_mode & executable_bits:
        return "100755"
    return "100644"


def _current_head(repo_path: Path) -> str | None:
    try:
        return _run_git(repo_path, ["rev-parse", "--verify", "HEAD^{commit}"]).stdout.strip()
    except GitCommandError:
        return None


def _set_head_commit(repo_path: Path, commit_id: str) -> None:
    git_dir = repo_path / ".git"
    head_path = git_dir / "HEAD"
    if head_path.is_symlink() or not head_path.is_file():
        raise UnsafeWorkspaceRepoError(repo_path, repo_path)
    head_content = head_path.read_text(encoding="utf-8").strip()
    if head_content.startswith("ref: "):
        ref_name = head_content.removeprefix("ref: ").strip()
        ref_path = _safe_git_ref_path(git_dir, ref_name, repo_path)
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        ref_path.write_text(f"{commit_id}\n", encoding="ascii")
        return
    head_path.write_text(f"{commit_id}\n", encoding="ascii")


def _safe_git_ref_path(git_dir: Path, ref_name: str, repo_path: Path) -> Path:
    if not ref_name.startswith("refs/heads/") or ".." in Path(ref_name).parts:
        raise UnsafeWorkspaceRepoError(repo_path, repo_path)
    ref_path = (git_dir / ref_name).resolve(strict=False)
    refs_dir = (git_dir / "refs").resolve(strict=False)
    if not _is_relative_to(ref_path, refs_dir):
        raise UnsafeWorkspaceRepoError(repo_path, repo_path)
    current_path = git_dir
    for part in Path(ref_name).parts:
        current_path /= part
        if current_path.is_symlink():
            raise UnsafeWorkspaceRepoError(repo_path, repo_path)
    return git_dir / ref_name


def _reset_index_to_commit(repo_path: Path, commit_id: str) -> None:
    _run_git(repo_path, ["read-tree", "--reset", commit_id])


def _materialize_commit_tree(
    repo_path: Path, commit_id: str, empty_directories: tuple[str, ...]
) -> None:
    entries = _tree_entries(repo_path, commit_id)
    _validate_empty_directories_against_tree(empty_directories, entries, repo_path)
    for entry in entries:
        _run_git(repo_path, ["cat-file", "-e", f"{entry.object_id}^{{blob}}"])
    empty_directory_paths = _validated_empty_directory_paths(repo_path, empty_directories)
    _clear_workspace_tree(repo_path)
    for entry in entries:
        destination = (repo_path / entry.path).resolve(strict=False)
        if not _is_relative_to(destination, repo_path.resolve()):
            raise UnsupportedWorkspaceEntryError(destination, repo_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(_run_git_bytes(repo_path, ["cat-file", "blob", entry.object_id]))
        if entry.mode == "100755":
            current_mode = destination.stat().st_mode
            destination.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    for destination in empty_directory_paths:
        destination.mkdir(parents=True, exist_ok=True)


def _clear_workspace_tree(repo_path: Path) -> None:
    for child in repo_path.iterdir():
        if child.name == ".git":
            continue
        if child.is_symlink() or child.is_file():
            child.unlink()
        elif child.is_dir():
            shutil.rmtree(child)
        else:
            raise UnsupportedWorkspaceEntryError(child, repo_path)


@dataclass(frozen=True)
class GitTreeEntry:
    mode: str
    object_id: str
    path: Path


def _tree_entries(repo_path: Path, commit_id: str) -> list[GitTreeEntry]:
    raw_entries = _run_git_bytes(repo_path, ["ls-tree", "-rz", "-r", commit_id])
    entries = []
    for raw_entry in raw_entries.split(b"\0"):
        if not raw_entry:
            continue
        metadata, raw_path = raw_entry.split(b"\t", maxsplit=1)
        mode, object_type, object_id = metadata.decode("ascii").split(" ")
        if object_type != "blob":
            raise UnsupportedWorkspaceEntryError(repo_path / raw_path.decode(), repo_path)
        entries.append(
            GitTreeEntry(
                mode=mode,
                object_id=object_id,
                path=Path(raw_path.decode("utf-8", errors="surrogateescape")),
            )
        )
    return entries


def _resolve_git_path(repo_path: Path, raw_path: str) -> Path:
    git_path = Path(raw_path)
    if git_path.is_absolute():
        return git_path.resolve()
    return (repo_path / git_path).resolve()


def _empty_workspace_dirs(repo_path: Path) -> list[str]:
    empty_dirs = []
    for root, directories, filenames in os.walk(repo_path):
        root_path = Path(root)
        if root_path == repo_path and ".git" in directories:
            directories.remove(".git")
        if root_path != repo_path and not directories and not filenames:
            empty_dirs.append(root_path.relative_to(repo_path).as_posix())
    return sorted(empty_dirs)


def _validated_empty_directory_paths(
    repo_path: Path, empty_directories: tuple[str, ...]
) -> list[Path]:
    _validate_empty_directory_names(empty_directories, repo_path)
    return [
        (repo_path / empty_directory).resolve(strict=False) for empty_directory in empty_directories
    ]


def _validate_empty_directory_names(empty_directories: tuple[str, ...], repo_path: Path) -> None:
    for empty_directory in empty_directories:
        empty_directory_path = Path(empty_directory)
        canonical_empty_directory = empty_directory_path.as_posix()
        if (
            not empty_directory
            or empty_directory_path.is_absolute()
            or ".." in empty_directory_path.parts
            or empty_directory_path == Path()
            or canonical_empty_directory != empty_directory
        ):
            raise UnsupportedWorkspaceEntryError(empty_directory_path, repo_path)
        destination = (repo_path / empty_directory_path).resolve(strict=False)
        if not _is_relative_to(destination, repo_path.resolve()):
            raise UnsupportedWorkspaceEntryError(destination, repo_path)


def _validate_empty_directories_against_tree(
    empty_directories: tuple[str, ...], entries: list[GitTreeEntry], repo_path: Path
) -> None:
    file_paths = {entry.path.as_posix() for entry in entries}
    for empty_directory in empty_directories:
        if empty_directory in file_paths:
            raise UnsupportedWorkspaceEntryError(Path(empty_directory), repo_path)
        if any(
            file_path.startswith(f"{empty_directory}/")
            or empty_directory.startswith(f"{file_path}/")
            for file_path in file_paths
        ):
            raise UnsupportedWorkspaceEntryError(Path(empty_directory), repo_path)


def _ensure_no_git_metadata_symlinks(repo_path: Path, runs_root: Path) -> None:
    git_dir = repo_path / ".git"
    for root, directories, filenames in os.walk(git_dir):
        root_path = Path(root)
        for name in [*directories, *filenames]:
            if (root_path / name).is_symlink():
                raise UnsafeWorkspaceRepoError(repo_path, runs_root)


def _packed_refs_contains_replace(packed_refs_path: Path) -> bool:
    if not packed_refs_path.exists():
        return False
    if packed_refs_path.is_symlink():
        return True
    return any(
        line and not line.startswith("#") and " refs/replace/" in line
        for line in packed_refs_path.read_text(encoding="utf-8").splitlines()
    )


def _exists_or_symlink(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _git_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["GIT_ATTR_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    if extra_env is not None:
        env.update(extra_env)
    return env


def _ensure_path_under_runs_root(path: Path, runs_root: Path) -> None:
    if not _is_relative_to(path.resolve(strict=False), runs_root.resolve(strict=False)):
        raise UnsafeWorkspaceRepoError(path, runs_root)
    _ensure_no_symlink_components(path, runs_root)


def _ensure_no_symlink_components(path: Path, runs_root: Path) -> None:
    absolute_path = _absolute_path(path)
    absolute_runs_root = _absolute_path(runs_root)
    try:
        relative_parts = absolute_path.relative_to(absolute_runs_root).parts
    except ValueError as exc:
        raise UnsafeWorkspaceRepoError(path, runs_root) from exc
    current_path = absolute_runs_root
    for part in relative_parts:
        current_path /= part
        if current_path.is_symlink():
            raise UnsafeWorkspaceRepoError(path, runs_root)


def _absolute_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return Path.cwd() / path


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def checkpoint_metadata_as_dict(record: CheckpointRecord) -> dict[str, object]:
    metadata = json.loads(record.model_dump_json())
    if not isinstance(metadata, dict):
        msg = "checkpoint metadata did not serialize to an object"
        raise TypeError(msg)
    return {str(key): value for key, value in metadata.items()}
