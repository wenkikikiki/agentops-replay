from __future__ import annotations

import shutil
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from agentops.runs.checkpoints import (
    GitCheckpointManager,
    GitCommandError,
    NestedGitRepoError,
    UnsafeWorkspaceRepoError,
    UnsupportedWorkspaceEntryError,
    _run_git,
    checkpoint_metadata_as_dict,
)
from agentops.runs.run_manager import RunManager
from agentops.runs.workspace import (
    CheckpointingFileWriter,
    WorkspaceCopyError,
    WorkspaceManager,
    WorkspacePathError,
)


def make_source_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    source = root / "source"
    source.mkdir()
    (source / "README.md").write_text("# fixture\n", encoding="utf-8")
    (source / "src").mkdir()
    (source / "src" / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (source / ".agentops").mkdir()
    (source / ".agentops" / "should_not_copy").write_text("ignored\n", encoding="utf-8")
    (source / ".git").mkdir()
    (source / ".git" / "should_not_copy").write_text("ignored\n", encoding="utf-8")
    return source


def create_workspace(tmp_path: Path) -> tuple[RunManager, GitCheckpointManager, Path, Path, UUID]:
    run_manager = RunManager(tmp_path / ".agentops" / "runs")
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="calc_001_operator_precedence",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    source_repo = make_source_repo(tmp_path)
    workspace_repo = WorkspaceManager(run_manager).copy_source_repo(
        source_repo=source_repo,
        run_id=run_id,
    )
    checkpoint_manager = GitCheckpointManager(run_manager)
    checkpoint_manager.init_repo(run_id)
    return run_manager, checkpoint_manager, source_repo, workspace_repo, run_id


def test_workspace_copy_isolates_source_repo(tmp_path: Path) -> None:
    _run_manager, _checkpoint_manager, source_repo, workspace_repo, run_id = create_workspace(
        tmp_path
    )

    assert workspace_repo != source_repo
    assert (workspace_repo / "README.md").read_text(encoding="utf-8") == "# fixture\n"
    assert not (workspace_repo / ".agentops").exists()
    assert not (workspace_repo / ".git" / "should_not_copy").exists()

    (workspace_repo / "README.md").write_text("# changed\n", encoding="utf-8")

    assert (source_repo / "README.md").read_text(encoding="utf-8") == "# fixture\n"
    assert run_id


def test_checkpoint_before_write_and_restore_removes_mutation(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="write_test",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "second"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    writer = CheckpointingFileWriter(run_manager, checkpoint_manager)

    checkpoint = writer.write_text(
        run_id=run_id,
        relative_path=Path("generated.txt"),
        content="created after checkpoint\n",
    )

    generated = run_manager.workspace_repo_path(run_id) / "generated.txt"
    assert generated.read_text(encoding="utf-8") == "created after checkpoint\n"

    checkpoint_manager.restore_checkpoint(checkpoint)

    assert not generated.exists()
    assert checkpoint.checkpoint_seq == 0
    assert checkpoint_metadata_as_dict(checkpoint)["git_commit"] == checkpoint.git_commit
    assert workspace_repo.exists()


def test_rejected_write_path_does_not_create_checkpoint(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="path_guard_no_checkpoint",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "path_guard_no_checkpoint"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    writer = CheckpointingFileWriter(run_manager, checkpoint_manager)

    with pytest.raises(WorkspacePathError):
        writer.write_text(run_id=run_id, relative_path=Path("../outside.txt"), content="bad\n")

    assert not any(run_manager.checkpoints_dir(run_id).iterdir())


def test_restore_checkpoint_exactly_removes_future_files(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="restore_test",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "restore"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    (run_manager.workspace_repo_path(run_id) / "kept.txt").write_text("keep\n", encoding="utf-8")
    checkpoint = checkpoint_manager.create_checkpoint(run_id)
    (run_manager.workspace_repo_path(run_id) / "future.txt").write_text(
        "future\n", encoding="utf-8"
    )

    checkpoint_manager.restore_checkpoint(checkpoint)

    assert (run_manager.workspace_repo_path(run_id) / "kept.txt").read_text(
        encoding="utf-8"
    ) == "keep\n"
    assert not (run_manager.workspace_repo_path(run_id) / "future.txt").exists()
    assert (workspace_repo / "README.md").exists()


def test_checkpoint_restore_and_fork_leave_git_status_clean(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    child_run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="status_clean",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=child_run_id,
        task_id="status_clean_child",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "status_clean"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    (workspace_repo / "tracked.txt").write_text("tracked\n", encoding="utf-8")
    checkpoint = checkpoint_manager.create_checkpoint(run_id)

    assert _run_git(workspace_repo, ["status", "--porcelain"]).stdout == ""

    (workspace_repo / "future.txt").write_text("future\n", encoding="utf-8")
    checkpoint_manager.restore_checkpoint(checkpoint)
    child_repo = checkpoint_manager.fork_checkpoint(checkpoint, child_run_id)

    assert _run_git(workspace_repo, ["status", "--porcelain"]).stdout == ""
    assert _run_git(child_repo, ["status", "--porcelain"]).stdout == ""


def test_checkpoint_restore_and_fork_preserve_empty_directories(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    child_run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="empty_dirs",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=child_run_id,
        task_id="empty_dirs_child",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "empty_dirs"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    empty_dir = workspace_repo / "empty" / "nested"
    empty_dir.mkdir(parents=True)
    checkpoint = checkpoint_manager.create_checkpoint(run_id)
    shutil.rmtree(workspace_repo / "empty")

    checkpoint_manager.restore_checkpoint(checkpoint)
    child_repo = checkpoint_manager.fork_checkpoint(checkpoint, child_run_id)

    assert (workspace_repo / "empty" / "nested").is_dir()
    assert (child_repo / "empty" / "nested").is_dir()
    assert checkpoint.empty_directories == ("empty/nested",)


def test_restore_checkpoint_invalid_commit_preserves_workspace_files(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="invalid_restore",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "invalid_restore"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    checkpoint = checkpoint_manager.create_checkpoint(run_id)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    readme = workspace_repo / "README.md"
    invalid_checkpoint = checkpoint.model_copy(update={"git_commit": "f" * 40})

    with pytest.raises(GitCommandError):
        checkpoint_manager.restore_checkpoint(invalid_checkpoint)

    assert readme.read_text(encoding="utf-8") == "# fixture\n"


def test_restore_checkpoint_invalid_empty_dir_preserves_workspace_files(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="invalid_empty_dir_restore",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "invalid_empty_dir_restore"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    checkpoint = checkpoint_manager.create_checkpoint(run_id)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    readme = workspace_repo / "README.md"
    readme.write_text("# mutated\n", encoding="utf-8")
    keep_file = workspace_repo / "KEEP.txt"
    keep_file.write_text("keep\n", encoding="utf-8")
    invalid_checkpoint = checkpoint.model_copy(update={"empty_directories": ("../outside",)})

    with pytest.raises(UnsupportedWorkspaceEntryError):
        checkpoint_manager.restore_checkpoint(invalid_checkpoint)

    assert readme.read_text(encoding="utf-8") == "# mutated\n"
    assert keep_file.read_text(encoding="utf-8") == "keep\n"


def test_restore_checkpoint_empty_dir_file_collision_preserves_workspace_files(
    tmp_path: Path,
) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="empty_dir_collision_restore",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "empty_dir_collision_restore"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    checkpoint = checkpoint_manager.create_checkpoint(run_id)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    readme = workspace_repo / "README.md"
    readme.write_text("# mutated\n", encoding="utf-8")
    keep_file = workspace_repo / "KEEP.txt"
    keep_file.write_text("keep\n", encoding="utf-8")
    invalid_checkpoint = checkpoint.model_copy(update={"empty_directories": ("README.md/nested",)})

    with pytest.raises(UnsupportedWorkspaceEntryError):
        checkpoint_manager.restore_checkpoint(invalid_checkpoint)

    assert readme.read_text(encoding="utf-8") == "# mutated\n"
    assert keep_file.read_text(encoding="utf-8") == "keep\n"


@pytest.mark.parametrize(
    "empty_directory",
    ["src/./calc.py/nested", "src//calc.py/nested"],
)
def test_restore_checkpoint_noncanonical_empty_dir_preserves_workspace_files(
    tmp_path: Path,
    empty_directory: str,
) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="noncanonical_empty_dir_restore",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "noncanonical_empty_dir_restore"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    checkpoint = checkpoint_manager.create_checkpoint(run_id)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    readme = workspace_repo / "README.md"
    readme.write_text("# mutated\n", encoding="utf-8")
    keep_file = workspace_repo / "KEEP.txt"
    keep_file.write_text("keep\n", encoding="utf-8")
    invalid_checkpoint = checkpoint.model_copy(update={"empty_directories": (empty_directory,)})

    with pytest.raises(UnsupportedWorkspaceEntryError):
        checkpoint_manager.restore_checkpoint(invalid_checkpoint)

    assert readme.read_text(encoding="utf-8") == "# mutated\n"
    assert keep_file.read_text(encoding="utf-8") == "keep\n"


def test_fork_checkpoint_invalid_empty_dir_preserves_target_workspace(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    parent_run_id = uuid4()
    child_run_id = uuid4()
    run_manager.create_run(
        run_id=parent_run_id,
        task_id="invalid_empty_dir_fork_parent",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=child_run_id,
        task_id="invalid_empty_dir_fork_child",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "invalid_empty_dir_fork_parent"),
        run_id=parent_run_id,
    )
    checkpoint_manager.init_repo(parent_run_id)
    checkpoint = checkpoint_manager.create_checkpoint(parent_run_id)
    child_repo = run_manager.workspace_repo_path(child_run_id)
    child_marker = child_repo / "child-marker.txt"
    child_marker.write_text("preserve child workspace\n", encoding="utf-8")
    invalid_checkpoint = checkpoint.model_copy(update={"empty_directories": ("../outside",)})

    with pytest.raises(UnsupportedWorkspaceEntryError):
        checkpoint_manager.fork_checkpoint(invalid_checkpoint, child_run_id)

    assert child_marker.read_text(encoding="utf-8") == "preserve child workspace\n"


def test_fork_checkpoint_empty_dir_file_collision_preserves_target_workspace(
    tmp_path: Path,
) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    parent_run_id = uuid4()
    child_run_id = uuid4()
    run_manager.create_run(
        run_id=parent_run_id,
        task_id="empty_dir_collision_fork_parent",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=child_run_id,
        task_id="empty_dir_collision_fork_child",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "empty_dir_collision_fork_parent"),
        run_id=parent_run_id,
    )
    checkpoint_manager.init_repo(parent_run_id)
    checkpoint = checkpoint_manager.create_checkpoint(parent_run_id)
    child_repo = run_manager.workspace_repo_path(child_run_id)
    child_marker = child_repo / "child-marker.txt"
    child_marker.write_text("preserve child workspace\n", encoding="utf-8")
    invalid_checkpoint = checkpoint.model_copy(update={"empty_directories": ("README.md/nested",)})

    with pytest.raises(UnsupportedWorkspaceEntryError):
        checkpoint_manager.fork_checkpoint(invalid_checkpoint, child_run_id)

    assert child_marker.read_text(encoding="utf-8") == "preserve child workspace\n"


def test_restore_checkpoint_rejects_replace_refs(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="replace_refs",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "replace_refs"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    checkpoint_a = checkpoint_manager.create_checkpoint(run_id)
    (workspace_repo / "replacement.txt").write_text("replacement\n", encoding="utf-8")
    checkpoint_b = checkpoint_manager.create_checkpoint(run_id)
    replace_dir = workspace_repo / ".git" / "refs" / "replace"
    replace_dir.mkdir(parents=True)
    (replace_dir / checkpoint_a.git_commit).write_text(
        f"{checkpoint_b.git_commit}\n",
        encoding="ascii",
    )

    with pytest.raises(UnsafeWorkspaceRepoError):
        checkpoint_manager.restore_checkpoint(checkpoint_a)


def test_restore_checkpoint_rejects_packed_replace_refs(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="packed_replace_refs",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "packed_replace_refs"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    checkpoint_a = checkpoint_manager.create_checkpoint(run_id)
    (workspace_repo / "replacement.txt").write_text("replacement\n", encoding="utf-8")
    checkpoint_b = checkpoint_manager.create_checkpoint(run_id)
    (workspace_repo / ".git" / "packed-refs").write_text(
        f"{checkpoint_b.git_commit} refs/replace/{checkpoint_a.git_commit}\n",
        encoding="ascii",
    )

    with pytest.raises(UnsafeWorkspaceRepoError):
        checkpoint_manager.restore_checkpoint(checkpoint_a)


def test_restore_checkpoint_removes_untracked_nested_git_repo(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="nested_git_restore",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "nested_git_restore"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    checkpoint = checkpoint_manager.create_checkpoint(run_id)
    nested_repo = run_manager.workspace_repo_path(run_id) / "nested"
    nested_repo.mkdir()
    _run_git(nested_repo, ["init"])

    checkpoint_manager.restore_checkpoint(checkpoint)

    assert not nested_repo.exists()


def test_checkpoint_restore_preserves_gitignored_files(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    source_repo = make_source_repo(tmp_path / "ignored")
    (source_repo / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    (source_repo / "ignored.txt").write_text("important ignored content\n", encoding="utf-8")
    run_manager.create_run(
        run_id=run_id,
        task_id="ignored_restore",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(source_repo=source_repo, run_id=run_id)
    checkpoint_manager.init_repo(run_id)
    checkpoint = checkpoint_manager.create_checkpoint(run_id)
    (run_manager.workspace_repo_path(run_id) / "ignored.txt").unlink()

    checkpoint_manager.restore_checkpoint(checkpoint)

    assert (run_manager.workspace_repo_path(run_id) / "ignored.txt").read_text(
        encoding="utf-8"
    ) == "important ignored content\n"


def test_create_checkpoint_rejects_git_dir_symlink(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    victim_run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="git_dir_symlink",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=victim_run_id,
        task_id="git_dir_symlink_victim",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "git_dir_symlink"),
        run_id=run_id,
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "git_dir_symlink_victim"),
        run_id=victim_run_id,
    )
    checkpoint_manager.init_repo(run_id)
    checkpoint_manager.init_repo(victim_run_id)
    victim_head = _run_git(
        run_manager.workspace_repo_path(victim_run_id), ["rev-parse", "HEAD"]
    ).stdout
    git_dir = run_manager.workspace_repo_path(run_id) / ".git"
    shutil.rmtree(git_dir)
    git_dir.symlink_to(run_manager.workspace_repo_path(victim_run_id) / ".git")

    with pytest.raises(UnsafeWorkspaceRepoError):
        checkpoint_manager.create_checkpoint(run_id)

    assert (
        _run_git(run_manager.workspace_repo_path(victim_run_id), ["rev-parse", "HEAD"]).stdout
        == victim_head
    )


def test_create_checkpoint_rejects_gitfile_indirection(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="gitfile_indirection",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "gitfile_indirection"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    git_dir = run_manager.workspace_repo_path(run_id) / ".git"
    shutil.rmtree(git_dir)
    git_dir.write_text("gitdir: /tmp/not-owned-by-workspace\n", encoding="utf-8")

    with pytest.raises(UnsafeWorkspaceRepoError):
        checkpoint_manager.create_checkpoint(run_id)


def test_create_checkpoint_rejects_git_commondir_indirection(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    victim_run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="git_commondir",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=victim_run_id,
        task_id="git_commondir_victim",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "git_commondir"),
        run_id=run_id,
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "git_commondir_victim"),
        run_id=victim_run_id,
    )
    checkpoint_manager.init_repo(run_id)
    checkpoint_manager.init_repo(victim_run_id)
    commondir = run_manager.workspace_repo_path(run_id) / ".git" / "commondir"
    commondir.write_text(
        f"{run_manager.workspace_repo_path(victim_run_id) / '.git'}\n",
        encoding="utf-8",
    )

    with pytest.raises(UnsafeWorkspaceRepoError):
        checkpoint_manager.create_checkpoint(run_id)


def test_create_checkpoint_rejects_git_object_alternates(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    victim_run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="git_alternates",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=victim_run_id,
        task_id="git_alternates_victim",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "git_alternates"),
        run_id=run_id,
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "git_alternates_victim"),
        run_id=victim_run_id,
    )
    checkpoint_manager.init_repo(run_id)
    checkpoint_manager.init_repo(victim_run_id)
    alternates = (
        run_manager.workspace_repo_path(run_id) / ".git" / "objects" / "info" / "alternates"
    )
    alternates.write_text(
        f"{run_manager.workspace_repo_path(victim_run_id) / '.git' / 'objects'}\n",
        encoding="utf-8",
    )

    with pytest.raises(UnsafeWorkspaceRepoError):
        checkpoint_manager.create_checkpoint(run_id)


def test_create_checkpoint_does_not_execute_workspace_git_hooks(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="git_hook_no_exec",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "git_hook_no_exec"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    hook_marker = workspace_repo / "hook-ran"
    hook = workspace_repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\necho hook-ran > hook-ran\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    (workspace_repo / "hooked.txt").write_text("hook should not run\n", encoding="utf-8")

    checkpoint_manager.create_checkpoint(run_id)

    assert not hook_marker.exists()


def test_create_and_restore_do_not_execute_reference_transaction_hook(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="reference_hook_no_exec",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "reference_hook_no_exec"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    hook_marker = workspace_repo / "reference-hook-ran"
    hook = workspace_repo / ".git" / "hooks" / "reference-transaction"
    hook.write_text(
        "#!/bin/sh\necho reference-hook-ran > reference-hook-ran\nexit 1\n",
        encoding="utf-8",
    )
    hook.chmod(0o755)
    changed_file = workspace_repo / "reference.txt"
    changed_file.write_text("reference hook should not run\n", encoding="utf-8")

    checkpoint = checkpoint_manager.create_checkpoint(run_id)
    changed_file.write_text("mutated\n", encoding="utf-8")
    checkpoint_manager.restore_checkpoint(checkpoint)

    assert changed_file.read_text(encoding="utf-8") == "reference hook should not run\n"
    assert not hook_marker.exists()


def test_create_checkpoint_does_not_execute_git_clean_filters(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="git_filter_no_exec",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "git_filter_no_exec"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    marker = tmp_path / "clean-filter-ran"
    _run_git(
        workspace_repo,
        ["config", "filter.agentopstest.clean", f"sh -c 'echo clean-ran > {marker}; cat'"],
    )
    (workspace_repo / ".gitattributes").write_text("*.txt filter=agentopstest\n", encoding="utf-8")
    (workspace_repo / "filtered.txt").write_text("filter should not run\n", encoding="utf-8")

    checkpoint_manager.create_checkpoint(run_id)

    assert not marker.exists()


def test_restore_checkpoint_does_not_execute_git_smudge_filters(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="git_smudge_no_exec",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "git_smudge_no_exec"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    (workspace_repo / ".gitattributes").write_text("*.txt filter=agentopstest\n", encoding="utf-8")
    filtered_file = workspace_repo / "filtered.txt"
    filtered_file.write_text("restore without smudge\n", encoding="utf-8")
    checkpoint = checkpoint_manager.create_checkpoint(run_id)
    marker = tmp_path / "smudge-filter-ran"
    _run_git(
        workspace_repo,
        ["config", "filter.agentopstest.smudge", f"sh -c 'echo smudge-ran > {marker}; cat'"],
    )
    filtered_file.unlink()

    checkpoint_manager.restore_checkpoint(checkpoint)

    assert filtered_file.read_text(encoding="utf-8") == "restore without smudge\n"
    assert not marker.exists()


def test_create_checkpoint_rejects_nested_git_repo(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="nested_git_checkpoint",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "nested_git_checkpoint"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    nested_repo = run_manager.workspace_repo_path(run_id) / "nested"
    nested_repo.mkdir()
    _run_git(nested_repo, ["init"])
    (nested_repo / "payload.txt").write_text("payload\n", encoding="utf-8")

    with pytest.raises(NestedGitRepoError):
        checkpoint_manager.create_checkpoint(run_id)


def test_create_checkpoint_rejects_symlinked_git_refs_dir(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    victim_run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="git_refs_symlink",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=victim_run_id,
        task_id="git_refs_symlink_victim",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "git_refs_symlink"),
        run_id=run_id,
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "git_refs_symlink_victim"),
        run_id=victim_run_id,
    )
    checkpoint_manager.init_repo(run_id)
    checkpoint_manager.init_repo(victim_run_id)
    refs_dir = run_manager.workspace_repo_path(run_id) / ".git" / "refs"
    shutil.rmtree(refs_dir)
    refs_dir.symlink_to(run_manager.workspace_repo_path(victim_run_id) / ".git" / "refs")

    with pytest.raises(UnsafeWorkspaceRepoError):
        checkpoint_manager.create_checkpoint(run_id)


def test_create_checkpoint_rejects_symlinked_git_objects_dir(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    victim_run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="git_objects_symlink",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=victim_run_id,
        task_id="git_objects_symlink_victim",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "git_objects_symlink"),
        run_id=run_id,
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "git_objects_symlink_victim"),
        run_id=victim_run_id,
    )
    checkpoint_manager.init_repo(run_id)
    checkpoint_manager.init_repo(victim_run_id)
    objects_dir = run_manager.workspace_repo_path(run_id) / ".git" / "objects"
    shutil.rmtree(objects_dir)
    objects_dir.symlink_to(run_manager.workspace_repo_path(victim_run_id) / ".git" / "objects")

    with pytest.raises(UnsafeWorkspaceRepoError):
        checkpoint_manager.create_checkpoint(run_id)


def test_restore_checkpoint_rejects_symlinked_workspace_repo(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="symlink_restore",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "symlink_restore"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    checkpoint = checkpoint_manager.create_checkpoint(run_id)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    shutil_target = tmp_path / "external_repo"
    workspace_repo.rename(shutil_target)
    workspace_repo.symlink_to(shutil_target, target_is_directory=True)

    with pytest.raises(UnsafeWorkspaceRepoError):
        checkpoint_manager.restore_checkpoint(checkpoint)


def test_restore_checkpoint_rejects_symlinked_workspace_ancestor(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    victim_run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="symlink_restore_ancestor",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=victim_run_id,
        task_id="symlink_restore_victim",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "symlink_restore_ancestor"),
        run_id=run_id,
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "symlink_restore_victim"),
        run_id=victim_run_id,
    )
    checkpoint_manager.init_repo(run_id)
    checkpoint = checkpoint_manager.create_checkpoint(run_id)
    workspace_dir = run_manager.run_dir(run_id) / "workspace"
    victim_workspace_dir = run_manager.run_dir(victim_run_id) / "workspace"
    shutil.rmtree(workspace_dir)
    workspace_dir.symlink_to(victim_workspace_dir, target_is_directory=True)

    with pytest.raises(UnsafeWorkspaceRepoError):
        checkpoint_manager.restore_checkpoint(checkpoint)


def test_fork_checkpoint_excludes_parent_future_files(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    parent_run_id = uuid4()
    child_run_id = uuid4()
    run_manager.create_run(
        run_id=parent_run_id,
        task_id="parent",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=child_run_id,
        task_id="child",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "fork"),
        run_id=parent_run_id,
    )
    checkpoint_manager.init_repo(parent_run_id)
    (run_manager.workspace_repo_path(parent_run_id) / "before.txt").write_text(
        "before\n", encoding="utf-8"
    )
    checkpoint = checkpoint_manager.create_checkpoint(parent_run_id)
    (run_manager.workspace_repo_path(parent_run_id) / "future.txt").write_text(
        "future\n", encoding="utf-8"
    )
    _ = checkpoint_manager.create_checkpoint(parent_run_id)

    child_repo = checkpoint_manager.fork_checkpoint(checkpoint, child_run_id)

    assert (child_repo / "before.txt").read_text(encoding="utf-8") == "before\n"
    assert not (child_repo / "future.txt").exists()


def test_checkpoint_bundle_does_not_include_future_branch_refs(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    child_run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="bundle_refs",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=child_run_id,
        task_id="bundle_refs_child",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "bundle_refs"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    checkpoint = checkpoint_manager.create_checkpoint(run_id)
    repo_path = run_manager.workspace_repo_path(run_id)
    _run_git(repo_path, ["checkout", "-b", "future-branch"])
    (repo_path / "future-branch.txt").write_text("future branch\n", encoding="utf-8")
    _run_git(repo_path, ["add", "-A", "-f"])
    _run_git(repo_path, ["commit", "-m", "future branch"])

    child_repo = checkpoint_manager.fork_checkpoint(checkpoint, child_run_id)

    refs = _run_git(child_repo, ["for-each-ref", "--format=%(refname)"]).stdout
    assert "future-branch" not in refs


def test_fork_checkpoint_rejects_symlinked_target_workspace_ancestor(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    parent_run_id = uuid4()
    child_run_id = uuid4()
    victim_run_id = uuid4()
    run_manager.create_run(
        run_id=parent_run_id,
        task_id="fork_parent",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=child_run_id,
        task_id="fork_child",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=victim_run_id,
        task_id="fork_victim",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "fork_parent"),
        run_id=parent_run_id,
    )
    checkpoint_manager.init_repo(parent_run_id)
    checkpoint = checkpoint_manager.create_checkpoint(parent_run_id)
    child_workspace_dir = run_manager.run_dir(child_run_id) / "workspace"
    victim_workspace_dir = run_manager.run_dir(victim_run_id) / "workspace"
    shutil.rmtree(child_workspace_dir)
    child_workspace_dir.symlink_to(victim_workspace_dir, target_is_directory=True)

    with pytest.raises(UnsafeWorkspaceRepoError):
        checkpoint_manager.fork_checkpoint(checkpoint, child_run_id)

    assert not (run_manager.workspace_repo_path(victim_run_id) / ".git").exists()


def test_workspace_copy_rejects_source_symlinks(tmp_path: Path) -> None:
    run_manager = RunManager(tmp_path / ".agentops" / "runs")
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="symlink_copy",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    source_repo = make_source_repo(tmp_path / "symlink_copy")
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("outside\n", encoding="utf-8")
    (source_repo / "linked_secret.txt").symlink_to(outside)

    with pytest.raises(WorkspaceCopyError, match="unsupported symlink"):
        WorkspaceManager(run_manager).copy_source_repo(source_repo=source_repo, run_id=run_id)


def test_workspace_copy_rejects_symlinked_workspace_repo(tmp_path: Path) -> None:
    run_manager = RunManager(tmp_path / ".agentops" / "runs")
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="symlinked_workspace_copy",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    source_repo = make_source_repo(tmp_path / "symlinked_workspace_copy")
    workspace_repo = run_manager.workspace_repo_path(run_id)
    outside_workspace = tmp_path / "outside_workspace"
    outside_workspace.mkdir()
    workspace_repo.rmdir()
    workspace_repo.symlink_to(outside_workspace, target_is_directory=True)

    with pytest.raises(WorkspaceCopyError, match="workspace repo must be a real directory"):
        WorkspaceManager(run_manager).copy_source_repo(source_repo=source_repo, run_id=run_id)

    assert not any(outside_workspace.iterdir())


def test_workspace_copy_rejects_symlinked_workspace_ancestor(tmp_path: Path) -> None:
    run_manager = RunManager(tmp_path / ".agentops" / "runs")
    run_id = uuid4()
    victim_run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="symlinked_workspace_ancestor_copy",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    run_manager.create_run(
        run_id=victim_run_id,
        task_id="symlinked_workspace_ancestor_victim",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    source_repo = make_source_repo(tmp_path / "symlinked_workspace_ancestor_copy")
    workspace_dir = run_manager.run_dir(run_id) / "workspace"
    victim_workspace_dir = run_manager.run_dir(victim_run_id) / "workspace"
    shutil.rmtree(workspace_dir)
    workspace_dir.symlink_to(victim_workspace_dir, target_is_directory=True)

    with pytest.raises(WorkspaceCopyError, match="workspace repo must be a real directory"):
        WorkspaceManager(run_manager).copy_source_repo(source_repo=source_repo, run_id=run_id)

    assert not (run_manager.workspace_repo_path(victim_run_id) / "README.md").exists()


def test_checkpointing_file_writer_rejects_path_traversal(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _source_repo, _workspace_repo, _initial_run_id = (
        create_workspace(tmp_path)
    )
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="path_guard",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "guard"),
        run_id=run_id,
    )
    checkpoint_manager.init_repo(run_id)
    writer = CheckpointingFileWriter(run_manager, checkpoint_manager)

    with pytest.raises(WorkspacePathError):
        writer.write_text(run_id=run_id, relative_path=Path("../outside.txt"), content="bad\n")
