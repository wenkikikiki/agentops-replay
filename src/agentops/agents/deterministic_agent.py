from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from agentops.evals.suites import FixtureTask
from agentops.tools.file_tools import WorkspaceFileTools


@dataclass(frozen=True)
class DeterministicRepairResult:
    touched_files: tuple[Path, ...]


class DeterministicRepairAgent:
    name = "deterministic"

    def repair(
        self,
        *,
        run_id: UUID,
        task: FixtureTask,
        file_tools: WorkspaceFileTools,
    ) -> DeterministicRepairResult:
        touched_files = []
        for relative_path, content in sorted(task.expected_files.items()):
            path = Path(relative_path)
            file_tools.write_file(run_id=run_id, relative_path=path, content=content)
            touched_files.append(path)
        return DeterministicRepairResult(touched_files=tuple(touched_files))
