from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

type SuiteName = Literal["fixture_smoke", "fixture_12"]

FIXTURE_TEST_COMMAND = ("python3", "-B", "tests/test_solution.py")


@dataclass(frozen=True)
class FixtureTask:
    task_id: str
    prompt: str
    files: dict[str, str]
    expected_files: dict[str, str]
    test_command: tuple[str, ...] = FIXTURE_TEST_COMMAND
    relevant_files: tuple[str, ...] = ("src/solution.py",)


@dataclass(frozen=True)
class FixtureSuite:
    name: SuiteName
    tasks: tuple[FixtureTask, ...]


class UnknownFixtureSuiteError(ValueError):
    def __init__(self, suite_name: str) -> None:
        super().__init__(f"unknown fixture suite: {suite_name}")
        self.suite_name = suite_name


class UnknownFixtureTaskError(ValueError):
    def __init__(self, task_id: str) -> None:
        super().__init__(f"unknown fixture task: {task_id}")
        self.task_id = task_id


def load_suite(suite_name: str) -> FixtureSuite:
    if suite_name == "fixture_smoke":
        return FixtureSuite(name="fixture_smoke", tasks=(_fixture_tasks()[0],))
    if suite_name == "fixture_12":
        return FixtureSuite(name="fixture_12", tasks=tuple(_fixture_tasks()))
    raise UnknownFixtureSuiteError(suite_name)


def load_task(task_id: str) -> FixtureTask:
    for task in _fixture_tasks():
        if task.task_id == task_id:
            return task
    raise UnknownFixtureTaskError(task_id)


def retrieval_modes() -> tuple[str, ...]:
    return ("none", "repo", "repo+failure", "repo+failure+trace")


def _fixture_tasks() -> list[FixtureTask]:
    return [
        _task(
            task_id="calc_001_operator_precedence",
            prompt="Fix solve() so it returns the operator-precedence result for 2 + 3 * 4.",
            broken_return="20",
            expected_return="14",
        ),
        _task(
            task_id="list_002_reverse",
            prompt="Fix solve() so it returns the input list in reverse order.",
            broken_return="[1, 2, 3]",
            expected_return="[3, 2, 1]",
        ),
        _task(
            task_id="text_003_slugify",
            prompt="Fix solve() so it lowercases and hyphenates a title.",
            broken_return="'Hello World'",
            expected_return="'hello-world'",
        ),
        _task(
            task_id="text_004_palindrome",
            prompt="Fix solve() so it recognizes the mixed-case palindrome.",
            broken_return="False",
            expected_return="True",
        ),
        _task(
            task_id="stats_005_median",
            prompt="Fix solve() so it returns the median of the odd-length series.",
            broken_return="7",
            expected_return="5",
        ),
        _task(
            task_id="dict_006_merge_counts",
            prompt="Fix solve() so it merges duplicate word counts.",
            broken_return="{'red': 1, 'blue': 1}",
            expected_return="{'red': 2, 'blue': 1}",
        ),
        _task(
            task_id="date_007_iso_format",
            prompt="Fix solve() so it returns the expected ISO date string.",
            broken_return="'04/28/2026'",
            expected_return="'2026-04-28'",
        ),
        _task(
            task_id="path_008_extension",
            prompt="Fix solve() so it returns the final extension for an archive path.",
            broken_return="'tar'",
            expected_return="'gz'",
        ),
        _task(
            task_id="math_009_clamp",
            prompt="Fix solve() so it clamps the value into the inclusive range.",
            broken_return="17",
            expected_return="10",
        ),
        _task(
            task_id="set_010_unique_sorted",
            prompt="Fix solve() so it returns sorted unique values.",
            broken_return="[3, 1, 3, 2]",
            expected_return="[1, 2, 3]",
        ),
        _task(
            task_id="json_011_nested_lookup",
            prompt="Fix solve() so it returns the nested JSON-like value.",
            broken_return="None",
            expected_return="'ready'",
        ),
        _task(
            task_id="logic_012_truth_table",
            prompt="Fix solve() so it implements the expected boolean branch.",
            broken_return="False",
            expected_return="True",
        ),
    ]


def _task(
    *,
    task_id: str,
    prompt: str,
    broken_return: str,
    expected_return: str,
) -> FixtureTask:
    return FixtureTask(
        task_id=task_id,
        prompt=prompt,
        files={
            "README.md": f"# {task_id}\n\n{prompt}\n",
            "src/solution.py": _solution_file(broken_return),
            "tests/test_solution.py": _test_file(expected_return),
        },
        expected_files={"src/solution.py": _solution_file(expected_return)},
    )


def _solution_file(return_expression: str) -> str:
    return "\n".join(
        [
            "def solve():",
            f"    return {return_expression}",
            "",
        ]
    )


def _test_file(expected_return: str) -> str:
    return "\n".join(
        [
            "from pathlib import Path",
            "import sys",
            "",
            "sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))",
            "",
            "from solution import solve",
            "",
            "",
            "def test_solution():",
            f"    expected = {expected_return}",
            "    got = solve()",
            "    assert got == expected",
            "",
            "",
            "if __name__ == '__main__':",
            "    try:",
            "        test_solution()",
            "    except AssertionError:",
            "        expected = " + expected_return,
            "        got = solve()",
            "        print('________________________ test_solution ________________________')",
            "        print(f'E       assert {got!r} == {expected!r}')",
            "        print('tests/test_solution.py:11: AssertionError')",
            "        print('FAILED tests/test_solution.py::test_solution - assert mismatch')",
            "        raise SystemExit(1)",
            "",
        ]
    )
