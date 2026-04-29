from __future__ import annotations

from pathlib import Path


def test_nosec_suppressions_have_rationale() -> None:
    source_files = Path("src").rglob("*.py")

    violations: list[str] = []
    for source_file in source_files:
        lines = source_file.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if "# nosec" not in line:
                continue
            previous_line = lines[index - 1] if index > 0 else ""
            if "Bandit suppression rationale:" not in previous_line:
                violations.append(f"{source_file}:{index + 1}")

    assert violations == []
