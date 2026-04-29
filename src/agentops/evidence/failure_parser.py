from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from uuid import UUID

from agentops.runs.records import JsonValue

PYTEST_HEADER_RE = re.compile(r"^_+\s+(?P<test_name>test_[^\s]+)\s+_+$")
PYTEST_FAILED_RE = re.compile(r"^FAILED\s+(?P<nodeid>\S+)")
PROJECT_FRAME_RE = re.compile(r"^(?P<path>(?:src|tests)/[^:]+\.py):(?P<line>\d+):")
ASSERT_EQUAL_RE = re.compile(r"E\s+assert\s+(?P<got>.+?)\s*==\s*(?P<expected>.+)$")


@dataclass(frozen=True)
class PytestFailure:
    framework: str
    test_name: str
    assertion_kind: str
    top_project_stack_frame: str
    normalized_error_message: str
    command_event_id: UUID
    checkpoint_id: UUID
    failure_signature: str

    def metadata(self) -> dict[str, JsonValue]:
        return {
            "framework": self.framework,
            "test_name": self.test_name,
            "assertion_kind": self.assertion_kind,
            "top_project_stack_frame": self.top_project_stack_frame,
            "normalized_error_message": self.normalized_error_message,
            "command_event_id": str(self.command_event_id),
            "checkpoint_id": str(self.checkpoint_id),
            "failure_signature": self.failure_signature,
        }

    def content(self) -> str:
        return "\n".join(
            [
                f"framework: {self.framework}",
                f"test: {self.test_name}",
                f"assertion: {self.assertion_kind}",
                f"frame: {self.top_project_stack_frame}",
                f"message: {self.normalized_error_message}",
                f"signature: {self.failure_signature}",
            ]
        )


def parse_pytest_failures(
    output: str,
    *,
    command_event_id: UUID,
    checkpoint_id: UUID,
) -> list[PytestFailure]:
    test_name = _test_name(output)
    if test_name is None:
        return []
    top_project_stack_frame = _top_project_stack_frame(output)
    assertion_kind, normalized_message = _assertion_details(output)
    failure_signature = compute_failure_signature(
        framework="pytest",
        test_name=test_name,
        assertion_kind=assertion_kind,
        top_project_stack_frame=top_project_stack_frame,
        normalized_error_message=normalized_message,
    )
    return [
        PytestFailure(
            framework="pytest",
            test_name=test_name,
            assertion_kind=assertion_kind,
            top_project_stack_frame=top_project_stack_frame,
            normalized_error_message=normalized_message,
            command_event_id=command_event_id,
            checkpoint_id=checkpoint_id,
            failure_signature=failure_signature,
        )
    ]


def compute_failure_signature(
    *,
    framework: str,
    test_name: str,
    assertion_kind: str,
    top_project_stack_frame: str,
    normalized_error_message: str,
) -> str:
    signature_input = "\n".join(
        [
            framework,
            test_name,
            assertion_kind,
            top_project_stack_frame,
            normalized_error_message,
        ]
    )
    return hashlib.sha256(signature_input.encode("utf-8")).hexdigest()


def _test_name(output: str) -> str | None:
    for line in output.splitlines():
        header_match = PYTEST_HEADER_RE.match(line.strip())
        if header_match is not None:
            return header_match.group("test_name")
    for line in output.splitlines():
        failed_match = PYTEST_FAILED_RE.match(line.strip())
        if failed_match is not None:
            return failed_match.group("nodeid").split("::")[-1]
    return None


def _top_project_stack_frame(output: str) -> str:
    for line in output.splitlines():
        frame_match = PROJECT_FRAME_RE.match(line.strip())
        if frame_match is not None:
            return f"{frame_match.group('path')}:{frame_match.group('line')}"
    return "unknown"


def _assertion_details(output: str) -> tuple[str, str]:
    for line in output.splitlines():
        match = ASSERT_EQUAL_RE.search(line.strip())
        if match is not None:
            got = _normalize_value(match.group("got"))
            expected = _normalize_value(match.group("expected"))
            return "assert_equal", f"expected {expected} got {got}"
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("E   "):
            return "assertion", _normalize_whitespace(stripped.removeprefix("E").strip())
    return "assertion", "pytest failure"


def _normalize_value(value: str) -> str:
    return _normalize_whitespace(value.strip().strip("'\""))


def _normalize_whitespace(value: str) -> str:
    return " ".join(value.split())
