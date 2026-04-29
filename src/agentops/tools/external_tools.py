from __future__ import annotations

from pathlib import Path

from agentops.tools.registry import ToolApprovalRequiredError


class ExternalWriteTool:
    def write_text(self, *, path: Path, content: str, approved: bool = False) -> None:
        if not approved:
            raise ToolApprovalRequiredError("external_write")
        path.write_text(content, encoding="utf-8")
