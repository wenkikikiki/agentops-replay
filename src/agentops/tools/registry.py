from __future__ import annotations

from dataclasses import dataclass

from agentops.tools.permissions import PermissionClass

FORBIDDEN_TOOL_NAMES = frozenset(
    {
        "host_shell",
        "docker_run_backend",
        "mount_docker_socket",
        "direct_vector_db_query_from_sandbox",
    }
)


class ToolRegistryError(RuntimeError):
    pass


class DuplicateToolError(ToolRegistryError):
    def __init__(self, tool_name: str) -> None:
        super().__init__(f"tool already registered: {tool_name}")
        self.tool_name = tool_name


class ForbiddenToolError(ToolRegistryError):
    def __init__(self, tool_name: str) -> None:
        super().__init__(f"forbidden tool cannot be registered: {tool_name}")
        self.tool_name = tool_name


class UnknownToolError(ToolRegistryError):
    def __init__(self, tool_name: str) -> None:
        super().__init__(f"unknown tool: {tool_name}")
        self.tool_name = tool_name


class ToolApprovalRequiredError(ToolRegistryError):
    def __init__(self, tool_name: str) -> None:
        super().__init__(f"tool requires explicit approval: {tool_name}")
        self.tool_name = tool_name


class ToolRunMismatchError(ToolRegistryError):
    def __init__(self, message: str) -> None:
        super().__init__(message)


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    permission: PermissionClass
    description: str


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition) -> None:
        if definition.name in FORBIDDEN_TOOL_NAMES:
            raise ForbiddenToolError(definition.name)
        if definition.name in self._tools:
            raise DuplicateToolError(definition.name)
        self._tools[definition.name] = definition

    def get(self, tool_name: str) -> ToolDefinition:
        definition = self._tools.get(tool_name)
        if definition is None:
            raise UnknownToolError(tool_name)
        return definition

    def require_allowed(self, tool_name: str, *, approved: bool = False) -> ToolDefinition:
        definition = self.get(tool_name)
        if definition.permission == PermissionClass.EXTERNAL_WRITE and not approved:
            raise ToolApprovalRequiredError(tool_name)
        return definition

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))


def default_tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    for definition in [
        ToolDefinition("read_file", PermissionClass.READ_ONLY, "Read a workspace file."),
        ToolDefinition("write_file", PermissionClass.MUTATES_WORKSPACE, "Write a workspace file."),
        ToolDefinition(
            "apply_patch",
            PermissionClass.MUTATES_WORKSPACE,
            "Apply a text replacement patch to a workspace file.",
        ),
        ToolDefinition("run_command", PermissionClass.SANDBOX_COMMAND, "Run a sandbox command."),
        ToolDefinition(
            "retrieve_repo_context",
            PermissionClass.RETRIEVAL,
            "Retrieve repository evidence.",
        ),
        ToolDefinition(
            "retrieve_failure_context",
            PermissionClass.RETRIEVAL,
            "Retrieve failure evidence.",
        ),
        ToolDefinition(
            "retrieve_similar_patch_cases",
            PermissionClass.RETRIEVAL,
            "Retrieve similar successful patch cases.",
        ),
        ToolDefinition(
            "inspect_evidence", PermissionClass.RETRIEVAL, "Inspect one evidence chunk."
        ),
    ]:
        registry.register(definition)
    return registry
