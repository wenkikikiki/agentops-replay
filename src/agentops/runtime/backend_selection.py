from __future__ import annotations

from agentops.config import AgentOpsEnvironment, AgentOpsSettings
from agentops.runtime.fake_backend import FakeSandboxBackend
from agentops.runtime.sandbox_backend import SandboxBackend
from agentops.runtime.sbx_backend import SbxSandboxBackend


class UnsupportedSandboxBackendError(ValueError):
    def __init__(self, backend_name: str) -> None:
        super().__init__(f"unsupported sandbox backend: {backend_name}")
        self.backend_name = backend_name


class FakeBackendNotAllowedError(PermissionError):
    def __init__(self, env: AgentOpsEnvironment) -> None:
        super().__init__(f"fake sandbox backend is allowed only when AGENTOPS_ENV=test, got {env}")
        self.env = env


def select_sandbox_backend(settings: AgentOpsSettings) -> SandboxBackend:
    if settings.sandbox_backend == "fake":
        if settings.env is not AgentOpsEnvironment.TEST:
            raise FakeBackendNotAllowedError(settings.env)
        return FakeSandboxBackend()
    if settings.sandbox_backend == "sbx":
        return SbxSandboxBackend()
    raise UnsupportedSandboxBackendError(settings.sandbox_backend)
