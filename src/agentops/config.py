from __future__ import annotations

from enum import StrEnum

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentOpsEnvironment(StrEnum):
    DEVELOPMENT = "development"
    TEST = "test"
    PRODUCTION = "production"


class AgentOpsSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENTOPS_", extra="ignore")

    env: AgentOpsEnvironment = AgentOpsEnvironment.DEVELOPMENT
    sandbox_backend: str = Field(default="sbx")


def load_settings() -> AgentOpsSettings:
    return AgentOpsSettings()
