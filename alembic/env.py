from __future__ import annotations

import os
from logging.config import fileConfig

from sqlalchemy import create_engine, pool

from alembic import context

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = None


def database_url() -> str:
    configured_url = config.get_main_option("sqlalchemy.url")
    if configured_url:
        return _sqlalchemy_url(configured_url)
    env_url = os.environ.get("AGENTOPS_PGVECTOR_DSN")
    if env_url:
        return _sqlalchemy_url(env_url)
    msg = "set sqlalchemy.url or AGENTOPS_PGVECTOR_DSN before running Alembic"
    raise RuntimeError(msg)


def _sqlalchemy_url(url: str) -> str:
    if url.startswith("postgresql://"):
        return f"postgresql+psycopg://{url.removeprefix('postgresql://')}"
    return url


def run_migrations_offline() -> None:
    url = database_url()
    context.configure(url=url, target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    url = database_url()
    connectable = create_engine(url, poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
