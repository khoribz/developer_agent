"""LLM settings from the environment and a .env file."""

import os
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

KEYS = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")


class ConfigError(Exception):
    """Settings are missing. The message never contains setting values."""


@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    model: str
    api_key: str = field(repr=False)


def load_llm_settings(
    env_file: Path, environ: MutableMapping[str, str] = os.environ
) -> LLMSettings:
    """Read the LLM settings without exposing them to child processes.

    Values from .env are never written to the environment. LLM_* variables are
    removed from `environ`, so commands run by the agent do not inherit them.
    A non-empty environment variable takes precedence over .env.

    This does not stop a command from reading the .env file itself.

    Pass an explicit path: a .env found by searching the working directory could
    come from an untrusted project and redirect the API key to another server.
    """
    from_file = dotenv_values(env_file, interpolate=False)
    values = {key: (environ.pop(key, "") or from_file.get(key) or "").strip() for key in KEYS}
    if missing := [key for key, value in values.items() if not value]:
        raise ConfigError(f"Set {', '.join(missing)} in the environment or in {env_file.name}")
    return LLMSettings(
        base_url=values["LLM_BASE_URL"].rstrip("/"),
        model=values["LLM_MODEL"],
        api_key=values["LLM_API_KEY"],
    )
