import subprocess
import sys
from pathlib import Path

import pytest

from developer_agent.config import KEYS, ConfigError, load_llm_settings

ENV_TEXT = "LLM_BASE_URL=http://file/v1/\nLLM_API_KEY=file-key-${HOME}\nLLM_MODEL=file-model\n"


@pytest.fixture
def env_file(tmp_path: Path) -> Path:
    path = tmp_path / ".env"
    path.write_text(ENV_TEXT, encoding="utf-8")
    return path


def test_load_reads_file_literally(env_file: Path) -> None:
    settings = load_llm_settings(env_file, {})

    assert settings.base_url == "http://file/v1"
    assert settings.api_key == "file-key-${HOME}"


def test_load_prefers_environment_and_removes_it(env_file: Path) -> None:
    environ = {"LLM_API_KEY": "shell-key", "PATH": "/bin"}

    settings = load_llm_settings(env_file, environ)

    assert settings.api_key == "shell-key"
    assert environ == {"PATH": "/bin"}


def test_load_hides_settings_from_child_processes(
    env_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in KEYS:
        monkeypatch.setenv(key, "shell-value")

    load_llm_settings(env_file)
    code = "import os; print([k for k in os.environ if k.startswith('LLM_')])"
    child = subprocess.run(  # noqa: S603 - fixed command
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=True
    )

    assert child.stdout.strip() == "[]"


def test_repr_does_not_contain_api_key(env_file: Path) -> None:
    assert "file-key" not in repr(load_llm_settings(env_file, {}))


@pytest.mark.parametrize("text", ["", "LLM_API_KEY=\n", "LLM_API_KEY\n", "LLM_API_KEY='  '\n"])
def test_load_fails_on_missing_or_empty_values(tmp_path: Path, text: str) -> None:
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        load_llm_settings(path, {})


def test_error_does_not_contain_values(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as error:
        load_llm_settings(tmp_path / "absent", {"LLM_API_KEY": "shell-key"})

    assert "shell-key" not in str(error.value)
