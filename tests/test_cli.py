import json
from pathlib import Path
from typing import Any

import pytest

from developer_agent.cli import main
from developer_agent.config import LLMSettings
from developer_agent.llm import FatalLLMError, LLMClient
from developer_agent.settings import HarnessSettings
from developer_agent.types import LLMResponse, Usage
from fakes import FakeClient, call, reply

KEY_MARKER = "sk-cli-secret-key"
URL_MARKER = "http://cli-secret-host/v1"


class Factory:
    def __init__(self, *script: LLMResponse | Exception) -> None:
        self.client = FakeClient(*script)
        self.settings: HarnessSettings | None = None

    def __call__(self, llm: LLMSettings, settings: HarnessSettings) -> LLMClient:
        self.settings = settings
        return self.client


@pytest.fixture
def env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / "env"
    path.write_text(f"LLM_BASE_URL={URL_MARKER}\nLLM_API_KEY={KEY_MARKER}\nLLM_MODEL=gpt-4o-mini\n")
    return path


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    path.mkdir()
    return path


def run(
    env_file: Path, workspace: Path, factory: Factory, *extra: str, task: str = "do it"
) -> tuple[int, list[dict[str, Any]]]:
    log = env_file.parent / "runs" / "log.jsonl"
    argv = [task, "--workspace", str(workspace), "--env-file", str(env_file), "--log", str(log)]
    code = main([*argv, *extra], client_factory=factory)
    if not log.exists():
        return code, []
    return code, [json.loads(line) for line in log.read_text().splitlines()]


def of_kind(records: list[dict[str, Any]], event: str) -> list[dict[str, Any]]:
    return [record for record in records if record["event"] == event]


def test_successful_run_exits_with_zero_and_logs_every_call(
    env_file: Path, workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    usage = Usage(prompt_tokens=1000, completion_tokens=100, cached_tokens=400)
    factory = Factory(
        reply(None, call("bash", '{"command": "echo hi"}'), usage=usage),
        reply("final answer", usage=usage),
    )

    code, records = run(env_file, workspace, factory)

    assert code == 0
    assert "final answer" in capsys.readouterr().out
    assert [record["event"] for record in records] == [
        "run_start",
        "first_request",
        "llm_call",
        "tool_call",
        "llm_call",
        "run_end",
    ]
    start, first, llm_call, tool_call, _, end = records
    assert (start["config"], start["compaction"]) == ("full", True)
    assert (start["max_steps"], start["context_window"]) == (40, 24_000)
    assert first["system_bytes"] > 0
    assert first["tools_bytes"] > 0
    # gpt-4o-mini: 600 input, 400 cached and 100 output tokens
    cost = (600 * 0.15 + 400 * 0.075 + 100 * 0.60) / 1_000_000
    assert llm_call == {
        "event": "llm_call",
        "kind": "step",
        "step": 1,
        "prompt_tokens": 1000,
        "completion_tokens": 100,
        "cached_tokens": 400,
        "reasoning_tokens": None,
        "cost_usd": pytest.approx(cost),
        "duration_s": llm_call["duration_s"],
        "finish_reason": "tool_calls",
        "tool_calls": 1,
    }
    assert tool_call == {
        "event": "tool_call",
        "step": 1,
        "name": "bash",
        "target": None,
        "ok": True,
        "output_bytes": tool_call["output_bytes"],
    }
    assert (end["status"], end["reason"], end["steps"]) == ("completed", None, 2)
    assert (end["tool_calls"], end["tool_errors"]) == (1, 0)
    assert end["cost_usd"] == pytest.approx(2 * cost)
    assert end["duration_s"] >= 0


def test_log_names_the_tool_behind_use_tool_and_counts_errors(
    env_file: Path, workspace: Path
) -> None:
    use = '{"name": "read_file", "arguments": {"path": "x"}}'
    factory = Factory(reply(None, call("use_tool", use)), reply("done"))

    _, records = run(env_file, workspace, factory)

    [tool_call] = of_kind(records, "tool_call")
    assert (tool_call["name"], tool_call["target"], tool_call["ok"]) == (
        "use_tool",
        "read_file",
        False,
    )
    assert of_kind(records, "run_end")[0]["tool_errors"] == 1


def test_log_and_console_have_no_secrets_or_tool_data(
    env_file: Path, workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (workspace / "data.txt").write_text("FILE-CONTENT-MARKER")
    factory = Factory(
        reply(None, call("bash", '{"command": "cat data.txt; env"}')),
        FatalLLMError("HTTP 400: bad request"),
    )

    code, records = run(env_file, workspace, factory)

    assert code == 1
    logged = json.dumps(records)
    console = capsys.readouterr()
    for secret in (KEY_MARKER, URL_MARKER):
        assert secret not in logged + console.out + console.err
    assert "FILE-CONTENT-MARKER" not in logged
    assert "data.txt" not in logged
    end = of_kind(records, "run_end")[0]
    assert (end["status"], end["reason"]) == ("failed", "llm_fatal")
    assert end["detail"] == "HTTP 400: bad request"


def test_terminal_escape_codes_are_not_printed(
    env_file: Path, workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(env_file, workspace, Factory(reply("a\x1b]0;title\x07b\nsecond line")))

    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "\x07" not in out
    assert "b\nsecond line" in out


def test_options_reach_the_settings(env_file: Path, workspace: Path) -> None:
    factory = Factory(reply("done"))
    options = ["--max-steps", "7", "--context-window", "30000", "--max-cost-usd", "0.2"]

    _, records = run(env_file, workspace, factory, *options)

    assert factory.settings is not None
    assert factory.settings.max_steps == 7
    assert factory.settings.context_window == 30_000
    assert factory.settings.max_cost_usd == 0.2
    assert records[0]["max_cost_usd"] == 0.2


@pytest.mark.parametrize(
    ("extra", "compaction", "names"),
    [
        ([], True, ["bash", "load", "use_tool"]),
        (
            ["--mode", "eager", "--no-compaction"],
            False,
            ["bash", "read_file", "write_file", "edit_file", "grep", "run_tests"],
        ),
    ],
)
def test_mode_selects_tools_and_compaction(
    env_file: Path, workspace: Path, extra: list[str], compaction: bool, names: list[str]
) -> None:
    factory = Factory(reply("done"))

    _, records = run(env_file, workspace, factory, *extra)

    assert records[0]["compaction"] is compaction
    assert [spec["function"]["name"] for spec in factory.client.requests[0].tools] == names


def test_compaction_is_logged_and_the_summary_call_is_marked(
    env_file: Path, workspace: Path
) -> None:
    # A task too long for a small window cannot be compacted
    factory = Factory()

    code, records = run(
        env_file, workspace, factory, "--context-window", "11000", task="x" * 40_000
    )

    assert code == 1
    [compaction] = of_kind(records, "compaction")
    assert compaction["stage"] == "failed"
    assert compaction["before_tokens"] > compaction["after_tokens"] - 1
    assert of_kind(records, "run_end")[0]["reason"] == "context_overflow"


def test_refusal_is_a_failure(env_file: Path, workspace: Path) -> None:
    code, _ = run(env_file, workspace, Factory(reply(None, refusal="no")))

    assert code == 1


@pytest.mark.parametrize(
    "extra",
    [
        ["--max-steps", "0"],
        ["--max-cost-usd", "-1"],
        # The tail of 4000 tokens does not fit under 40% of this window
        ["--context-window", "5000"],
    ],
)
def test_bad_limits_are_a_configuration_error(
    env_file: Path, workspace: Path, extra: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    code, records = run(env_file, workspace, Factory(), *extra)

    assert code == 2
    assert records == []
    assert capsys.readouterr().err


def test_missing_settings_are_a_configuration_error(
    env_file: Path, workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env_file.write_text(f"LLM_API_KEY={KEY_MARKER}\n")

    code, _ = run(env_file, workspace, Factory())

    assert code == 2
    error = capsys.readouterr().err
    assert "LLM_MODEL" in error
    assert KEY_MARKER not in error


def test_model_without_a_price_is_a_configuration_error(
    env_file: Path, workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env_file.write_text(env_file.read_text().replace("gpt-4o-mini", "private-model-name"))

    code, _ = run(env_file, workspace, Factory())

    assert code == 2
    error = capsys.readouterr().err
    assert "price" in error
    assert "private-model-name" not in error


def test_missing_workspace_is_a_configuration_error(env_file: Path, tmp_path: Path) -> None:
    assert run(env_file, tmp_path / "absent", Factory())[0] == 2


def test_unwritable_log_is_a_configuration_error(env_file: Path, workspace: Path) -> None:
    argv = ["task", "--workspace", str(workspace), "--env-file", str(env_file)]

    assert main([*argv, "--log", str(workspace)], client_factory=Factory()) == 2


def test_wrong_arguments_exit_with_two() -> None:
    with pytest.raises(SystemExit) as error:
        main(["--mode", "other", "task"])

    assert error.value.code == 2
