import io
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import requests

import task
from bench_baseline import (
    REPO,
    Limits,
    RunSummary,
    main,
    parse_usage,
    run_baseline,
    scrub_environment,
)
from developer_agent.config import LLMSettings
from developer_agent.settings import ModelPrice
from developer_agent.types import Usage

API_KEY = "sk-test-secret"
LLM = LLMSettings(base_url="http://llm.test/v1", model="fake-model", api_key=API_KEY)
PRICE = ModelPrice(input=1.0, cached_input=0.1, output=2.0)
LIMITS = Limits(max_steps=5, context_window=24_000, max_cost_usd=1.0, timeout_s=7.0)


class FakeResponse:
    def __init__(self, body: dict[str, Any], status_code: int = 200) -> None:
        self.body = body
        self.status_code = status_code

    def json(self) -> dict[str, Any]:
        return self.body

    def raise_for_status(self) -> None:
        if self.status_code != 200:
            error = requests.HTTPError(f"{self.status_code} for {LLM.base_url}")
            error.response = self
            raise error


def usage(prompt: int = 1000, completion: int = 50, cached: int | None = 0) -> dict[str, Any]:
    raw: dict[str, Any] = {"prompt_tokens": prompt, "completion_tokens": completion}
    if cached is not None:
        raw["prompt_tokens_details"] = {"cached_tokens": cached}
    return raw


def bash_call(command: str, call_id: str = "c1", **usage_args: Any) -> FakeResponse:
    arguments = json.dumps({"command": command})
    call = {"id": call_id, "type": "function", "function": {"name": "bash", "arguments": arguments}}
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    choice = {"message": message, "finish_reason": "tool_calls"}
    return FakeResponse({"choices": [choice], "usage": usage(**usage_args)})


def answer(text: str = "done", **usage_args: Any) -> FakeResponse:
    choice = {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
    return FakeResponse({"choices": [choice], "usage": usage(**usage_args)})


@dataclass
class FakeServer:
    responses: list[FakeResponse]
    requests: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, url: str, **kwargs: Any) -> FakeResponse:
        # A snapshot: task.py keeps changing the messages and the headers afterwards
        self.requests.append({"url": url, **json.loads(json.dumps(kwargs))})
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


@dataclass
class Run:
    summary: RunSummary
    records: list[dict[str, Any]]
    transcript: str
    server: FakeServer


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    path.mkdir()
    return path


def run(
    workspace: Path, *responses: FakeResponse, limits: Limits = LIMITS, compat: bool = False
) -> Run:
    server = FakeServer(list(responses))
    log, transcript = io.StringIO(), io.StringIO()
    summary = run_baseline(
        "fix the bugs",
        workspace,
        llm=LLM,
        limits=limits,
        price=PRICE,
        log=log,
        transcript=transcript,
        compat_params=compat,
        post_fn=server,
    )
    records = [json.loads(line) for line in log.getvalue().splitlines()]
    return Run(summary, records, transcript.getvalue(), server)


def events(result: Run, name: str) -> list[dict[str, Any]]:
    return [record for record in result.records if record["event"] == name]


def test_tool_call_then_answer(workspace: Path) -> None:
    result = run(workspace, bash_call("echo hi > out.txt"), answer())

    assert result.summary.status == "completed"
    assert result.summary.reason is None
    assert (result.summary.steps, result.summary.tool_calls, result.summary.tool_errors) == (
        2,
        1,
        0,
    )
    assert (workspace / "out.txt").read_text() == "hi\n"
    assert "Agent finished" in result.transcript


def test_records_usage_of_every_call(workspace: Path) -> None:
    result = run(workspace, bash_call("true", cached=200), answer(prompt=1500, cached=None))

    calls = events(result, "llm_call")
    assert [call["prompt_tokens"] for call in calls] == [1000, 1500]
    assert [call["cached_tokens"] for call in calls] == [200, None]
    assert calls[0]["cost_usd"] == pytest.approx((800 * 1.0 + 200 * 0.1 + 50 * 2.0) / 1e6)
    assert result.summary.cost_usd == pytest.approx(sum(call["cost_usd"] for call in calls))
    [end] = events(result, "run_end")
    assert end["steps"] == 2


def test_records_size_of_system_prompt_and_tools(workspace: Path) -> None:
    result = run(workspace, answer())

    [first] = events(result, "first_request")
    assert first["tools_bytes"] == len(json.dumps(task.LLM_TOOLS).encode())
    assert first["system_bytes"] > len(task.SYSTEM_PROMPT)


def test_request_gets_timeout_and_key(workspace: Path) -> None:
    result = run(workspace, answer())

    [request] = result.server.requests
    assert request["timeout"] == LIMITS.timeout_s
    assert request["url"] == f"{LLM.base_url}/chat/completions"
    assert request["headers"]["Authorization"] == f"Bearer {API_KEY}"
    assert request["json"]["model"] == LLM.model


def test_key_is_removed_from_task_module_after_run(workspace: Path) -> None:
    run(workspace, answer())

    assert API_KEY not in task.LLM_HEADERS["Authorization"]


def test_request_params_are_unchanged_by_default(workspace: Path) -> None:
    result = run(workspace, answer())

    sent = result.server.requests[0]["json"]
    assert (sent["temperature"], sent["max_tokens"]) == (0.1, 4096)
    assert "max_completion_tokens" not in sent


def test_compat_params(workspace: Path) -> None:
    result = run(workspace, answer(), compat=True)

    sent = result.server.requests[0]["json"]
    assert "temperature" not in sent
    assert "max_tokens" not in sent
    assert sent["max_completion_tokens"] == 4096
    assert events(result, "run_start")[0]["compat_params"] is True


def test_step_limit(workspace: Path) -> None:
    result = run(workspace, bash_call("false"), limits=Limits(3, 24_000, 1.0, 7.0))

    assert (result.summary.status, result.summary.reason) == ("failed", "step_limit")
    assert len(result.server.requests) == 3
    assert result.summary.tool_calls == 3
    # The result of the last call is counted although no request carried it
    assert result.summary.tool_errors == 3


def test_context_overflow(workspace: Path) -> None:
    result = run(workspace, bash_call("true"), bash_call("true", prompt=24_001))

    assert (result.summary.status, result.summary.reason) == ("failed", "context_overflow")
    assert result.summary.steps == 2


def test_budget_exceeded(workspace: Path) -> None:
    big = Limits(max_steps=5, context_window=10_000_000, max_cost_usd=1.0, timeout_s=7.0)

    result = run(
        workspace, bash_call("true", prompt=600_000), bash_call("true", prompt=600_000), limits=big
    )

    assert (result.summary.status, result.summary.reason) == ("failed", "budget_exceeded")
    assert result.summary.steps == 2


def test_missing_usage_stops_the_run(workspace: Path) -> None:
    response = answer()
    del response.body["usage"]

    result = run(workspace, response)

    assert (result.summary.status, result.summary.reason) == ("failed", "no_usage")


def test_tool_errors_are_counted(workspace: Path) -> None:
    result = run(
        workspace,
        bash_call("exit 3", "a"),
        bash_call("echo ok", "b"),
        bash_call("false", "c"),
        answer(),
    )

    assert result.summary.tool_errors == 2


def test_http_error_does_not_leak_url_or_key(workspace: Path) -> None:
    result = run(workspace, FakeResponse({"error": {"message": "boom"}}, status_code=500))

    assert (result.summary.status, result.summary.reason) == ("failed", "llm_error: HTTP 500")
    assert events(result, "llm_error") == [{"event": "llm_error", "step": 1, "status_code": 500}]
    text = json.dumps(result.records) + result.transcript
    assert API_KEY not in text
    assert LLM.base_url not in text


def test_connection_error(workspace: Path) -> None:
    def refuse(url: str, **kwargs: Any) -> FakeResponse:
        raise requests.ConnectionError(f"cannot reach {url}")

    log = io.StringIO()
    summary = run_baseline(
        "task",
        workspace,
        llm=LLM,
        limits=LIMITS,
        price=PRICE,
        log=log,
        transcript=io.StringIO(),
        post_fn=refuse,
    )

    assert (summary.status, summary.reason) == ("failed", "llm_error: ConnectionError")
    assert LLM.base_url not in log.getvalue()


def test_crash_of_task_py_is_a_result(workspace: Path) -> None:
    response = bash_call("true")
    response.body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{bad"

    result = run(workspace, response)

    assert (result.summary.status, result.summary.reason) == ("failed", "crash: JSONDecodeError")


def test_requests_post_is_restored(workspace: Path) -> None:
    original = requests.post

    run(workspace, answer())

    assert requests.post is original


def test_working_directory_is_restored(workspace: Path) -> None:
    before = Path.cwd()

    run(workspace, answer())

    assert Path.cwd() == before


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (usage(10, 2, 4), Usage(10, 2, 4, None)),
        (usage(10, 2, None), Usage(10, 2, None, None)),
        (
            {
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "completion_tokens_details": {"reasoning_tokens": 1},
            },
            Usage(1, 2, None, 1),
        ),
        (None, None),
        ({"prompt_tokens": "1", "completion_tokens": 2}, None),
    ],
)
def test_parse_usage(raw: object, expected: Usage | None) -> None:
    assert parse_usage(raw) == expected


def test_scrub_environment() -> None:
    environ = {"LLM_API_KEY": "x", "OPENAI_API_KEY": "y", "PATH": "/bin"}

    scrub_environment(environ)

    assert environ == {"PATH": "/bin"}


def test_main_rejects_workspace_inside_repo(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--workspace", str(REPO / "bench" / "workspace"), "--log", os.devnull])

    assert code == 2
    assert "outside the repository" in capsys.readouterr().err


def test_main_rejects_missing_workspace(tmp_path: Path) -> None:
    assert main(["--workspace", str(tmp_path / "nope"), "--log", os.devnull]) == 2


def test_the_script_starts_on_its_own(tmp_path: Path) -> None:
    """Run as a real script: pytest's own import path must not hide a broken import."""
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}

    result = subprocess.run(  # noqa: S603 - fixed command
        [sys.executable, str(REPO / "scripts" / "bench_baseline.py"), "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
