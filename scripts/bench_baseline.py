"""Run the original agent, task.py, as benchmark configuration A.

    uv run python scripts/bench_baseline.py --workspace DIR --log runs/a1.jsonl

task.py is not changed. This wrapper replaces `requests.post` while the agent
runs, and only to:

- add a timeout to the HTTP request (task.py sends none);
- record `usage` of every LLM call to a JSONL file;
- stop the run at the step limit, the artificial context window and the cost
  limit, the same limits the new agent gets;
- with --compat-params, drop `temperature` and send `max_completion_tokens`
  instead of `max_tokens`, for models that reject the request of task.py.

The agent's bash tool runs in the working directory of this process, so the
wrapper changes into the workspace. LLM_* and OPENAI_* variables are removed
from the environment before the agent starts, so its commands cannot read them.
The agent's console output goes to a transcript file.
"""

import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, TextIO

import requests

from developer_agent.budget import estimate_cost
from developer_agent.config import ConfigError, LLMSettings, load_llm_settings
from developer_agent.settings import HarnessSettings, ModelPrice
from developer_agent.types import Usage

REPO = Path(__file__).resolve().parent.parent
# Python puts the directory of the script on the path, not the root where task.py is.
# PYTHONPATH would not do: the agent's commands would inherit it.
sys.path.append(str(REPO))

import task  # noqa: E402 - needs the path above

ENV_FILE = REPO / ".env"
DEFAULT_TASK = REPO / "bench" / "task.md"
SECRET_ENV_PREFIXES = ("LLM_", "OPENAI_")
SUCCESSFUL_TOOL_RESULT = re.compile(r"Exit code: 0(\n|$)")

type PostFn = Callable[..., Any]
"""Same calling convention as `requests.post`."""


class StopRun(Exception):
    """A benchmark limit was reached; the reason goes into the log."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Limits:
    max_steps: int
    context_window: int
    max_cost_usd: float
    timeout_s: float


@dataclass(frozen=True)
class RunSummary:
    status: Literal["completed", "failed"]
    """'completed' means the agent stopped by itself; the checker decides success."""
    reason: str | None
    steps: int
    tool_calls: int
    tool_errors: int
    cost_usd: float
    duration_s: float


@dataclass
class Recorder:
    """Stands in for `requests.post` while task.py runs."""

    post_fn: PostFn
    limits: Limits
    price: ModelPrice
    log: TextIO
    compat_params: bool = False
    clock: Callable[[], float] = time.monotonic
    steps: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    cost_usd: float = 0.0
    _messages_seen: int = field(default=0, repr=False)

    def post(self, url: str, *, json: Mapping[str, Any], **kwargs: Any) -> Any:
        # `json` is the keyword task.py passes: the payload of the request
        payload = self._adapt(json)
        self._count_tool_results(payload.get("messages", []))
        if self.steps >= self.limits.max_steps:
            raise StopRun("step_limit")
        if self.steps == 0:
            write_record(self.log, {"event": "first_request", **_prefix_size(payload)})

        kwargs["timeout"] = self.limits.timeout_s
        started = self.clock()
        response = self.post_fn(url, json=payload, **kwargs)
        duration = self.clock() - started
        self.steps += 1
        if response.status_code != 200:
            write_record(
                self.log,
                {"event": "llm_error", "step": self.steps, "status_code": response.status_code},
            )
            return response  # task.py raises on it

        body = response.json()
        usage = parse_usage(body.get("usage"))
        if usage is None:
            raise StopRun("no_usage")
        choice = (body.get("choices") or [{}])[0]
        calls = len((choice.get("message") or {}).get("tool_calls") or [])
        cost = estimate_cost(usage, self.price)
        self.cost_usd += cost
        self.tool_calls += calls
        write_record(
            self.log,
            {
                "event": "llm_call",
                "kind": "step",
                "step": self.steps,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "cached_tokens": usage.cached_tokens,
                "reasoning_tokens": usage.reasoning_tokens,
                "cost_usd": cost,
                "duration_s": round(duration, 3),
                "finish_reason": choice.get("finish_reason"),
                "tool_calls": calls,
            },
        )
        if usage.prompt_tokens > self.limits.context_window:
            raise StopRun("context_overflow")
        if self.cost_usd > self.limits.max_cost_usd:
            raise StopRun("budget_exceeded")
        return response

    def _adapt(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """A shallow copy: task.py keeps appending to the same messages list."""
        adapted = dict(payload)
        if self.compat_params:
            adapted.pop("temperature", None)
            if "max_tokens" in adapted:
                adapted["max_completion_tokens"] = adapted.pop("max_tokens")
        return adapted

    def _count_tool_results(self, messages: list[dict[str, Any]]) -> None:
        for message in messages[self._messages_seen :]:
            if message.get("role") == "tool":
                content = str(message.get("content") or "")
                if not SUCCESSFUL_TOOL_RESULT.match(content):
                    self.tool_errors += 1
        self._messages_seen = len(messages)


def parse_usage(raw: object) -> Usage | None:
    """Usage of one call; missing cache fields stay None, never 0."""
    if not isinstance(raw, dict):
        return None
    prompt, completion = raw.get("prompt_tokens"), raw.get("completion_tokens")
    if not isinstance(prompt, int) or not isinstance(completion, int):
        return None
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        cached_tokens=_detail(raw, "prompt_tokens_details", "cached_tokens"),
        reasoning_tokens=_detail(raw, "completion_tokens_details", "reasoning_tokens"),
    )


def _detail(raw: dict[str, Any], group: str, key: str) -> int | None:
    details = raw.get(group)
    value = details.get(key) if isinstance(details, dict) else None
    return value if isinstance(value, int) else None


def _prefix_size(payload: Mapping[str, Any]) -> dict[str, int]:
    """Size of the system prompt and the tool definitions, the part every request repeats."""
    system = [m for m in payload.get("messages", []) if m.get("role") == "system"]
    return {
        "system_bytes": len(json.dumps(system, ensure_ascii=False).encode()),
        "tools_bytes": len(json.dumps(payload.get("tools", []), ensure_ascii=False).encode()),
    }


def write_record(log: TextIO, record: Mapping[str, Any]) -> None:
    log.write(json.dumps(record, ensure_ascii=False) + "\n")
    log.flush()


def scrub_environment(environ: MutableMapping[str, str] = os.environ) -> None:
    for key in [key for key in environ if key.startswith(SECRET_ENV_PREFIXES)]:
        del environ[key]


@contextlib.contextmanager
def _patched_post(post: PostFn) -> Iterator[None]:
    original = requests.post
    requests.post = post
    try:
        yield
    finally:
        requests.post = original


def run_baseline(
    task_text: str,
    workspace: Path,
    *,
    llm: LLMSettings,
    limits: Limits,
    price: ModelPrice,
    log: TextIO,
    transcript: TextIO,
    compat_params: bool = False,
    post_fn: PostFn = requests.post,
    clock: Callable[[], float] = time.monotonic,
) -> RunSummary:
    recorder = Recorder(post_fn, limits, price, log, compat_params, clock)
    write_record(
        log,
        {
            "event": "run_start",
            "config": "baseline",
            "task_sha256": hashlib.sha256(task_text.encode()).hexdigest(),
            "max_steps": limits.max_steps,
            "context_window": limits.context_window,
            "max_cost_usd": limits.max_cost_usd,
            "compat_params": compat_params,
        },
    )
    task.LLM_BASE_URL, task.LLM_MODEL = llm.base_url, llm.model
    task.LLM_HEADERS["Authorization"] = f"Bearer {llm.api_key}"
    started = clock()
    status: Literal["completed", "failed"] = "completed"
    reason: str | None = None
    try:
        with (
            _patched_post(recorder.post),
            contextlib.chdir(workspace),
            contextlib.redirect_stdout(transcript),
        ):
            task.agent_loop(task_text)
    except StopRun as stop:
        status, reason = "failed", stop.reason
    except requests.HTTPError as error:
        code = error.response.status_code if error.response is not None else "?"
        status, reason = "failed", f"llm_error: HTTP {code}"
    except requests.RequestException as error:
        # The message may contain the URL: only the type goes into the log
        status, reason = "failed", f"llm_error: {type(error).__name__}"
    except Exception as error:  # boundary: a crash of task.py is a result, not a harness bug
        status, reason = "failed", f"crash: {type(error).__name__}"
    finally:
        task.LLM_HEADERS["Authorization"] = "Bearer ..."

    summary = RunSummary(
        status=status,
        reason=reason,
        steps=recorder.steps,
        tool_calls=recorder.tool_calls,
        tool_errors=recorder.tool_errors,
        cost_usd=recorder.cost_usd,
        duration_s=round(clock() - started, 3),
    )
    write_record(log, {"event": "run_end", **asdict(summary)})
    return summary


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    defaults = HarnessSettings()
    parser = argparse.ArgumentParser(description="Run task.py as the benchmark baseline.")
    parser.add_argument("--workspace", type=Path, required=True, help="a fresh copy of the task")
    parser.add_argument("--log", type=Path, required=True, help="JSONL file to write")
    parser.add_argument("--transcript", type=Path, help="console output of the agent")
    parser.add_argument("--task-file", type=Path, default=DEFAULT_TASK)
    parser.add_argument("--max-steps", type=int, default=defaults.max_steps)
    parser.add_argument("--context-window", type=int, default=defaults.context_window)
    parser.add_argument("--max-cost-usd", type=float, default=defaults.max_cost_usd)
    parser.add_argument("--timeout", type=float, default=defaults.llm_timeout_s)
    parser.add_argument("--compat-params", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    workspace = args.workspace.resolve()
    if not workspace.is_dir():
        print(f"not a directory: {args.workspace}", file=sys.stderr)
        return 2
    if workspace.is_relative_to(REPO):
        print("the workspace must be a copy outside the repository", file=sys.stderr)
        return 2
    try:
        llm = load_llm_settings(ENV_FILE)
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 2
    price = HarnessSettings().prices.get(llm.model)
    if price is None:
        print("no price for the model in LLM_MODEL: add it to settings.PRICES", file=sys.stderr)
        return 2
    scrub_environment()

    limits = Limits(args.max_steps, args.context_window, args.max_cost_usd, args.timeout)
    task_text = args.task_file.read_text(encoding="utf-8")
    transcript_path = args.transcript or args.log.with_suffix(".txt")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.log.open("w", encoding="utf-8") as log,
        transcript_path.open("w", encoding="utf-8") as transcript,
    ):
        summary = run_baseline(
            task_text,
            workspace,
            llm=llm,
            limits=limits,
            price=price,
            log=log,
            transcript=transcript,
            compat_params=args.compat_params,
        )
    print(json.dumps(asdict(summary)))
    return 0 if summary.status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
