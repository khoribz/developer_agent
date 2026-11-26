"""The agent loop: model, tool calls, tool results, until a final answer or a limit."""

import copy
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from developer_agent.budget import Baseline, estimate_cost, estimate_prompt_tokens
from developer_agent.compaction import compact
from developer_agent.events import (
    CompactionEvent,
    Event,
    LLMCallEvent,
    RunFinishedEvent,
    ToolCallEvent,
)
from developer_agent.history import History
from developer_agent.llm import (
    ContextOverflowError,
    FatalLLMError,
    LLMClient,
    LLMError,
    TransientLLMError,
)
from developer_agent.settings import HarnessSettings, ModelPrice
from developer_agent.tools.base import ToolResult
from developer_agent.tools.registry import ToolRegistry
from developer_agent.types import LLMResponse, Message, RunResult, ToolCall, ToolSpec

MAX_ECHO_CHARS = 500
SHORTER_STEP = (
    "Your response was cut off at the length limit. Take a shorter step: "
    "for example, make one tool call, or write a large file in parts."
)
CUT_OFF_RESULT = f"Not executed. {SHORTER_STEP}"
NOT_RUN_RESULT = "Not executed: the run is stopping because of a repeated failing call."
LLM_ERROR_REASONS: dict[type[LLMError], str] = {
    ContextOverflowError: "context_overflow",
    FatalLLMError: "llm_fatal",
    TransientLLMError: "llm_unavailable",
}


@dataclass
class _State:
    steps: int = 0
    cost_usd: float = 0.0
    cut_offs: int = 0
    failed_call: str | None = None
    failures: int = 0
    baseline: Baseline | None = None
    # The server rejected the last request as too long
    overflowed: bool = False


class AgentLoop:
    def __init__(
        self,
        client: LLMClient,
        registry: ToolRegistry,
        settings: HarnessSettings,
        price: ModelPrice,
        *,
        on_event: Callable[[Event], None] = lambda event: None,
        clock: Callable[[], float] = time.monotonic,
        compaction: bool = True,
        on_rewrite: Callable[[Sequence[Message]], str | None] = lambda messages: None,
    ) -> None:
        """`on_rewrite` receives the new history after each compaction.

        A returned text is added to that history as a message for the model.
        """
        self._compaction = compaction
        self._on_rewrite = on_rewrite
        self._client = client
        self._registry = registry
        self._settings = settings
        self._price = price
        self._emit = on_event
        self._clock = clock

    def run(self, system_prompt: str, task: str) -> RunResult:
        state = _State()
        result = self._steps(History(system_prompt, task), state)
        self._emit(RunFinishedEvent(result))
        return result

    def _steps(self, history: History, state: _State) -> RunResult:
        tools = self._registry.specs()
        while state.steps < self._settings.max_steps:
            # The limit can be exceeded by at most the cost of one call
            if state.cost_usd >= self._settings.max_cost_usd:
                return _finish(state, "failed", "budget_exceeded")
            if result := self._fit_context(history, tools, state):
                return result
            sent = history.messages
            started = self._clock()
            try:
                response = self._client.complete(sent, tools)
            except ContextOverflowError as error:
                if self._compaction and not state.overflowed:
                    # Compact and send the same step once more
                    state.overflowed = True
                    continue
                state.steps += 1
                return _finish(state, "failed", "context_overflow", detail=str(error))
            except LLMError as error:
                state.steps += 1
                reason = LLM_ERROR_REASONS.get(type(error), "llm_error")
                return _finish(state, "failed", reason, detail=str(error))
            state.steps += 1
            state.overflowed = False
            usage = response.usage
            # The response itself becomes the message after the ones that were sent
            state.baseline = Baseline(usage.prompt_tokens + usage.completion_tokens, len(sent) + 1)
            self._account(state, state.steps, response, self._clock() - started, "step")
            if result := self._handle(response, history, state):
                return result
        return _finish(state, "failed", "step_limit")

    def _fit_context(
        self, history: History, tools: list[ToolSpec], state: _State
    ) -> RunResult | None:
        """Compact the history if the next request would be too large."""
        settings = self._settings
        messages = history.messages
        estimate = estimate_prompt_tokens(messages, tools, settings, state.baseline)
        if not self._compaction:
            prompt = estimate - settings.response_reserve_tokens
            if prompt <= settings.context_window:
                return None
            detail = f"about {prompt} tokens do not fit the window of {settings.context_window}"
            return _finish(state, "failed", "context_overflow", detail=detail)
        if estimate < settings.high_tokens and not state.overflowed:
            return None

        step = state.steps + 1
        outcome = compact(self._client, settings, messages, tools, estimate, clock=self._clock)
        cost = 0.0
        if outcome.summary:
            cost = self._account(
                state, step, outcome.summary.response, outcome.summary.duration_s, "summary"
            )
        self._emit(
            CompactionEvent(
                step,
                outcome.stage,
                outcome.before_tokens,
                outcome.after_tokens,
                cost,
                outcome.problem,
            )
        )
        if outcome.messages is None:
            detail = f"compaction cannot make the history fit: {outcome.after_tokens} tokens left"
            return _finish(state, "failed", "context_overflow", detail=detail)
        history.replace(outcome.messages)
        state.baseline = None
        if notice := self._on_rewrite(history.messages):
            history.add_user(notice)
        if state.cost_usd >= settings.max_cost_usd:
            return _finish(state, "failed", "budget_exceeded")
        return None

    def _account(
        self,
        state: _State,
        step: int,
        response: LLMResponse,
        duration_s: float,
        kind: Literal["step", "summary"],
    ) -> float:
        cost = estimate_cost(response.usage, self._price)
        state.cost_usd += cost
        self._emit(LLMCallEvent(step, response, cost, duration_s, kind))
        return cost

    def _handle(self, response: LLMResponse, history: History, state: _State) -> RunResult | None:
        """Act on one response. A returned result ends the run."""
        refusal = response.message.get("refusal")
        if response.finish_reason == "content_filter":
            return _finish(state, "refused", "content_filter")
        if refusal and not response.tool_calls:
            return _finish(state, "refused", "refusal", answer=str(refusal))
        if response.finish_reason == "length":
            return self._handle_cut_off(response, history, state)
        state.cut_offs = 0
        if response.tool_calls:
            return self._execute(response, history, state)
        if response.finish_reason == "stop":
            return _finish(state, "completed", answer=response.content or "")
        return _finish(
            state, "failed", "unexpected_finish_reason", detail=response.finish_reason[:100]
        )

    def _handle_cut_off(
        self, response: LLMResponse, history: History, state: _State
    ) -> RunResult | None:
        state.cut_offs += 1
        if state.cut_offs > self._settings.max_length_retries:
            return _finish(state, "failed", "length_limit")
        if not response.tool_calls:
            history.add_assistant({"role": "assistant", "content": response.content or ""})
            history.add_user(SHORTER_STEP)
            return None
        # The arguments may be cut off even if they parse, so nothing is executed
        history.add_assistant(_replayable(response))
        for call in response.tool_calls:
            self._record(history, state, call, ToolResult(CUT_OFF_RESULT, ok=False))
        return None

    def _execute(self, response: LLMResponse, history: History, state: _State) -> RunResult | None:
        history.add_assistant(_replayable(response))
        stopping = False
        # Every call id gets a result, in order
        for call in response.tool_calls:
            if stopping:
                self._record(history, state, call, ToolResult(NOT_RUN_RESULT, ok=False))
                continue
            result = self._run_call(call)
            repeats = _count_repeats(state, call, result)
            if repeats >= self._settings.repeat_warn_after:
                warning = (
                    f"\nThe same call has failed {repeats} times in a row. Change the arguments "
                    "or try another approach; repeating it will stop the run."
                )
                result = ToolResult(result.output + warning, ok=False)
            stopping = repeats >= self._settings.repeat_stop_after
            self._record(history, state, call, result)
        return _finish(state, "failed", "repeated_failure") if stopping else None

    def _run_call(self, call: ToolCall) -> ToolResult:
        arguments = _parse_arguments(call.arguments)
        if arguments is None:
            received = call.arguments[:MAX_ECHO_CHARS]
            return ToolResult(
                f"Not executed: the arguments are not a valid JSON object. Received: {received}",
                ok=False,
            )
        return self._registry.run(call.name, arguments)

    def _record(self, history: History, state: _State, call: ToolCall, result: ToolResult) -> None:
        history.add_tool_result(call.id, result.output)
        self._emit(ToolCallEvent(state.steps, call, result))


def _parse_arguments(raw: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(raw)
    except ValueError, RecursionError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _replayable(response: LLMResponse) -> Message:
    """The message as the server sent it, except that broken arguments become `{}`.

    A server may reject a history with broken arguments; the tool result quotes them.
    """
    message = copy.deepcopy(response.message)
    for raw, call in zip(message.get("tool_calls") or [], response.tool_calls, strict=False):
        if _parse_arguments(call.arguments) is None:
            raw["function"]["arguments"] = "{}"
    return message


def _count_repeats(state: _State, call: ToolCall, result: ToolResult) -> int:
    """How many times in a row this same call has failed; 0 after a success."""
    if result.ok:
        state.failed_call, state.failures = None, 0
        return 0
    arguments = _parse_arguments(call.arguments)
    normalized = call.arguments if arguments is None else json.dumps(arguments, sort_keys=True)
    key = f"{call.name}\0{normalized}"
    state.failures = state.failures + 1 if key == state.failed_call else 1
    state.failed_call = key
    return state.failures


def _finish(
    state: _State,
    status: Literal["completed", "failed", "refused"],
    reason: str | None = None,
    *,
    answer: str | None = None,
    detail: str | None = None,
) -> RunResult:
    return RunResult(
        status, state.steps, reason, answer=answer, detail=detail, cost_usd=state.cost_usd
    )
