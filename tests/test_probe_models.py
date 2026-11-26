from collections.abc import Sequence

import pytest

from developer_agent.llm import FatalLLMError, LLMClient
from developer_agent.settings import RequestParams
from developer_agent.types import LLMResponse, Message, ToolCall, ToolSpec, Usage
from probe_models import CHANGED, ORIGINAL, format_result, probe

CALL = ToolCall(id="a", name="bash", arguments='{"command": "ls"}')


class FakeClient:
    def __init__(self, outcome: LLMResponse | FatalLLMError) -> None:
        self.outcome = outcome

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMResponse:
        assert len(tools) == 1
        if isinstance(self.outcome, FatalLLMError):
            raise self.outcome
        return self.outcome


class Factory:
    def __init__(self, *outcomes: LLMResponse | FatalLLMError) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[tuple[str, RequestParams]] = []

    def __call__(self, model: str, request: RequestParams) -> LLMClient:
        self.requests.append((model, request))
        return FakeClient(self.outcomes.pop(0))


def reply(*calls: ToolCall) -> LLMResponse:
    return LLMResponse(None, calls, "tool_calls", Usage(1_000_000, 1_000_000), {})


def test_probe_stops_when_original_params_are_accepted() -> None:
    factory = Factory(reply(CALL))

    result = probe("gpt-4o-mini", factory)

    assert factory.requests == [("gpt-4o-mini", ORIGINAL)]
    assert result.accepted == ORIGINAL
    assert result.called_tool
    assert result.cost_usd == pytest.approx(0.75)
    assert result.errors == ()


def test_original_params_are_those_of_task_py() -> None:
    assert ORIGINAL == RequestParams(temperature=0.1, limit_param="max_tokens")


def test_probe_retries_rejected_model_with_changed_params() -> None:
    factory = Factory(FatalLLMError("HTTP 400: Unsupported parameter"), reply())

    result = probe("gpt-5-nano", factory)

    assert [request for _, request in factory.requests] == [ORIGINAL, CHANGED]
    assert result.accepted == CHANGED
    assert not result.called_tool
    assert result.errors == ("HTTP 400: Unsupported parameter",)


def test_probe_reports_model_that_rejects_both_requests() -> None:
    factory = Factory(FatalLLMError("HTTP 404: first"), FatalLLMError("HTTP 404: second"))

    result = probe("no-such-model", factory)

    assert result.accepted is None
    assert result.cost_usd is None
    assert result.errors == ("HTTP 404: first", "HTTP 404: second")
    assert "HTTP 404: second" in format_result(result)


def test_cost_is_unknown_without_a_price() -> None:
    result = probe("unlisted-model", Factory(reply(CALL)))

    assert result.cost_usd is None
    assert "cost unknown" in format_result(result)
