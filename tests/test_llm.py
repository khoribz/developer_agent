import copy
import json
import os
from typing import Any

import pytest
import requests

from developer_agent.config import LLMSettings
from developer_agent.llm import (
    ContextOverflowError,
    FatalLLMError,
    HttpLLMClient,
    LLMClient,
    TransientLLMError,
)
from developer_agent.settings import HarnessSettings, RequestParams
from developer_agent.types import ToolCall, Usage

LLM = LLMSettings(base_url="http://secret-host/v1", model="test-model", api_key="sk-secret-key")
MESSAGES = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]


def response(
    status: int = 200, body: Any = None, headers: dict[str, str] | None = None
) -> requests.Response:
    result = requests.Response()
    result.status_code = status
    text = body if isinstance(body, str) else json.dumps(completion() if body is None else body)
    result._content = text.encode()
    result.headers.update(headers or {})
    return result


def completion(
    message: dict[str, Any] | None = None,
    finish_reason: str = "stop",
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": message or {"role": "assistant", "content": "done"},
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 2},
    }


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Transport:
    """Plays back scripted responses and records every request."""

    def __init__(self, *script: requests.Response | Exception, clock: Clock | None = None) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.clock = clock
        self.seconds_per_call = 0.0

    def __call__(self, url: str, **kwargs: Any) -> requests.Response:
        self.calls.append({"url": url, **copy.deepcopy(kwargs)})
        if self.clock:
            self.clock.now += self.seconds_per_call
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_client(
    transport: Transport,
    clock: Clock | None = None,
    settings: HarnessSettings | None = None,
) -> HttpLLMClient:
    clock = clock or Clock()
    return HttpLLMClient(
        LLM,
        settings or HarnessSettings(),
        post=transport,
        sleep=clock.sleep,
        clock=clock,
        jitter=lambda: 1.0,
    )


def test_client_satisfies_protocol() -> None:
    client: LLMClient = make_client(Transport(response()))

    assert client.complete(MESSAGES, TOOLS).content == "done"


def test_complete_parses_text_answer() -> None:
    result = make_client(Transport(response())).complete(MESSAGES, TOOLS)

    assert result.content == "done"
    assert result.tool_calls == ()
    assert result.finish_reason == "stop"
    assert result.usage == Usage(prompt_tokens=10, completion_tokens=2)


def test_complete_parses_tool_calls_and_keeps_raw_message() -> None:
    message = {
        "role": "assistant",
        "content": None,
        "refusal": None,
        "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "bash", "arguments": "{bad"}},
            {"id": "b", "type": "function", "function": {"name": "load", "arguments": "{}"}},
        ],
    }
    body = completion(message, finish_reason="tool_calls")

    result = make_client(Transport(response(body=body))).complete(MESSAGES, TOOLS)

    assert result.content is None
    assert result.tool_calls == (
        ToolCall(id="a", name="bash", arguments="{bad"),
        ToolCall(id="b", name="load", arguments="{}"),
    )
    assert result.message == message


def test_usage_reads_cached_and_reasoning_tokens() -> None:
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 7},
    }

    result = make_client(Transport(response(body=completion(usage=usage)))).complete(MESSAGES, [])

    assert result.usage == Usage(100, 20, cached_tokens=0, reasoning_tokens=7)


@pytest.mark.parametrize("details", [None, {}])
def test_usage_keeps_missing_fields_unknown(details: dict[str, int] | None) -> None:
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "prompt_tokens_details": details}

    result = make_client(Transport(response(body=completion(usage=usage)))).complete(MESSAGES, [])

    assert result.usage.cached_tokens is None
    assert result.usage.reasoning_tokens is None


def test_request_has_params_timeout_and_no_redirects() -> None:
    transport = Transport(response())

    make_client(transport).complete(MESSAGES, TOOLS)

    call = transport.calls[0]
    assert call["url"] == "http://secret-host/v1/chat/completions"
    assert call["timeout"] == 120
    assert call["allow_redirects"] is False
    assert call["json"] == {
        "model": "test-model",
        "messages": MESSAGES,
        "tools": TOOLS,
        "tool_choice": "auto",
        "temperature": 0.1,
        "max_tokens": 4096,
    }


def test_request_params_are_the_same_between_calls() -> None:
    transport = Transport(response(), response())
    client = make_client(transport)

    client.complete(MESSAGES, TOOLS)
    client.complete([*MESSAGES, {"role": "user", "content": "more"}], TOOLS)

    first, second = (dict(call["json"]) for call in transport.calls)
    del first["messages"], second["messages"]
    assert json.dumps(first) == json.dumps(second)


def test_request_params_can_be_switched_for_reasoning_models() -> None:
    transport = Transport(response())
    settings = HarnessSettings(
        request=RequestParams(
            temperature=None, limit_param="max_completion_tokens", reasoning_effort="low"
        )
    )

    make_client(transport, settings=settings).complete(MESSAGES, [])

    assert transport.calls[0]["json"] == {
        "model": "test-model",
        "messages": MESSAGES,
        "max_completion_tokens": 4096,
        "reasoning_effort": "low",
    }


def test_api_key_is_sent_as_bearer_token_even_with_netrc() -> None:
    transport = Transport(response())
    make_client(transport).complete(MESSAGES, [])
    request = requests.Request("POST", transport.calls[0]["url"]).prepare()

    transport.calls[0]["auth"](request)

    assert request.headers["Authorization"] == "Bearer sk-secret-key"


def test_api_key_is_not_in_repr_or_environment() -> None:
    transport = Transport(response())
    client = make_client(transport)
    client.complete(MESSAGES, [])

    assert "sk-secret" not in repr(client)
    assert "sk-secret" not in repr(transport.calls[0]["auth"])
    assert "sk-secret-key" not in os.environ.values()


@pytest.mark.parametrize(
    "failure",
    [
        response(429, {"error": {"message": "rate limit"}}),
        response(500, "oops"),
        response(503, "oops"),
        requests.ConnectionError("refused"),
        requests.Timeout("slow"),
        requests.exceptions.ChunkedEncodingError("cut"),
    ],
)
def test_transient_failure_is_retried(failure: requests.Response | Exception) -> None:
    transport = Transport(failure, response())
    clock = Clock()

    result = make_client(transport, clock).complete(MESSAGES, TOOLS)

    assert result.content == "done"
    assert clock.sleeps == [1.0]
    assert transport.calls[0]["json"] == transport.calls[1]["json"]


def test_retries_stop_after_max_attempts_with_exponential_backoff() -> None:
    transport = Transport(*[response(500, "oops") for _ in range(5)])
    clock = Clock()

    with pytest.raises(TransientLLMError, match="500"):
        make_client(transport, clock).complete(MESSAGES, [])

    assert len(transport.calls) == 5
    assert clock.sleeps == [1.0, 2.0, 4.0, 8.0]


@pytest.mark.parametrize(("jitter", "expected"), [(0.0, 0.5), (1.0, 1.0)])
def test_backoff_has_jitter(jitter: float, expected: float) -> None:
    clock = Clock()
    transport = Transport(response(500, ""), response())
    client = HttpLLMClient(
        LLM,
        HarnessSettings(),
        post=transport,
        sleep=clock.sleep,
        clock=clock,
        jitter=lambda: jitter,
    )

    client.complete(MESSAGES, [])

    assert clock.sleeps == [expected]


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"Retry-After": "7"}, 7.0),
        ({"retry-after-ms": "2500", "Retry-After": "7"}, 2.5),
        ({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}, 1.0),
        ({"Retry-After": "nan"}, 1.0),
        ({"Retry-After": "-3"}, 1.0),
    ],
)
def test_retry_after_header_sets_the_delay(headers: dict[str, str], expected: float) -> None:
    clock = Clock()

    make_client(Transport(response(429, "", headers), response()), clock).complete(MESSAGES, [])

    assert clock.sleeps == [expected]


def test_retry_after_longer_than_time_budget_stops_retries() -> None:
    clock = Clock()
    transport = Transport(response(429, "", {"Retry-After": "3600"}))

    with pytest.raises(TransientLLMError):
        make_client(transport, clock).complete(MESSAGES, [])

    assert clock.sleeps == []


def test_total_time_budget_limits_attempts_and_request_timeout() -> None:
    clock = Clock()
    transport = Transport(*[requests.Timeout("slow") for _ in range(5)], clock=clock)
    transport.seconds_per_call = 100.0
    settings = HarnessSettings(retry_max_total_s=250)

    with pytest.raises(TransientLLMError, match="Timeout"):
        make_client(transport, clock, settings).complete(MESSAGES, [])

    assert [call["timeout"] for call in transport.calls] == [120, 120, 47]


@pytest.mark.parametrize("status", [301, 400, 401, 403, 404, 422])
def test_other_statuses_are_fatal_and_not_retried(status: int) -> None:
    transport = Transport(response(status, {"error": {"message": "nope"}}))

    with pytest.raises(FatalLLMError, match=str(status)):
        make_client(transport).complete(MESSAGES, [])

    assert len(transport.calls) == 1


def test_exhausted_quota_is_not_retried() -> None:
    body = {"error": {"message": "quota", "code": "insufficient_quota"}}
    transport = Transport(response(429, body))

    with pytest.raises(FatalLLMError, match="quota"):
        make_client(transport).complete(MESSAGES, [])

    assert len(transport.calls) == 1


def test_bad_request_message_is_reported_to_the_caller() -> None:
    body = {"error": {"message": "Unsupported parameter: 'max_tokens'"}}

    with pytest.raises(FatalLLMError, match="Unsupported parameter: 'max_tokens'"):
        make_client(Transport(response(400, body))).complete(MESSAGES, [])


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (400, {"error": {"message": "too long", "code": "context_length_exceeded"}}),
        (400, {"error": {"message": "This model's maximum context length is 128000 tokens."}}),
        (400, "the request exceeds the context window of this model"),
        (413, {"error": {"message": "Context length exceeded"}}),
    ],
)
def test_context_overflow_is_recognised(status: int, body: object) -> None:
    transport = Transport(response(status, body))

    with pytest.raises(ContextOverflowError):
        make_client(transport).complete(MESSAGES, [])

    assert len(transport.calls) == 1


@pytest.mark.parametrize(
    "failure",
    [
        response(401, {"error": {"message": "Incorrect API key: sk-sec***key"}}),
        response(400, {"error": {"message": "bad sk-secret-key at http://secret-host/v1"}}),
        response(500, "sk-secret-key http://secret-host/v1"),
        requests.ConnectionError("cannot reach http://secret-host/v1"),
        requests.exceptions.InvalidURL("http://secret-host/v1"),
    ],
)
def test_errors_do_not_contain_secrets(failure: requests.Response | Exception) -> None:
    transport = Transport(*[failure] * 5)

    with pytest.raises((FatalLLMError, TransientLLMError)) as error:
        make_client(transport).complete(MESSAGES, [])

    assert "secret" not in str(error.value)
    assert "sk-sec" not in str(error.value)
    assert error.value.__cause__ is None
    assert error.value.__context__ is None or error.value.__suppress_context__


def test_server_error_message_is_capped() -> None:
    with pytest.raises(FatalLLMError) as error:
        make_client(Transport(response(400, "x" * 100_000))).complete(MESSAGES, [])

    assert len(str(error.value)) < 700


@pytest.mark.parametrize(
    "body",
    [
        "<html>proxy page</html>",
        {},
        {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]},
        completion({"role": "assistant", "content": 5}),
        completion({"role": "assistant", "tool_calls": [{"id": "a"}]}),
        completion(usage={"prompt_tokens": "10", "completion_tokens": 1}),
    ],
)
def test_malformed_response_is_fatal(body: object) -> None:
    with pytest.raises(FatalLLMError, match="response"):
        make_client(Transport(response(body=body))).complete(MESSAGES, [])
