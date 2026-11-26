"""LLM client: a small interface and its Chat Completions implementation."""

import json
import math
import random
import re
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from developer_agent.config import LLMSettings
from developer_agent.settings import HarnessSettings
from developer_agent.types import LLMResponse, Message, ToolCall, ToolSpec, Usage

MAX_ERROR_CHARS = 500
OVERFLOW_PATTERN = re.compile(
    r"context_length_exceeded|maximum context length|context length exceeded"
    r"|exceeds the context window",
    re.IGNORECASE,
)


class LLMError(Exception):
    """A failed LLM call. Messages never contain the API key or the server URL."""


class ContextOverflowError(LLMError):
    """The request does not fit into the model's context window."""


class FatalLLMError(LLMError):
    """Sending the same request again cannot help."""


class TransientLLMError(LLMError):
    """A temporary failure that outlasted the retries."""


class LLMClient(Protocol):
    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMResponse: ...


class _Wire(BaseModel):
    """The part of the response the harness reads. Extra fields are ignored."""

    model_config = ConfigDict(strict=True)


class _Function(_Wire):
    name: str
    arguments: str


class _ToolCall(_Wire):
    id: str
    function: _Function


class _Message(_Wire):
    content: str | None = None
    tool_calls: list[_ToolCall] | None = None


class _Choice(_Wire):
    message: _Message
    finish_reason: str


class _PromptDetails(_Wire):
    cached_tokens: int | None = None


class _CompletionDetails(_Wire):
    reasoning_tokens: int | None = None


class _Usage(_Wire):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    prompt_tokens_details: _PromptDetails | None = None
    completion_tokens_details: _CompletionDetails | None = None


class _Response(_Wire):
    choices: list[_Choice] = Field(min_length=1)
    usage: _Usage


class _BearerAuth(requests.auth.AuthBase):
    """Passed as `auth`, so that requests does not replace the key with one from ~/.netrc."""

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    def __call__(self, request: requests.PreparedRequest) -> requests.PreparedRequest:
        request.headers["Authorization"] = f"Bearer {self._api_key}"
        return request


class _Retryable(Exception):
    def __init__(self, reason: str, retry_after: float | None = None) -> None:
        super().__init__(reason)
        self.retry_after = retry_after


class HttpLLMClient:
    """Chat Completions over HTTP with bounded retries."""

    def __init__(
        self,
        llm: LLMSettings,
        settings: HarnessSettings,
        *,
        post: Callable[..., requests.Response] = requests.post,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self._llm = llm
        self._settings = settings
        self._auth = _BearerAuth(llm.api_key)
        self._post = post
        self._sleep = sleep
        self._clock = clock
        self._jitter = jitter

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMResponse:
        payload = self._payload(messages, tools)
        settings = self._settings
        deadline = self._clock() + settings.retry_max_total_s
        attempt = 1
        while True:
            timeout = min(settings.llm_timeout_s, deadline - self._clock())
            try:
                return self._send(payload, timeout)
            except _Retryable as failure:
                delay = self._delay(attempt, failure.retry_after)
                out_of_time = self._clock() + delay >= deadline
                if attempt >= settings.retry_max_attempts or out_of_time:
                    raise TransientLLMError(
                        f"LLM call failed after {attempt} attempt(s): {failure}"
                    ) from None
                self._sleep(delay)
                attempt += 1

    def _payload(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> dict[str, Any]:
        request = self._settings.request
        payload: dict[str, Any] = {"model": self._llm.model, "messages": list(messages)}
        if tools:
            payload |= {"tools": list(tools), "tool_choice": "auto"}
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        payload[request.limit_param] = self._settings.max_response_tokens
        if request.reasoning_effort is not None:
            payload["reasoning_effort"] = request.reasoning_effort
        return payload

    def _send(self, payload: dict[str, Any], timeout: float) -> LLMResponse:
        # `from None` everywhere: requests exceptions contain the server URL
        try:
            response = self._post(
                f"{self._llm.base_url}/chat/completions",
                json=payload,
                auth=self._auth,
                timeout=timeout,
                allow_redirects=False,
            )
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ) as error:
            raise _Retryable(type(error).__name__) from None
        except requests.RequestException as error:
            raise FatalLLMError(f"LLM request failed: {type(error).__name__}") from None
        if response.status_code != 200:
            self._raise_for_status(response)
        return _parse(response.text)

    def _raise_for_status(self, response: requests.Response) -> None:
        status = response.status_code
        code, message = _error_details(response.text)
        # The server may echo the key or the URL back
        for secret in (self._llm.api_key, self._llm.base_url):
            message = message.replace(secret, "***")
        description = f"HTTP {status}: {message[:MAX_ERROR_CHARS]}"
        if status in (401, 403):
            # Such messages can quote a partly masked key
            raise FatalLLMError(f"HTTP {status}: check LLM_API_KEY and its permissions")
        if status in (400, 413) and OVERFLOW_PATTERN.search(f"{code} {message}"):
            raise ContextOverflowError(description)
        # 429 also reports an exhausted quota, which waiting does not fix
        if (status == 429 and code != "insufficient_quota") or status >= 500:
            raise _Retryable(description, _retry_after(response))
        raise FatalLLMError(description)

    def _delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return retry_after
        settings = self._settings
        backoff = min(
            settings.retry_max_delay_s, settings.retry_base_delay_s * 2.0 ** (attempt - 1)
        )
        return backoff * (0.5 + self._jitter() / 2)


def _error_details(text: str) -> tuple[str, str]:
    """Error code and message of an OpenAI-style error body, or the body itself."""
    try:
        error = json.loads(text)["error"]
        return str(error.get("code") or ""), str(error["message"])
    except ValueError, KeyError, TypeError, AttributeError:
        return "", text


def _retry_after(response: requests.Response) -> float | None:
    """Delay requested by the server. The HTTP-date form is ignored."""
    for header, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        try:
            seconds = float(response.headers.get(header, "")) * scale
        except ValueError:
            continue
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    return None


def _parse(text: str) -> LLMResponse:
    try:
        body = json.loads(text)
        parsed = _Response.model_validate(body)
    except ValidationError as error:
        fields = ", ".join(".".join(map(str, item["loc"])) for item in error.errors())
        raise FatalLLMError(f"Unexpected LLM response, bad fields: {fields}") from None
    except ValueError:
        raise FatalLLMError("Unexpected LLM response: not JSON") from None
    choice, usage = parsed.choices[0], parsed.usage
    prompt_details, completion_details = (
        usage.prompt_tokens_details,
        usage.completion_tokens_details,
    )
    return LLMResponse(
        content=choice.message.content,
        tool_calls=tuple(
            ToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments)
            for call in choice.message.tool_calls or []
        ),
        finish_reason=choice.finish_reason,
        usage=Usage(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cached_tokens=prompt_details.cached_tokens if prompt_details else None,
            reasoning_tokens=completion_details.reasoning_tokens if completion_details else None,
        ),
        message=body["choices"][0]["message"],
    )
