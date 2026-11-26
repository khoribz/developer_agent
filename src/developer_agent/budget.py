"""Money spent on LLM calls and the size of the next prompt."""

import json
from collections.abc import Sequence
from dataclasses import dataclass

from developer_agent.settings import HarnessSettings, ModelPrice
from developer_agent.types import Message, ToolSpec, Usage

# About 4 bytes make a token in English text and code; 3 leaves a margin.
# Bytes, not characters, so that non-Latin text is not underestimated.
BYTES_PER_TOKEN = 3


@dataclass(frozen=True)
class Baseline:
    """What the server reported for the last call."""

    tokens: int
    """prompt_tokens + completion_tokens."""
    messages: int
    """How many messages of the history these tokens cover."""


def estimate_cost(usage: Usage, price: ModelPrice) -> float:
    """Cost of one call in US dollars. Unknown cached tokens are charged in full."""
    cached = usage.cached_tokens or 0
    total = (
        (usage.prompt_tokens - cached) * price.input
        + cached * price.cached_input
        + usage.completion_tokens * price.output
    )
    return total / 1_000_000


def estimate_tokens(value: object) -> int:
    """Rough size of a message or of the `tools` array, without calling the API."""
    return (
        len(json.dumps(value, ensure_ascii=False).encode(errors="replace")) // BYTES_PER_TOKEN + 1
    )


def estimate_prompt_tokens(
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
    settings: HarnessSettings,
    baseline: Baseline | None,
) -> int:
    """Size of the next request plus the reserve for its response."""
    if baseline is None:
        used = estimate_tokens(list(tools)) + sum(map(estimate_tokens, messages))
    else:
        used = baseline.tokens + sum(map(estimate_tokens, messages[baseline.messages :]))
    return used + settings.response_reserve_tokens
