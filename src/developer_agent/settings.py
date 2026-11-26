"""Harness limits, request parameters and model prices.

The LLM URL, key and model name are not here: see `config.load_llm_settings`.
"""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

PositiveInt = Annotated[int, Field(gt=0)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Ratio = Annotated[float, Field(gt=0, le=1)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ModelPrice(_Frozen):
    """US dollars per 1M tokens."""

    input: PositiveFloat
    cached_input: PositiveFloat
    output: PositiveFloat


# OpenAI Standard tier, https://developers.openai.com/api/docs/pricing, 2026-11-26
PRICES = {
    "gpt-5-nano": ModelPrice(input=0.05, cached_input=0.005, output=0.40),
    "gpt-6-luna": ModelPrice(input=0.10, cached_input=0.01, output=0.50),
    "gpt-4o-mini": ModelPrice(input=0.15, cached_input=0.075, output=0.60),
    "gpt-5-mini": ModelPrice(input=0.25, cached_input=0.025, output=2.00),
}


class RequestParams(_Frozen):
    """Fixed for a whole run: changing them can invalidate the prompt cache.

    The defaults are what task.py sends.
    """

    temperature: Annotated[float, Field(ge=0, le=2)] | None = 0.1
    limit_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    reasoning_effort: str | None = None


class HarnessSettings(_Frozen):
    # Artificial context window, smaller than the real one to keep runs cheap
    context_window: PositiveInt = 24_000
    high_ratio: Ratio = 0.75
    low_ratio: Ratio = 0.40
    tail_tokens: PositiveInt = 4_000
    response_reserve_tokens: PositiveInt = 2_000
    max_response_tokens: PositiveInt = 4_096
    max_tool_output_bytes: PositiveInt = 8 * 1024
    max_skill_bytes: PositiveInt = 4 * 1024
    max_steps: PositiveInt = 40
    max_cost_usd: PositiveFloat = 0.50
    # Cut-off responses in a row after which the run stops
    max_length_retries: PositiveInt = 3
    # Identical failing calls in a row: warn the model, then stop the run
    repeat_warn_after: PositiveInt = 3
    repeat_stop_after: PositiveInt = 5
    llm_timeout_s: PositiveFloat = 120
    tool_timeout_s: PositiveFloat = 60
    retry_max_attempts: PositiveInt = 5
    retry_max_total_s: PositiveFloat = 300
    retry_base_delay_s: PositiveFloat = 1
    retry_max_delay_s: PositiveFloat = 30
    request: RequestParams = RequestParams()
    prices: dict[str, ModelPrice] = Field(default_factory=PRICES.copy)

    @property
    def high_tokens(self) -> int:
        """Compaction starts at this prompt size."""
        return int(self.context_window * self.high_ratio)

    @property
    def low_tokens(self) -> int:
        """Compaction aims at this prompt size."""
        return int(self.context_window * self.low_ratio)

    @model_validator(mode="after")
    def _check_thresholds(self) -> Self:
        if self.low_ratio >= self.high_ratio:
            raise ValueError("low_ratio must be smaller than high_ratio")
        if self.tail_tokens >= self.low_tokens:
            raise ValueError(f"tail_tokens must be smaller than the target of {self.low_tokens}")
        if self.repeat_warn_after >= self.repeat_stop_after:
            raise ValueError("repeat_warn_after must be smaller than repeat_stop_after")
        return self
