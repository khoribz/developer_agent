from typing import Any

import pytest
from pydantic import ValidationError

from developer_agent.settings import HarnessSettings, ModelPrice, RequestParams


def test_defaults_match_plan() -> None:
    settings = HarnessSettings()

    assert settings.context_window == 24_000
    assert settings.high_tokens == 18_000
    assert settings.low_tokens == 9_600
    assert settings.tail_tokens == 4_000
    assert settings.max_response_tokens == 4_096
    assert settings.max_steps == 40
    assert settings.max_cost_usd == 0.50


def test_default_request_params_match_original_agent() -> None:
    request = HarnessSettings().request

    assert request.temperature == 0.1
    assert request.limit_param == "max_tokens"
    assert request.reasoning_effort is None


def test_price_table_has_default_model() -> None:
    assert HarnessSettings().prices["gpt-4o-mini"] == ModelPrice(
        input=0.15, cached_input=0.075, output=0.60
    )


@pytest.mark.parametrize(
    "field",
    [
        "context_window",
        "high_ratio",
        "low_ratio",
        "tail_tokens",
        "response_reserve_tokens",
        "max_response_tokens",
        "max_tool_output_bytes",
        "max_skill_bytes",
        "max_steps",
        "max_cost_usd",
        "max_length_retries",
        "repeat_warn_after",
        "repeat_stop_after",
        "llm_timeout_s",
        "tool_timeout_s",
        "retry_max_attempts",
        "retry_max_total_s",
        "retry_base_delay_s",
        "retry_max_delay_s",
    ],
)
@pytest.mark.parametrize("value", [0, -1])
def test_rejects_non_positive_values(field: str, value: int) -> None:
    with pytest.raises(ValidationError, match=field):
        HarnessSettings.model_validate({field: value})


@pytest.mark.parametrize(
    "values",
    [
        {"low_ratio": 0.75, "high_ratio": 0.75},
        {"low_ratio": 0.8, "high_ratio": 0.75},
        {"high_ratio": 1.5},
        {"tail_tokens": 9_600},
        {"context_window": 8_000},  # low becomes 3200, smaller than the tail
        {"max_cost_usd": float("inf")},
        {"llm_timeout_s": float("nan")},
        {"unknown_field": 1},
        {"repeat_warn_after": 5, "repeat_stop_after": 5},
    ],
)
def test_rejects_inconsistent_values(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        HarnessSettings.model_validate(values)


def test_rejects_unknown_limit_param() -> None:
    with pytest.raises(ValidationError):
        RequestParams.model_validate({"limit_param": "max_length"})


def test_settings_are_frozen() -> None:
    with pytest.raises(ValidationError):
        HarnessSettings().max_steps = 1
