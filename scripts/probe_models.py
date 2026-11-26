"""Check which candidate models accept the request of task.py and call a tool.

Calls the real LLM and costs a fraction of a cent:
    uv run python scripts/probe_models.py [MODEL ...]
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from developer_agent.budget import estimate_cost
from developer_agent.config import ConfigError, load_llm_settings
from developer_agent.llm import HttpLLMClient, LLMClient, LLMError
from developer_agent.settings import PRICES, HarnessSettings, RequestParams

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
ORIGINAL = RequestParams()
CHANGED = RequestParams(temperature=None, limit_param="max_completion_tokens")
MESSAGES = [{"role": "user", "content": "List the files in the current directory."}]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }
]

type ClientFactory = Callable[[str, RequestParams], LLMClient]


@dataclass(frozen=True)
class ProbeResult:
    model: str
    accepted: RequestParams | None
    called_tool: bool = False
    cost_usd: float | None = None
    errors: tuple[str, ...] = ()


def probe(model: str, make_client: ClientFactory) -> ProbeResult:
    """Send the request of task.py; if it is rejected, change the two disputed parameters."""
    errors: list[str] = []
    for request in (ORIGINAL, CHANGED):
        try:
            response = make_client(model, request).complete(MESSAGES, TOOLS)
        except LLMError as error:
            errors.append(str(error))
            continue
        price = PRICES.get(model)
        return ProbeResult(
            model,
            request,
            called_tool=any(call.name == "bash" for call in response.tool_calls),
            cost_usd=estimate_cost(response.usage, price) if price else None,
            errors=tuple(errors),
        )
    return ProbeResult(model, None, errors=tuple(errors))


def format_result(result: ProbeResult) -> str:
    if result.accepted is None:
        lines = [f"{result.model}: rejected"]
    else:
        params = "as task.py sends it" if result.accepted == ORIGINAL else "with changed params"
        tool = "called the tool" if result.called_tool else "did NOT call the tool"
        cost = "cost unknown" if result.cost_usd is None else f"${result.cost_usd:.6f}"
        lines = [f"{result.model}: accepted {params}, {tool}, {cost}"]
    return "\n".join(lines + [f"    error: {error}" for error in result.errors])


def main(models: list[str]) -> int:
    try:
        llm = load_llm_settings(ENV_FILE)
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 2

    def make_client(model: str, request: RequestParams) -> LLMClient:
        settings = HarnessSettings(request=request, retry_max_attempts=2, retry_max_total_s=60)
        return HttpLLMClient(replace(llm, model=model), settings)

    for model in models or list(PRICES):
        print(format_result(probe(model, make_client)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
