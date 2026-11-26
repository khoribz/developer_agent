"""Smoke runs with the real model in a temporary directory.

By default the agent fixes one small bug, with a cost limit of 0.05 dollars:
    uv run python scripts/smoke.py
With --compaction it collects numbers from several files in a small context window,
so the history has to be compacted; the cost limit is 0.10 dollars:
    uv run python scripts/smoke.py --compaction

The agent's bash tool is not sandboxed.
"""

import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from developer_agent.config import ConfigError, load_llm_settings
from developer_agent.console import describe
from developer_agent.events import CompactionEvent, Event
from developer_agent.llm import HttpLLMClient, LLMClient
from developer_agent.loop import AgentLoop
from developer_agent.settings import HarnessSettings, ModelPrice
from developer_agent.tools.tests import run_tests_tool
from developer_agent.toolset import Toolset, build_toolset
from developer_agent.types import RunResult

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
MAX_COST_USD = 0.05
MAX_STEPS = 15
TASK = "The tests in this directory fail. Fix the code, not the tests, and run the tests."
# The bug: the first price is skipped
SOURCE = """def total(prices):
    result = 0
    for price in prices[1:]:
        result += price
    return result
"""
TESTS = "from cart import total\n\n\ndef test_total():\n    assert total([1, 2, 3]) == 6\n"


# The codes are different, so a lost or invented one is noticed
CODES = (4821, 1937, 7254, 3608, 9142, 2765, 6389, 5013)
# Whole files are required: reading only the first line would not fill the window.
# The check does not need arithmetic, which would test the model and not the harness.
COMPACTION_TASK = (
    "The files part1.txt to part8.txt each start with a line 'code: <number>'. "
    "Read them one at a time, in order, with the read_file tool: exactly one file per "
    "response, without start_line or end_line, so that you get the whole file. "
    "Do not read them with bash or grep. Then write the eight numbers, one per line, "
    "in file order, to codes.txt."
)
COMPACTION_SETTINGS = HarnessSettings(
    context_window=8000,
    # Low enough that trimming old outputs alone is not enough: the summary runs too
    low_ratio=0.3,
    tail_tokens=1200,
    response_reserve_tokens=500,
    max_cost_usd=0.10,
    max_steps=25,
)


def run_smoke(
    client: LLMClient,
    settings: HarnessSettings,
    price: ModelPrice,
    report: Callable[[str], None],
) -> bool:
    """True if the agent finished and the original tests pass afterwards."""
    with tempfile.TemporaryDirectory(prefix="agent-smoke-") as directory:
        workspace = Path(directory)
        (workspace / "cart.py").write_text(SOURCE, encoding="utf-8")
        (workspace / "test_cart.py").write_text(TESTS, encoding="utf-8")
        check = run_tests_tool(workspace, settings)
        toolset = build_toolset(workspace, settings, "full")
        result = _run_agent(client, toolset, settings, price, TASK, report)
        # Do not trust the final answer: run an untouched copy of the tests
        (workspace / "test_cart.py").write_text(TESTS, encoding="utf-8")
        verdict = check.run({"path": "test_cart.py"}, settings.max_tool_output_bytes)
    report(f"independent test run: {'passed' if verdict.ok else 'FAILED'}")
    return result.status == "completed" and verdict.ok


def run_compaction_smoke(
    client: LLMClient,
    settings: HarnessSettings,
    price: ModelPrice,
    report: Callable[[str], None],
) -> bool:
    """True if the history was compacted and the agent still has every code."""
    compactions: list[CompactionEvent] = []

    with tempfile.TemporaryDirectory(prefix="agent-smoke-") as directory:
        workspace = Path(directory)
        for number, code in enumerate(CODES, start=1):
            filler = "".join(f"record {number}-{row}: nothing to add here\n" for row in range(60))
            (workspace / f"part{number}.txt").write_text(f"code: {code}\n{filler}")
        toolset = build_toolset(workspace, settings, "full")
        result = _run_agent(
            client, toolset, settings, price, COMPACTION_TASK, report, compactions.append
        )
        output = workspace / "codes.txt"
        answer = output.read_text(errors="replace").split() if output.is_file() else []
    correct = answer == [str(code) for code in CODES]
    report(f"codes.txt: {'correct' if correct else 'WRONG or missing'}: {answer[:8]}")
    report(f"compactions: {[event.stage for event in compactions]}")
    return result.status == "completed" and correct and bool(compactions)


def _run_agent(
    client: LLMClient,
    toolset: Toolset,
    settings: HarnessSettings,
    price: ModelPrice,
    task: str,
    report: Callable[[str], None],
    on_compaction: Callable[[CompactionEvent], None] = lambda event: None,
) -> RunResult:
    def on_event(event: Event) -> None:
        if isinstance(event, CompactionEvent):
            on_compaction(event)
        report(describe(event))

    loader = toolset.loader
    loop = AgentLoop(
        client,
        toolset.registry,
        settings,
        price,
        on_event=on_event,
        on_rewrite=loader.sync if loader else lambda messages: None,
    )
    return loop.run(toolset.system_prompt, task)


def main(argv: list[str]) -> int:
    if argv not in ([], ["--compaction"]):
        print("usage: smoke.py [--compaction]", file=sys.stderr)
        return 2
    try:
        llm = load_llm_settings(ENV_FILE)
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 2
    if argv:
        scenario, settings = run_compaction_smoke, COMPACTION_SETTINGS
    else:
        scenario = run_smoke
        settings = HarnessSettings(max_cost_usd=MAX_COST_USD, max_steps=MAX_STEPS)
    price = settings.prices.get(llm.model)
    if price is None:
        # Without a price the cost limit cannot work
        print("LLM_MODEL is not in the price table of settings.py", file=sys.stderr)
        return 2
    passed = scenario(
        HttpLLMClient(llm, settings), settings, price, lambda line: print(line, flush=True)
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
