"""Command line entry point: `uv run developer-agent "<task>"`.

Exit codes: 0 the agent finished, 1 the run failed, 2 configuration error.
"Finished" does not mean that the task is solved: that needs an independent check.
"""

import argparse
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from developer_agent.config import ConfigError, LLMSettings, load_llm_settings
from developer_agent.console import describe
from developer_agent.events import Event
from developer_agent.llm import HttpLLMClient, LLMClient
from developer_agent.loop import AgentLoop
from developer_agent.metrics import MetricsLog
from developer_agent.settings import HarnessSettings
from developer_agent.toolset import build_toolset

# The repository of the harness, not the working directory: a .env found there could
# come from an untrusted project and send the API key to another server
REPO = Path(__file__).resolve().parents[2]
EXIT_OK, EXIT_FAILED, EXIT_CONFIG = 0, 1, 2

type ClientFactory = Callable[[LLMSettings, HarnessSettings], LLMClient]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="developer-agent",
        description="Run the coding agent on a task. Its commands are not sandboxed.",
    )
    parser.add_argument("task", help="what the agent should do")
    parser.add_argument("--workspace", type=Path, default=Path(), help="directory to work in")
    parser.add_argument(
        "--mode",
        choices=("full", "eager"),
        default="full",
        help="load skills and tools on demand, or send all of them up front",
    )
    parser.add_argument(
        "--no-compaction",
        action="store_true",
        help="stop at the context window instead of compacting the history",
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--context-window", type=int, help="in tokens")
    parser.add_argument("--max-cost-usd", type=float)
    parser.add_argument("--log", type=Path, help="JSONL file for metrics (default: in runs/)")
    parser.add_argument("--env-file", type=Path, default=REPO / ".env")
    return parser


def main(argv: list[str] | None = None, *, client_factory: ClientFactory = HttpLLMClient) -> int:
    args = _parser().parse_args(argv)
    overrides = {
        name: value
        for name in ("max_steps", "context_window", "max_cost_usd")
        if (value := getattr(args, name)) is not None
    }
    try:
        settings = HarnessSettings.model_validate(overrides)
    except ValidationError as error:
        for item in error.errors():
            field = ".".join(map(str, item["loc"])) or "settings"
            print(f"{field}: {item['msg']}", file=sys.stderr)
        return EXIT_CONFIG
    if not args.workspace.is_dir():
        print(f"The workspace is not a directory: {args.workspace}", file=sys.stderr)
        return EXIT_CONFIG
    try:
        llm = load_llm_settings(args.env_file)
    except ConfigError as error:
        print(error, file=sys.stderr)
        return EXIT_CONFIG
    price = settings.prices.get(llm.model)
    if price is None:
        # Without a price the cost limit cannot work
        print("No price for the model in LLM_MODEL: add it to settings.PRICES", file=sys.stderr)
        return EXIT_CONFIG

    toolset = build_toolset(args.workspace.resolve(), settings, args.mode)
    log_path = args.log or REPO / "runs" / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{args.mode}.jsonl"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = log_path.open("w", encoding="utf-8")
    except OSError as error:
        print(f"Cannot write the log: {error}", file=sys.stderr)
        return EXIT_CONFIG

    compaction = not args.no_compaction
    with stream:
        metrics = MetricsLog(stream)
        metrics.run_start(args.mode, compaction, args.task, settings)
        metrics.first_request(toolset.system_prompt, toolset.registry.specs())

        def on_event(event: Event) -> None:
            metrics.on_event(event)
            print(describe(event), flush=True)

        loader = toolset.loader
        loop = AgentLoop(
            client_factory(llm, settings),
            toolset.registry,
            settings,
            price,
            on_event=on_event,
            compaction=compaction,
            on_rewrite=loader.sync if loader else lambda messages: None,
        )
        result = loop.run(toolset.system_prompt, args.task)
    print(f"metrics: {log_path}")
    return EXIT_OK if result.status == "completed" else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
