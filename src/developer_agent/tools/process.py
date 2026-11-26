"""Run a child process with a timeout and bounded memory for its output."""

import os
import selectors
import signal
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from developer_agent.tools.output import HeadTail

# Time to collect output after the command itself has exited
DRAIN_S = 0.5
SECRET_PREFIXES = ("LLM_", "OPENAI_")


@dataclass(frozen=True)
class ProcessResult:
    exit_code: int | None
    """None means the command was killed by the timeout."""
    stdout: HeadTail
    stderr: HeadTail


def clean_environment() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.startswith(SECRET_PREFIXES)}


def run_process(
    argv: Sequence[str], *, cwd: Path, timeout: float, capture_limit: int
) -> ProcessResult:
    """Run `argv` in a new process group, which is killed before returning."""
    stdout, stderr = HeadTail(capture_limit), HeadTail(capture_limit)
    deadline = time.monotonic() + timeout
    with (
        subprocess.Popen(  # noqa: S603 - running model commands is the purpose of the agent
            argv,
            cwd=cwd,
            env=clean_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ) as process,
        selectors.DefaultSelector() as selector,
    ):
        try:
            for pipe, buffer in ((process.stdout, stdout), (process.stderr, stderr)):
                if pipe is not None:
                    selector.register(pipe, selectors.EVENT_READ, buffer)
            timed_out = _collect(process, selector, deadline)
        finally:
            _kill_group(process.pid)
        process.wait(timeout=5)
    return ProcessResult(None if timed_out else process.returncode, stdout, stderr)


def _collect(
    process: subprocess.Popen[bytes], selector: selectors.BaseSelector, deadline: float
) -> bool:
    """Read the pipes until the command ends. Return True if it hit the deadline."""
    drain_deadline: float | None = None
    while selector.get_map() or process.poll() is None:
        now = time.monotonic()
        if process.poll() is not None:
            # A background child may keep the pipes open forever
            drain_deadline = drain_deadline or now + DRAIN_S
            if now >= drain_deadline:
                return False
        elif now >= deadline:
            return True
        if not selector.get_map():
            time.sleep(0.01)
            continue
        for key, _ in selector.select(timeout=0.05):
            if data := os.read(key.fd, 65536):
                key.data.feed(data)
            else:
                selector.unregister(key.fileobj)
    return False


def _kill_group(group: int) -> None:
    try:
        os.killpg(group, signal.SIGKILL)
    except ProcessLookupError, PermissionError:
        # Nothing is left; macOS reports PermissionError for a group of zombies
        pass
