"""Export Claude Code session logs of this project to sanitized Markdown.

Only user messages, assistant replies, tool calls and tool results are exported.
Service records (system context, attachments, thinking) are dropped.
Redaction is pattern-based and can miss things: review the output before commit.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

SERVICE_TAGS = re.compile(r"<(system-reminder|ide_selection|ide_opened_file)>.*?</\1>", re.DOTALL)

SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
        "<PRIVATE_KEY>",
    ),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*[A-Za-z]"), "<EMAIL>"),
    (
        re.compile(r"\b(?:sk-|ghp_|gho_|github_pat_|hf_|xox[abp]-|AKIA)[\w-]{10,}"),
        "<SECRET>",
    ),
    (re.compile(r"\beyJ[\w-]+\.[\w-]+\.[\w-]+"), "<SECRET>"),
    (re.compile(r"(?i)\b(bearer\s+)[\w.~+/=-]{8,}"), r"\1<SECRET>"),
    (
        re.compile(
            r"""(?i)((?:api[_-]?key|token|secret|password)\w*["']?\s*[:=]\s*["'])"""
            r"""[^"'\s{}<>]{8,}"""
        ),
        r"\1<SECRET>",
    ),
    (
        re.compile(
            r"\b(\w*(?:API_KEY|TOKEN|SECRET|PASSWORD)\s*=\s*)"
            r"""[^\s"'<>]{8,}"""
        ),
        r"\1<SECRET>",
    ),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "<IP>"),
]


def default_log_dir() -> Path:
    slug = re.sub(r"[^A-Za-z0-9]", "-", str(ROOT))
    return Path.home() / ".claude" / "projects" / slug


def personal_replacements() -> list[tuple[str, str]]:
    """Strings that identify the current user; longer paths come first."""
    replacements = [(str(ROOT), "<PROJECT>")]
    slug_home = re.sub(r"[^A-Za-z0-9]", "-", str(Path.home()))
    replacements += [(str(Path.home()), "~"), (slug_home, "-HOME")]
    replacements.append((Path.home().name, "<USER>"))
    git = subprocess.run(
        ["git", "config", "user.name"],  # noqa: S607 - git is resolved from PATH
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if name := git.stdout.strip():
        replacements.append((name, "<NAME>"))
        replacements += [(part, "<NAME>") for part in name.split() if len(part) > 2]
    return replacements


def redact(text: str, replacements: list[tuple[str, str]]) -> str:
    for pattern, placeholder in SECRET_PATTERNS:
        text = pattern.sub(placeholder, text)
    for value, placeholder in replacements:
        # Word boundaries keep a short name from corrupting unrelated words.
        word = rf"(?<![^\W_]){re.escape(value)}(?![^\W_])"
        # Placeholders contain no backslashes, so they are safe replacement strings.
        text = re.sub(word, placeholder, text, flags=re.IGNORECASE)
    return text


def fenced(text: str) -> str:
    longest = max((len(run) for run in re.findall(r"`{3,}", text)), default=2)
    fence = "`" * (longest + 1)
    return f"{fence}\n{text}\n{fence}"


def block_text(content: object) -> str:
    """Text of a message or tool result; non-text blocks are omitted."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(b.get("text", "") for b in content if b.get("type") == "text")


def render_record(
    record: dict[str, Any], replacements: list[tuple[str, str]], max_chars: int
) -> list[str]:
    def clean(text: str) -> str:
        # Redact before truncating so that a cut secret cannot slip through.
        return redact(text, replacements)

    def clip(text: str) -> str:
        text = clean(text)
        if len(text) <= max_chars:
            return text
        return f"{text[:max_chars]}\n... [truncated {len(text) - max_chars} chars]"

    attachment = record.get("attachment") or {}
    if attachment.get("type") == "queued_command":
        # A message the user typed while the agent was still working.
        record = {"type": "user", "message": {"content": attachment.get("prompt")}}

    role = record.get("type")
    if role not in ("user", "assistant") or record.get("isMeta"):
        return []
    if record.get("isCompactSummary"):
        return ["## Context compaction\n\n_Summary omitted._"]

    content = (record.get("message") or {}).get("content")
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]

    parts: list[str] = []
    for block in content or []:
        match block.get("type"):
            case "text":
                text = SERVICE_TAGS.sub("", block.get("text", "")).strip()
                if text:
                    title = "User" if role == "user" else "Agent"
                    parts.append(f"## {title}\n\n{clean(text)}")
            case "tool_use":
                args = json.dumps(block.get("input"), ensure_ascii=False, indent=2)
                parts.append(f"### Tool call: {block.get('name')}\n\n{fenced(clip(args))}")
            case "tool_result":
                text = SERVICE_TAGS.sub("", block_text(block.get("content"))).strip()
                status = "error" if block.get("is_error") else "result"
                parts.append(f"### Tool {status}\n\n{fenced(clip(text))}")
    return parts


def export(source: Path, replacements: list[tuple[str, str]], max_chars: int) -> str:
    parts = [f"# Session log: {source.stem}"]
    with source.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # The last line of a live session may be half-written.
                print(f"warning: {source.name}:{number} is not valid JSON, skipped")
                continue
            parts += render_record(record, replacements, max_chars)
    return "\n\n".join(parts) + "\n"


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log-dir", type=Path, default=default_log_dir())
    parser.add_argument("--out", type=Path, default=ROOT / "agent_logs")
    parser.add_argument(
        "--max-chars",
        type=positive_int,
        default=2000,
        help="limit for each tool call and tool result",
    )
    args = parser.parse_args()

    sources = sorted(args.log_dir.rglob("*.jsonl"))
    if not sources:
        raise SystemExit(f"No *.jsonl logs found in {args.log_dir}")

    replacements = personal_replacements()
    args.out.mkdir(parents=True, exist_ok=True)
    for source in sources:
        name = "__".join(source.relative_to(args.log_dir).with_suffix("").parts)
        target = args.out / f"{name}.md"
        target.write_text(export(source, replacements, args.max_chars), encoding="utf-8")
        print(f"{target} ({target.stat().st_size} bytes)")
    print("Review the files by hand before committing: redaction is not exhaustive.")


if __name__ == "__main__":
    main()
