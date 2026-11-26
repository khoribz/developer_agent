import argparse
import json
from pathlib import Path

import pytest

import export_session_log as export_log


@pytest.mark.parametrize(
    "secret",
    [
        "someone@example.com",
        "sk-" + "a1" * 12,
        "Bearer " + "abc123" * 3,
        'api_key = "' + "q9" * 8 + '"',
        "MY_TOKEN=" + "z7" * 8,
        "10.1.2.3",
    ],
)
def test_redact_removes_secret(secret: str) -> None:
    assert secret not in export_log.redact(f"before {secret} after", [])


def test_redact_keeps_words_that_contain_the_name() -> None:
    assert export_log.redact("Ann and Annotated", [("Ann", "<NAME>")]) == "<NAME> and Annotated"


def test_export_keeps_dialogue_and_drops_service_records(tmp_path: Path) -> None:
    records = [
        {"type": "attachment", "attachment": {"type": "context", "text": "hidden-context"}},
        {"type": "user", "isMeta": True, "message": {"content": "hidden-meta"}},
        {"type": "user", "message": {"content": "<system-reminder>hidden</system-reminder>hello"}},
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "thinking", "thinking": "hidden-thought"},
                    {"type": "text", "text": "answer"},
                ]
            },
        },
    ]
    source = tmp_path / "session.jsonl"
    source.write_text("\n".join(map(json.dumps, records)) + '\n{"half', encoding="utf-8")

    result = export_log.export(source, [], max_chars=100)

    assert "hello" in result
    assert "answer" in result
    assert "hidden" not in result


def test_export_redacts_before_truncating(tmp_path: Path) -> None:
    block = {"type": "tool_result", "content": "x" * 15 + " someone@example.com"}
    source = tmp_path / "session.jsonl"
    source.write_text(json.dumps({"type": "user", "message": {"content": [block]}}))

    result = export_log.export(source, [], max_chars=22)

    assert "someone" not in result
    assert "truncated" in result


@pytest.mark.parametrize("value", ["0", "-1"])
def test_positive_int_rejects_non_positive(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        export_log.positive_int(value)
