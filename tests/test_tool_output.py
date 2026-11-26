import pytest

from developer_agent.tools.output import HeadTail, truncate


def test_short_text_is_unchanged() -> None:
    assert truncate("hello", 100, "hint") == "hello"


def test_long_text_keeps_head_and_tail_within_limit() -> None:
    text = "HEAD" + "x" * 10_000 + "TAIL"

    result = truncate(text, 500, "use a range")

    assert result.startswith("HEAD")
    assert result.endswith("TAIL")
    assert "use a range" in result
    assert len(result.encode()) <= 500


def test_notice_counts_omitted_bytes() -> None:
    result = truncate("z" * 1000, 400, "hint")

    kept = result.count("z")
    assert f"truncated {1000 - kept} bytes" in result


@pytest.mark.parametrize("limit", [200, 201, 202, 203])
def test_multibyte_text_is_not_broken(limit: int) -> None:
    result = truncate("я€" * 1000, limit, "hint")

    assert len(result.encode()) <= limit
    assert "\ufffd" not in result


def test_head_tail_has_bounded_memory() -> None:
    buffer = HeadTail(limit=100)
    buffer.feed(b"start")
    for _ in range(1000):
        buffer.feed(b"x" * 1000)
    buffer.feed(b"end")

    assert buffer.size == 1_000_008
    assert buffer.stored <= 200
    result = buffer.render(100, "hint")
    assert result.startswith("start")
    assert result.endswith("end")
    assert len(result.encode()) <= 100
