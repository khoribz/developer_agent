"""Size limit for tool output: keep the head and the tail."""

NOTICE = "\n[truncated {omitted} bytes; narrow the request: {hint}]\n"


class HeadTail:
    """Collects a byte stream, storing at most `limit` bytes from each end."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._head = bytearray()
        self._tail = bytearray()
        self.size = 0

    @property
    def stored(self) -> int:
        return len(self._head) + len(self._tail)

    def feed(self, data: bytes) -> None:
        self.size += len(data)
        free = self._limit - len(self._head)
        self._head += data[:free]
        self._tail += data[free:]
        del self._tail[: -self._limit]

    def render(self, limit: int, hint: str) -> str:
        """Text of at most `limit` bytes. `limit` must not exceed the one given at creation."""
        kept = bytes(self._head + self._tail)
        if self.size <= limit and self.size == len(kept):
            text = kept.decode(errors="replace")
            # A replacement character takes more bytes than the invalid byte it stands for
            if len(text.encode()) <= limit:
                return text
        # Reserve room for the widest possible notice
        room = max(limit - len(NOTICE.format(omitted=self.size, hint=hint).encode()), 0)
        room = min(room, len(kept))
        head_size = (room + 1) // 2
        # "ignore" drops a character cut in half, so the result never grows
        head = kept[:head_size].decode(errors="ignore")
        tail = kept[len(kept) - (room - head_size) :].decode(errors="ignore")
        omitted = self.size - len(head.encode()) - len(tail.encode())
        return head + NOTICE.format(omitted=omitted, hint=hint) + tail


def truncate(text: str, limit: int, hint: str) -> str:
    data = text.encode(errors="replace")
    if len(data) <= limit:
        return text
    buffer = HeadTail(limit)
    buffer.feed(data)
    return buffer.render(limit, hint)
