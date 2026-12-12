"""Frame CLI JSON objects independently of pipe read boundaries."""

import json
from collections.abc import Iterator
from io import StringIO
from typing import Any

from ..._errors import CLIJSONDecodeError


class JsonStream:
    """Parse streamed JSON objects while skipping plain CLI diagnostic lines."""

    def __init__(self, max_bytes: int = 50 * 1024 * 1024) -> None:
        self._max_bytes = max_bytes
        self._parts = StringIO()
        self._size = 0
        self._depth = 0
        self._quoted = False
        self._escaped = False
        self._skipping = False

    def _append(self, text: str) -> None:
        self._size += len(text.encode("utf-8"))
        if self._size > self._max_bytes:
            raise CLIJSONDecodeError(
                f"JSON object exceeds {self._max_bytes} bytes",
                ValueError("JSON buffer overflow"),
            )
        self._parts.write(text)

    def feed(self, chunk: str) -> Iterator[dict[str, Any]]:
        # TextReceiveStream delivers arbitrary chunks, including inside a string
        # or escape sequence. Only append original slices, never add newlines.
        start = 0
        for index, char in enumerate(chunk):
            if self._skipping:
                self._skipping = char != "\n"
                continue
            if self._depth == 0:
                if char.isspace():
                    continue
                if char != "{":
                    self._skipping = True
                    continue
                start = index
            if self._quoted:
                if self._escaped:
                    self._escaped = False
                elif char == "\\":
                    self._escaped = True
                elif char == '"':
                    self._quoted = False
                continue
            if char == '"':
                self._quoted = True
            elif char in "{[":
                self._depth += 1
            elif char in "}]":
                self._depth -= 1
                if self._depth == 0:
                    self._append(chunk[start : index + 1])
                    message = self._parts.getvalue()
                    self._parts = StringIO()
                    self._size = 0
                    try:
                        data = json.loads(message)
                    except (ValueError, RecursionError) as exc:
                        raise CLIJSONDecodeError(message[:1000], exc) from exc
                    yield data
        if self._depth:
            self._append(chunk[start:])

    def finish(self) -> None:
        if self._depth:
            raise CLIJSONDecodeError(
                self._parts.getvalue()[:1000],
                ValueError("Unexpected end of CLI output"),
            )
