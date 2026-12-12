"""Transport regression tests with synthetic pipe chunks."""

import json
from unittest.mock import AsyncMock, MagicMock

import anyio
import pytest

from claude_code_sdk._errors import CLIJSONDecodeError, ProcessError
from claude_code_sdk._internal.transport._json_stream import JsonStream
from claude_code_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
from claude_code_sdk.types import ClaudeCodeOptions


def test_every_split_preserves_escaped_strings_and_object_boundaries():
    messages = [
        {"text": '  quotes " and \\ and ] } [ { and café  ', "data": [{"n": 2}]},
        {"type": "result"},
    ]
    text = "status: waiting\n" + "\n".join(
        json.dumps(obj, ensure_ascii=False, indent=2) for obj in messages
    )
    for split in range(len(text) + 1):
        parser = JsonStream()
        assert [*parser.feed(text[:split]), *parser.feed(text[split:])] == messages
        parser.finish()


def test_size_limit_counts_utf8_bytes_per_message():
    parser = JsonStream(max_bytes=8)
    assert list(parser.feed('{"x":1}{"x":2}')) == [{"x": 1}, {"x": 2}]
    with pytest.raises(CLIJSONDecodeError):
        list(parser.feed('{"é":12}'))


def test_one_character_reads_support_whitespace_and_escapes():
    parser = JsonStream()
    expected = {"text": "a \\b\nc"}
    parts = json.dumps(expected)
    assert [item for char in parts for item in parser.feed(char)] == [expected]
    parser.finish()


def transport(stdout, stderr=(), exit_code=0):
    client = SubprocessCLITransport("test", ClaudeCodeOptions(), cli_path="unused")
    client._process = MagicMock(wait=AsyncMock(return_value=exit_code))
    client._stdout_stream = MagicMock()
    client._stdout_stream.__aiter__.return_value = stdout
    client._stderr_stream = MagicMock()
    client._stderr_stream.__aiter__.return_value = stderr
    return client


@pytest.mark.parametrize("bad_output", ['{"x":', '{"x":invalid}'])
def test_public_decode_errors_are_not_silently_discarded(bad_output):
    async def read():
        client = transport([bad_output])
        with pytest.raises(CLIJSONDecodeError):
            _ = [item async for item in client.receive_messages()]

    anyio.run(read)


def test_nonzero_exit_without_error_keyword_preserves_bounded_stderr():
    async def read():
        client = transport([], ["x" * 70000, "permission denied"], 12)
        with pytest.raises(ProcessError) as exc:
            _ = [item async for item in client.receive_messages()]
        assert exc.value.exit_code == 12
        assert exc.value.stderr.endswith("permission denied")
        assert len(exc.value.stderr) == 65536

    anyio.run(read)


def test_multiple_messages_in_one_chunk_and_no_final_newline():
    async def read():
        client = transport(['{"a":1}\n{"b":"te', ' xt"}'])
        assert [item async for item in client.receive_messages()] == [
            {"a": 1},
            {"b": "te xt"},
        ]

    anyio.run(read)


def test_real_pipe_drains_large_stderr_while_parsing_stdout():
    import sys
    from unittest.mock import patch

    async def read():
        client = SubprocessCLITransport("test", ClaudeCodeOptions(), cli_path="unused")
        script = (
            "import sys; sys.stderr.write('x' * 200000); "
            "import json; print(json.dumps({'text': 'a' * 150000})); print(json.dumps({'ok': True}))"
        )
        with patch.object(
            client, "_build_command", return_value=[sys.executable, "-c", script]
        ):
            await client.connect()
        try:
            with anyio.fail_after(10):
                assert [item async for item in client.receive_messages()] == [
                    {"text": "a" * 150000},
                    {"ok": True},
                ]
        finally:
            await client.disconnect()

    anyio.run(read)
