"""In-memory pipe fixtures, without starting a CLI."""

from importlib.util import find_spec
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import pytest

from claude_code_sdk._errors import CLIJSONDecodeError
from claude_code_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
from claude_code_sdk.types import ClaudeCodeOptions

pytestmark = pytest.mark.parametrize(
    "backend", ["asyncio", "trio"] if find_spec("trio") else ["asyncio"]
)


async def connected(stdout):
    process = MagicMock(stdout=stdout, stderr=None, returncode=0)
    process.wait = AsyncMock(return_value=0)
    process.aclose = AsyncMock()
    client = SubprocessCLITransport("test", ClaudeCodeOptions(), cli_path="unused")
    with patch("anyio.open_process", AsyncMock(return_value=process)):
        await client.connect()
    return client


async def read(chunks, expected, invalid=False):
    sender, receiver = anyio.create_memory_object_stream[bytes](len(chunks))
    for chunk in chunks:
        if chunk:
            sender.send_nowait(chunk)
    sender.close()
    async with receiver:
        client = await connected(receiver)
        try:
            stream = client.receive_messages()
            for item in expected:
                assert await anext(stream) == item
            if invalid:
                with pytest.raises(CLIJSONDecodeError) as error:
                    await anext(stream)
                assert isinstance(error.value.original_error, UnicodeDecodeError)
            else:
                assert await anext(stream, None) is None
        finally:
            await client.disconnect()


def test_utf8_every_byte_boundary(backend):
    async def run():
        raw = '{"text":"é🦋中"}{"ok":true}'.encode()
        expected = [{"text": "é🦋中"}, {"ok": True}]
        for i in range(len(raw) + 1):
            await read([raw[:i], raw[i:]], expected)
        await read([bytes([b]) for b in raw], expected)

    anyio.run(run, backend=backend)


@pytest.mark.parametrize("suffix", [b"\xf0\x9f", b"\xff", b"\xe2!"])
def test_utf8_error_after_complete_message_is_independent_of_chunking(suffix, backend):
    async def run():
        raw = '{"text":"🌱"}'.encode() + suffix
        for i in range(len(raw) + 1):
            await read([raw[:i], raw[i:]], [{"text": "🌱"}], invalid=True)

    anyio.run(run, backend=backend)


def test_waiting_for_continuation_byte_is_cancellable(backend):
    async def run():
        sender, receiver = anyio.create_memory_object_stream[bytes](1)
        async with sender, receiver:
            sender.send_nowait(b'{"text":"\xf0')
            client = await connected(receiver)
            try:
                stream = client.receive_messages()
                async with anyio.create_task_group() as tasks:
                    tasks.start_soon(anext, stream)
                    with anyio.fail_after(2):
                        while not receiver.statistics().tasks_waiting_receive:
                            await anyio.sleep(0)
                    tasks.cancel_scope.cancel()
                assert await anext(stream, None) is None
            finally:
                await client.disconnect()

    anyio.run(run, backend=backend)
