"""Public iterator lifetime tests using only synthetic local processes."""

import os
import sys
from contextlib import aclosing, asynccontextmanager
from importlib.util import find_spec
from unittest.mock import patch

import anyio
import pytest

from claude_code_sdk import CLIJSONDecodeError, ProcessError, query
from claude_code_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

ENTRYPOINT = "CLAUDE_CODE_ENTRYPOINT"
SCRIPT = (
    "import os,json; "
    "print(json.dumps(dict(type='system',subtype=os.getenv('CLAUDE_CODE_ENTRYPOINT'))),"
    "flush=True)"
)
SLEEPING_CLI = SCRIPT + "; import time; time.sleep(20)"
pytestmark = pytest.mark.parametrize(
    "backend", ["asyncio", "trio"] if find_spec("trio") else ["asyncio"]
)


@asynccontextmanager
async def local_cli(script):
    children = []
    open_process = anyio.open_process

    async def open_child(*args, **kwargs):
        child = await open_process(*args, **kwargs)
        children.append(child)
        return child

    with (
        patch.object(SubprocessCLITransport, "_find_cli", return_value="unused"),
        patch.object(
            SubprocessCLITransport,
            "_build_command",
            return_value=[sys.executable, "-c", script],
        ),
        patch("anyio.open_process", open_child),
    ):
        try:
            yield children
        finally:
            with anyio.CancelScope(shield=True):
                for child in children:
                    if child.returncode is None:
                        child.kill()
                        await child.aclose()


def test_entrypoint_applies_to_the_child_only(monkeypatch, backend):
    monkeypatch.setenv(ENTRYPOINT, "host-app")

    async def run():
        async with local_cli(SCRIPT):
            results = [message async for message in query(prompt="fixture")]
        assert [message.subtype for message in results] == ["sdk-py"]
        assert os.environ[ENTRYPOINT] == "host-app"

    anyio.run(run, backend=backend)


def test_closing_after_one_message_reaps_the_process_immediately(backend):
    async def run():
        async with local_cli(SLEEPING_CLI) as children:
            async with aclosing(query(prompt="fixture")) as messages:
                with anyio.fail_after(5):
                    message = await anext(messages)
                assert message.subtype == "sdk-py"
                assert children[0].returncode is None
            assert children[0].returncode is not None

    anyio.run(run, backend=backend)


def test_cancelled_read_reaps_the_process_before_returning(backend):
    async def run():
        async with (
            local_cli(SLEEPING_CLI) as children,
            aclosing(query(prompt="fixture")) as messages,
        ):
            await anext(messages)
            with anyio.CancelScope() as scope:
                scope.cancel()
                await anext(messages)
            assert scope.cancelled_caught
            assert children[0].returncode is not None

    anyio.run(run, backend=backend)


def test_valid_prefix_survives_a_malformed_message(backend):
    async def run():
        script = (
            SCRIPT + "; print('{invalid}', flush=True); import time; time.sleep(20)"
        )
        async with local_cli(script) as children:
            with anyio.fail_after(5):
                async with aclosing(query(prompt="fixture")) as messages:
                    assert (await anext(messages)).subtype == "sdk-py"
                    with pytest.raises(CLIJSONDecodeError):
                        await anext(messages)
                assert children[0].returncode is not None

    anyio.run(run, backend=backend)


def test_interleaved_diagnostics_are_drained_and_bounded(backend):
    script = """
import json, sys
for index in range(12):
    sys.stderr.write('x' * 150000)
    print(json.dumps(dict(type='system', subtype=str(index))), flush=True)
sys.stderr.write('last diagnostic')
sys.exit(9)
"""

    async def run():
        async with local_cli(script):
            received = []
            with anyio.fail_after(10), pytest.raises(ProcessError) as error:
                async for message in query(prompt="fixture"):
                    received.append(message.subtype)
            assert received == [str(i) for i in range(12)]
            assert error.value.exit_code == 9
            assert len(error.value.stderr) == 65536
            assert error.value.stderr.endswith("last diagnostic")

    anyio.run(run, backend=backend)
