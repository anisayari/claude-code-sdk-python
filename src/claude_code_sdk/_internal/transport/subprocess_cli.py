"""Subprocess transport implementation using Claude Code CLI."""

import json
import os
import shutil
import sys
from codecs import getincrementaldecoder
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import suppress
from pathlib import Path
from subprocess import PIPE
from typing import Any

import anyio
from anyio.abc import ByteReceiveStream, Process
from anyio.streams.text import TextReceiveStream

from ..._errors import CLIConnectionError, CLINotFoundError, ProcessError
from ..._errors import CLIJSONDecodeError as SDKJSONDecodeError
from ...types import ClaudeCodeOptions
from . import Transport
from ._json_stream import JsonStream


async def _decode_stdout(stream: ByteReceiveStream) -> AsyncIterator[str]:
    """Decode pipe fragments strictly, including a partial code point at EOF."""
    decoder = getincrementaldecoder("utf-8")()
    async for chunk in stream:
        try:
            text = decoder.decode(chunk)
        except UnicodeDecodeError as exc:
            # One read can contain valid records followed by a corrupt byte.
            # The decoder includes any pending bytes in the failing input.
            if exc.start:
                yield exc.object[: exc.start].decode("utf-8")
            raise
        if text:
            yield text
    decoder.decode(b"", final=True)


class SubprocessCLITransport(Transport):
    """Subprocess transport using Claude Code CLI."""

    def __init__(
        self,
        prompt: str,
        options: ClaudeCodeOptions,
        cli_path: str | Path | None = None,
    ):
        self._prompt = prompt
        self._options = options
        self._cli_path = str(cli_path) if cli_path else self._find_cli()
        self._cwd = str(options.cwd) if options.cwd else None
        self._process: Process | None = None
        self._stdout_stream: AsyncIterator[str] | None = None
        self._stderr_stream: TextReceiveStream | None = None

    def _find_cli(self) -> str:
        """Find Claude Code CLI binary."""
        if cli := shutil.which("claude"):
            return cli

        locations = [
            Path.home() / ".npm-global/bin/claude",
            Path("/usr/local/bin/claude"),
            Path.home() / ".local/bin/claude",
            Path.home() / "node_modules/.bin/claude",
            Path.home() / ".yarn/bin/claude",
        ]

        for path in locations:
            if path.exists() and path.is_file():
                return str(path)

        node_installed = shutil.which("node") is not None

        if not node_installed:
            error_msg = "Claude Code requires Node.js, which is not installed.\n\n"
            error_msg += "Install Node.js from: https://nodejs.org/\n"
            error_msg += "\nAfter installing Node.js, install Claude Code:\n"
            error_msg += "  npm install -g @anthropic-ai/claude-code"
            raise CLINotFoundError(error_msg)

        raise CLINotFoundError(
            "Claude Code not found. Install with:\n"
            "  npm install -g @anthropic-ai/claude-code\n"
            "\nIf already installed locally, try:\n"
            '  export PATH="$HOME/node_modules/.bin:$PATH"\n'
            "\nOr specify the path when creating transport:\n"
            "  SubprocessCLITransport(..., cli_path='/path/to/claude')"
        )

    def _build_command(self) -> list[str]:
        """Build CLI command with arguments."""
        cmd = [self._cli_path, "--output-format", "stream-json", "--verbose"]

        if self._options.system_prompt:
            cmd.extend(["--system-prompt", self._options.system_prompt])

        if self._options.append_system_prompt:
            cmd.extend(["--append-system-prompt", self._options.append_system_prompt])

        if self._options.allowed_tools:
            cmd.extend(["--allowedTools", ",".join(self._options.allowed_tools)])

        if self._options.max_turns:
            cmd.extend(["--max-turns", str(self._options.max_turns)])

        if self._options.disallowed_tools:
            cmd.extend(["--disallowedTools", ",".join(self._options.disallowed_tools)])

        if self._options.model:
            cmd.extend(["--model", self._options.model])

        if self._options.permission_prompt_tool_name:
            cmd.extend(
                ["--permission-prompt-tool", self._options.permission_prompt_tool_name]
            )

        if self._options.permission_mode:
            cmd.extend(["--permission-mode", self._options.permission_mode])

        if self._options.continue_conversation:
            cmd.append("--continue")

        if self._options.resume:
            cmd.extend(["--resume", self._options.resume])

        if self._options.mcp_servers:
            cmd.extend(
                ["--mcp-config", json.dumps({"mcpServers": self._options.mcp_servers})]
            )

        cmd.extend(["--print", self._prompt])
        return cmd

    async def connect(self) -> None:
        """Start subprocess."""
        if self._process:
            return

        cmd = self._build_command()
        try:
            self._process = await anyio.open_process(
                cmd,
                stdin=None,
                stdout=PIPE,
                stderr=PIPE,
                cwd=self._cwd,
                env={**os.environ, "CLAUDE_CODE_ENTRYPOINT": "sdk-py"},
            )

            if self._process.stdout:
                self._stdout_stream = _decode_stdout(self._process.stdout)
            if self._process.stderr:
                self._stderr_stream = TextReceiveStream(
                    self._process.stderr, errors="replace"
                )

        except FileNotFoundError as e:
            raise CLINotFoundError(f"Claude Code not found at: {self._cli_path}") from e
        except Exception as e:
            raise CLIConnectionError(f"Failed to start Claude Code: {e}") from e

    async def disconnect(self) -> None:
        """Reap the CLI and release both pipes, including after cancellation."""
        process = self._process
        if not process:
            return

        self._process = None
        self._stdout_stream = None
        self._stderr_stream = None

        with anyio.CancelScope(shield=True):
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.terminate()
            # Closing the pipes also releases a child blocked writing to a full pipe.
            with anyio.move_on_after(5.0) as timeout:
                await process.aclose()
            if timeout.cancel_called and process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.wait()

    async def send_request(self, messages: list[Any], options: dict[str, Any]) -> None:
        """Not used for CLI transport - args passed via command line."""

    async def receive_messages(self) -> AsyncGenerator[dict[str, Any], None]:
        """Receive messages from CLI."""
        process = self._process
        if not process or not self._stdout_stream:
            raise CLIConnectionError("Not connected")

        stderr_tail = ""
        parser = JsonStream()
        debug_json = os.getenv("CLAUDE_CODE_DEBUG_JSON", "").lower() == "true"
        stdout = aiter(self._stdout_stream)
        stderr = aiter(self._stderr_stream) if self._stderr_stream else None

        async def read_stderr() -> None:
            """Drain diagnostics concurrently without retaining an unbounded log."""
            nonlocal stderr_tail
            if stderr is not None:
                with suppress(anyio.ClosedResourceError):
                    while (chunk := await anext(stderr, None)) is not None:
                        stderr_tail = (stderr_tail + chunk)[-65536:]

        # Never suspend at a yield inside an AnyIO task group. A caller may use
        # a different timeout or task for the next read, or close the stream early.
        finished = False
        while not finished:
            batch: list[dict[str, Any]] = []
            decode_error: SDKJSONDecodeError | None = None
            async with anyio.create_task_group() as tg:
                tg.start_soon(read_stderr)
                try:
                    while not batch:
                        chunk = await anext(stdout, None)
                        if chunk is None:
                            parser.finish()
                            finished = True
                            break
                        if debug_json:
                            print(
                                f"[DEBUG] Received {len(chunk)} characters",
                                file=sys.stderr,
                            )
                        batch.extend(parser.feed(chunk))
                except UnicodeDecodeError as exc:
                    decode_error = SDKJSONDecodeError("Invalid UTF-8 from CLI", exc)
                except SDKJSONDecodeError as exc:
                    decode_error = exc
                except anyio.ClosedResourceError:
                    finished = True
                    tg.cancel_scope.cancel()

                # On normal EOF collect all remaining diagnostics before wait().
                if not finished:
                    tg.cancel_scope.cancel()

            for data in batch:
                yield data
            if decode_error is not None:
                raise decode_error

        exit_code = await process.wait()
        if exit_code != 0:
            raise ProcessError(
                "CLI process failed",
                exit_code=exit_code,
                stderr=stderr_tail.strip() or None,
            )

    def is_connected(self) -> bool:
        """Check if subprocess is running."""
        return self._process is not None and self._process.returncode is None
