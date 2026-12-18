"""
nexus_a2a/transport/sse.py

SSEStreamer — consumes a Server-Sent Events (SSE) stream from a remote A2A
agent and yields typed events as they arrive.

A2A streaming protocol:
  The remote agent sends a stream of newline-delimited SSE events:
    data: {"type": "task_status", ...}
    data: {"type": "artifact_chunk", ...}
    data: {"type": "done"}

  Each event is parsed and yielded as a typed StreamEvent so callers
  never deal with raw strings.

Also provides SSEFormatter — the server side utility that formats
Python objects into valid SSE lines to send to clients.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import httpx

from nexus_a2a.models.task import Task

logger = logging.getLogger(__name__)


# ── Event types ───────────────────────────────────────────────────────────────


class StreamEventType(str, Enum):
    """All SSE event types emitted by an A2A streaming agent."""

    TASK_CREATED = "task_created"  # Task object first appears
    TASK_STATUS = "task_status"  # State transition (working→completed etc.)
    ARTIFACT_CHUNK = "artifact_chunk"  # Partial artifact content
    ARTIFACT_COMPLETE = "artifact_complete"  # Full artifact available
    MESSAGE = "message"  # Intermediate agent message
    DONE = "done"  # Stream closed normally
    ERROR = "error"  # Stream closed with error
    HEARTBEAT = "heartbeat"  # Keep-alive ping (no payload)


@dataclass
class StreamEvent:
    """
    One parsed event from an SSE stream.

    Fields:
        type:    What kind of event this is.
        data:    Parsed JSON payload (empty dict for heartbeat/done events).
        raw:     The original raw SSE line (useful for debugging).
    """

    type: StreamEventType
    data: dict[str, Any] = field(default_factory=dict)
    raw: str = ""

    @property
    def is_terminal(self) -> bool:
        """True if this event signals the stream has ended."""
        return self.type in {StreamEventType.DONE, StreamEventType.ERROR}

    def as_task(self) -> Task | None:
        """
        Try to parse the event's data as a Task.
        Returns None if the data does not look like a Task
        (missing required identifying fields: 'id' and 'state').
        """
        if "id" not in self.data or "state" not in self.data:
            return None
        try:
            return Task.model_validate(self.data)
        except Exception:
            return None


# ── Shared: SSE wire parsing ──────────────────────────────────────────────────


def parse_sse_data(raw: str) -> StreamEvent | None:
    """
    Parse one SSE 'data:' payload into a StreamEvent.

    Returns None for malformed JSON or an unrecognised event type, so a
    single bad line cannot kill an otherwise healthy stream.
    """
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("SSE: could not parse JSON from line: %r", raw)
        return None

    if not isinstance(payload, dict):
        logger.warning("SSE: event payload is not an object: %r", raw)
        return None

    try:
        event_type = StreamEventType(payload.get("type", ""))
    except ValueError:
        logger.warning("SSE: unknown event type: %r", payload.get("type"))
        return None

    return StreamEvent(type=event_type, data=payload, raw=raw)


#: Longest SSE line (in characters) accepted from a remote agent. A line that
#: never ends would otherwise be buffered in memory without limit.
DEFAULT_MAX_SSE_LINE = 1024 * 1024

# The line breaks str.splitlines() honours — the same set httpx's own
# Response.aiter_lines() splits on, so parsing is unchanged.
_NEWLINE_CHARS = "\n\r\x0b\x0c\x1c\x1d\x1e\x85  "


def _line_too_long(response: httpx.Response, limit: int) -> Exception:
    # Imported here: http_client imports this module.
    from nexus_a2a.security.redaction import redact_url
    from nexus_a2a.transport.http_client import ResponseTooLargeError

    try:
        url = redact_url(str(response.request.url))
    except RuntimeError:  # response built without a request
        url = "<unknown>"
    return ResponseTooLargeError(
        url, f"SSE line exceeds the {limit}-character limit (max_sse_line)"
    )


async def _aiter_bounded_lines(
    response: httpx.Response, max_line: int | None
) -> AsyncIterator[str]:
    """
    Response.aiter_lines() with a cap on how much of one line is buffered.

    Mirrors httpx's LineDecoder (same line breaks, same handling of a "\\r"
    split across chunks, same flush at end of stream), adding only the check.
    max_line=None or <= 0 disables the cap.
    """
    limit = max_line if max_line and max_line > 0 else None
    buffer: list[str] = []
    buffered = 0
    trailing_cr = False

    async for text in response.aiter_text():
        if trailing_cr:
            text = "\r" + text
            trailing_cr = False
        if text.endswith("\r"):
            trailing_cr = True
            text = text[:-1]
        if not text:
            continue

        trailing_newline = text[-1] in _NEWLINE_CHARS
        lines = text.splitlines()

        if len(lines) == 1 and not trailing_newline:
            buffer.append(lines[0])
            buffered += len(lines[0])
            if limit is not None and buffered > limit:
                raise _line_too_long(response, limit)
            continue

        if buffer:
            lines[0] = "".join(buffer) + lines[0]
            buffer = []
            buffered = 0

        if not trailing_newline:
            last = lines.pop()
            buffer = [last]
            buffered = len(last)

        for line in lines:
            if limit is not None and len(line) > limit:
                raise _line_too_long(response, limit)
            yield line
        if limit is not None and buffered > limit:
            raise _line_too_long(response, limit)

    if buffer or trailing_cr:
        yield "".join(buffer)


async def iter_sse_events(
    response: httpx.Response,
    max_line: int | None = DEFAULT_MAX_SSE_LINE,
) -> AsyncIterator[StreamEvent]:
    """
    Yield StreamEvents from a streaming httpx response.

    Shared by SSEStreamer (which GETs a task's stream) and
    A2AHttpClient.stream_message() (which POSTs 'message/stream'), so both
    read the wire format the same way.

    SSE format:
        data: {"type": "task_status", "state": "working"}
        (blank line separates events)
        : heartbeat        <- comment line, keep-alive

    Args:
        response: The open streaming response.
        max_line: Longest line accepted, in characters (default 1 MiB).
                  A longer line raises ResponseTooLargeError (a subclass of
                  AgentUnreachableError). None disables the cap.
    """
    async for line in _aiter_bounded_lines(response, max_line):
        line = line.strip()
        if not line:
            continue  # blank line = event separator

        if line.startswith("data:"):
            event = parse_sse_data(line[len("data:") :].strip())
            if event:
                yield event

        elif line.startswith(":"):
            # SSE comment line — used as a heartbeat by some servers
            yield StreamEvent(type=StreamEventType.HEARTBEAT, raw=line)


# ── Client-side: SSEStreamer ──────────────────────────────────────────────────


class SSEStreamer:
    """
    Connects to a remote A2A agent's streaming endpoint and yields
    StreamEvents as they arrive.

    Usage:
        streamer = SSEStreamer("http://agent:8001")
        async with streamer.stream(task_id="abc-123") as events:
            async for event in events:
                if event.type == StreamEventType.ARTIFACT_CHUNK:
                    print(event.data.get("content", ""))
                if event.is_terminal:
                    break

    Args:
        base_url:      The remote agent's base URL.
        timeout:       Max seconds to wait for the next event before giving up.
        headers:       Extra headers (e.g. auth) to include in the request.
        max_line:      Longest SSE line accepted, in characters. Default 1 MiB;
                       None disables the cap. Exceeding it raises
                       ResponseTooLargeError.
    """

    def __init__(
        self,
        base_url: str,
        timeout: float = 60.0,
        headers: dict[str, str] | None = None,
        *,
        max_line: int | None = DEFAULT_MAX_SSE_LINE,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._headers = headers or {}
        self._max_line = max_line

    async def stream(
        self,
        task_id: str,
        path: str = "/stream",
    ) -> AsyncIterator[StreamEvent]:
        """
        Open an SSE connection and yield events until the stream ends.

        Args:
            task_id: The task ID to stream updates for.
            path:    SSE endpoint path on the remote server. Default: /stream.

        Yields:
            StreamEvent for each received SSE data line.
        """
        url = f"{self._base_url}{path}"
        params = {"taskId": task_id}

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream(
                "GET",
                url,
                params=params,
                headers={
                    "Accept": "text/event-stream",
                    "Cache-Control": "no-cache",
                    **self._headers,
                },
            ) as response:
                response.raise_for_status()
                async for event in self._parse_sse_lines(response):
                    yield event
                    if event.is_terminal:
                        return

    async def _parse_sse_lines(
        self,
        response: httpx.Response,
    ) -> AsyncIterator[StreamEvent]:
        """Parse raw SSE lines from the HTTP response body."""
        async for event in iter_sse_events(response, max_line=self._max_line):
            yield event

    @staticmethod
    def _parse_event(raw: str) -> StreamEvent | None:
        """Parse a JSON SSE data payload into a StreamEvent."""
        return parse_sse_data(raw)


# ── Server-side: SSEFormatter ─────────────────────────────────────────────────


class SSEFormatter:
    """
    Formats Python objects into SSE-compliant text lines for sending
    to clients from an agent server.

    Usage (inside a Starlette streaming response):
        async def stream_task(task_id: str):
            yield SSEFormatter.event(StreamEventType.TASK_STATUS,
                                     {"state": "working"})
            # ... do work ...
            yield SSEFormatter.event(StreamEventType.ARTIFACT_CHUNK,
                                     {"content": "partial result..."})
            yield SSEFormatter.done()
    """

    @staticmethod
    def event(event_type: StreamEventType, data: dict[str, Any]) -> str:
        """
        Format a typed event as an SSE data line.

        Args:
            event_type: The type of event.
            data:       The payload to include.

        Returns:
            SSE-formatted string ending with double newline.

        Example output:
            data: {"type": "task_status", "state": "working"}\\n\\n
        """
        payload = json.dumps({"type": event_type.value, **data})
        return f"data: {payload}\n\n"

    @staticmethod
    def heartbeat() -> str:
        """
        Emit a keep-alive comment line.
        Prevents proxies and load balancers from closing idle connections.

        Returns:
            SSE comment line: ': heartbeat\\n\\n'
        """
        return ": heartbeat\n\n"

    @staticmethod
    def done() -> str:
        """
        Emit the terminal 'done' event, signalling the stream is complete.

        Returns:
            SSE data line with type=done.
        """
        return SSEFormatter.event(StreamEventType.DONE, {})

    @staticmethod
    def error(message: str) -> str:
        """
        Emit a terminal error event with a human-readable message.

        Args:
            message: Description of what went wrong.
        """
        return SSEFormatter.event(StreamEventType.ERROR, {"message": message})

    @staticmethod
    def task_status(state: str, task_id: str) -> str:
        """Shortcut: emit a task state transition event."""
        return SSEFormatter.event(
            StreamEventType.TASK_STATUS,
            {"state": state, "taskId": task_id},
        )

    @staticmethod
    def artifact_chunk(
        content: str,
        task_id: str,
        index: int = 0,
        kind: str = "text",
        extra: dict[str, Any] | None = None,
    ) -> str:
        """
        Shortcut: emit one chunk of an artifact being built incrementally.

        `kind` (2.2) is "text", "data" or "file"; `content` is always a string
        so 2.1 clients keep working, and `extra` adds the structured value
        ("data" or "file").
        """
        data: dict[str, Any] = {
            "content": content,
            "taskId": task_id,
            "index": index,
            "kind": kind,
        }
        if extra:
            data.update(extra)
        return SSEFormatter.event(StreamEventType.ARTIFACT_CHUNK, data)
