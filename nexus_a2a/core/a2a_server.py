"""
nexus_a2a/core/a2a_server.py

A2AServer — the inbound half of the A2A protocol.

Until now nexus-a2a could CALL other agents (A2AHttpClient) but could not BE
one: nothing served /.well-known/agent-card.json and nothing handled the
JSON-RPC methods, so two nexus-a2a agents could not actually talk to each
other. A2AServer closes that loop.

It takes a class decorated with @agent and serves it:

    GET  /.well-known/agent-card.json  — discovery; the card @agent built
    POST /                             — JSON-RPC 2.0 endpoint
    GET  /stream?taskId=...            — observe a task as SSE
    GET  /health                       — liveness probe
    GET  /ready                        — readiness probe

JSON-RPC methods (matching A2AHttpClient exactly):

    message/send   params: {message, skillId?, contextId?}  -> Task
    message/stream params: {message, skillId?, contextId?}  -> SSE stream
    tasks/get      params: {taskId}                          -> Task
    tasks/cancel   params: {taskId}                          -> Task

    tasks/pushNotificationConfig/set  params: {taskId, pushNotificationConfig}
    tasks/pushNotificationConfig/get  params: {taskId}

Push notifications:
    A caller that will not wait registers a webhook, either with the message
    that creates the task ('pushNotification' in the params) or later with
    tasks/pushNotificationConfig/set. The agent then POSTs task_completed,
    task_failed, task_cancelled and task_input_required to it, HMAC-signed when
    a signing secret is configured.

    The URL comes from the caller, so registering one is an SSRF primitive:
    URLs resolving to private, loopback or link-local addresses are refused
    unless WebhookConfig(allow_private_urls=True) says otherwise.

Streaming:
    An agent streams by writing run() as an async generator, or by adding a
    stream() method that is one — the contract CapabilityGuard already checks:

        @agent(name="Writer", description="...", streaming=True, url=...)
        class Writer:
            async def run(self, task):
                for word in ["hello", " ", "world"]:
                    yield word

    message/stream emits task_created, one artifact_chunk per yield, then
    task_status and done. A non-streaming agent is still served there as a
    single chunk, and a streaming agent still works over message/send (its
    chunks are folded into one result), so neither side has to care how the
    other is written.

Error model — the split is deliberate:

    HTTP status codes for TRANSPORT-level rejections that happen before
    dispatch (401 auth, 403 trust, 413 too large, 429 rate limit, 400
    malformed). Proxies, WAFs and dashboards can see these, and the client
    treats 4xx as non-retryable, which is correct — retrying a rejected
    credential never helps.

    JSON-RPC error objects for APPLICATION-level failures after dispatch
    (-32601 method not found, -32602 invalid params, -32001 task not found).
    These reach the caller as RemoteAgentError with the code intact.

An agent that raises is NOT an RPC error: the task is recorded as FAILED and
returned as a normal result, so the caller can inspect task.error and the
Dead Letter Queue can capture it.

Usage:
    from nexus_a2a import agent, A2AServer, Task

    @agent(name="Summariser", description="Summarises text.",
           skills=[{"id": "summarise", "name": "Summarise",
                    "description": "One-paragraph summary."}],
           url="http://localhost:8001")
    class SummaryAgent:
        async def run(self, task: Task) -> str:
            return f"Summary: {task.latest_message().text()[:100]}"

    server = A2AServer(SummaryAgent, port=8001)
    await server.start()

Ops endpoints (/metrics, /info, /dlq, traces) live in AgentServer, which is
designed to run on a separate port — the standard app-port / admin-port split.
"""

from __future__ import annotations

import asyncio
import inspect
import ipaddress
import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import (
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route

from nexus_a2a.core.input_handler import InputHandler
from nexus_a2a.core.task_manager import (
    TaskAlreadyDoneError,
    TaskManager,
    TaskNotFoundError,
)
from nexus_a2a.decorators import get_card
from nexus_a2a.models.agent import AgentCard
from nexus_a2a.models.task import (
    Artifact,
    FileContent,
    Message,
    NeedsInput,
    Part,
    PartType,
    PushNotificationConfig,
    Task,
    TaskState,
)
from nexus_a2a.security.middleware import (
    CallerIdentity,
    SecurityMiddleware,
    http_status_for,
)
from nexus_a2a.security.redaction import redact_url
from nexus_a2a.security.validator import PayloadTooLargeError
from nexus_a2a.storage.push_store import AbstractPushStore, InMemoryPushStore
from nexus_a2a.transport.sse import SSEFormatter, StreamEventType
from nexus_a2a.transport.webhook import (
    WebhookConfig,
    WebhookDispatcher,
    WebhookUrlError,
    resolve_webhook_url,
)

if TYPE_CHECKING:
    from nexus_a2a.core.agent_server import AgentServer
    from nexus_a2a.dashboard import Dashboard, DashboardConfig
    from nexus_a2a.dashboard.events import EventHub
    from nexus_a2a.storage.task_store import AbstractTaskStore

logger = logging.getLogger(__name__)

AGENT_CARD_PATH = "/.well-known/agent-card.json"

# Hard ceiling on a request body, enforced while reading it — even with no
# PayloadValidator configured. A PayloadValidator's max_bytes lowers it.
DEFAULT_MAX_BODY_BYTES = 10 * 1024 * 1024

# Push deliveries queued behind the dispatcher's in-flight limit.
_MAX_PENDING_DELIVERIES = 10_000

# Security event kind recorded for each refusal status.
_SECURITY_KIND = {
    400: "bad_request",
    401: "auth_failed",
    403: "forbidden",
    413: "payload_too_large",
    429: "rate_limited",
}

# How long /metrics may reuse its task counts.
_METRICS_CACHE_SEC = 5.0

# JSON-RPC method names — must match transport/http_client.py.
METHOD_SEND = "message/send"
METHOD_STREAM = "message/stream"
METHOD_GET = "tasks/get"
METHOD_CANCEL = "tasks/cancel"
METHOD_PUSH_SET = "tasks/pushNotificationConfig/set"
METHOD_PUSH_GET = "tasks/pushNotificationConfig/get"

# Path the SSEStreamer client GETs to observe an existing task.
STREAM_PATH = "/stream"

# JSON-RPC error codes. -32000..-32099 is the server-defined range.
ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603
ERR_TASK_NOT_FOUND = -32001
ERR_TASK_NOT_WAITING = -32002
ERR_PUSH_NOT_SUPPORTED = -32003
ERR_PUSH_INVALID_URL = -32004


# ── Exceptions ────────────────────────────────────────────────────────────────


class A2AServerError(Exception):
    """Base class for A2AServer configuration errors."""


class InvalidAgentError(A2AServerError):
    """Raised when the object passed to A2AServer is not a usable agent."""


class InsecureServerError(A2AServerError):
    """
    Raised by start() when an agent with no security would be reachable from
    other machines. Pass security=..., bind 127.0.0.1, or set
    allow_insecure=True (nexus.toml: [security] allow_insecure = true).
    """


# ── Stream watchers ───────────────────────────────────────────────────────────

# How long a follower waits for the next event before sending a keep-alive.
_DEFAULT_HEARTBEAT_SEC = 15.0

# Events buffered per follower. A follower that falls further behind than this
# is disconnected rather than allowed to grow memory without bound.
_WATCHER_QUEUE_SIZE = 256


@dataclass(eq=False)  # identity hashing: watchers live in a set
class _Watcher:
    """One GET /stream follower."""

    queue: asyncio.Queue[tuple[str, bool]] = field(
        default_factory=lambda: asyncio.Queue(maxsize=_WATCHER_QUEUE_SIZE)
    )
    overflowed: bool = False


class _TaskWatchers:
    """
    Fans a task's SSE lines out to everyone following it via GET /stream.

    In-process only: a follower on one replica does not see a task running on
    another.
    """

    def __init__(self) -> None:
        self._subs: dict[str, set[_Watcher]] = {}
        # Lines already emitted by a run still in progress. A follower that
        # joins mid-run would otherwise miss every chunk before it arrived,
        # since in-flight chunks are not persisted until the task finishes.
        self._backlog: dict[str, list[str]] = {}

    def subscribe(self, task_id: str) -> tuple[_Watcher, list[str]]:
        """
        Start following a task. Returns the watcher and the lines the current
        run has already emitted. No await happens between the two, so nothing
        published can fall into the gap.
        """
        watcher = _Watcher()
        self._subs.setdefault(task_id, set()).add(watcher)
        return watcher, list(self._backlog.get(task_id, ()))

    def end(self, task_id: str) -> None:
        """Forget a run's backlog. Safe to call more than once."""
        self._backlog.pop(task_id, None)

    def unsubscribe(self, task_id: str, watcher: _Watcher) -> None:
        subs = self._subs.get(task_id)
        if subs is None:
            return
        subs.discard(watcher)
        if not subs:
            del self._subs[task_id]

    def publish(self, task_id: str, line: str, terminal: bool = False) -> None:
        """Deliver a line without ever blocking the task that produced it."""
        if terminal:
            self.end(task_id)
        else:
            backlog = self._backlog.setdefault(task_id, [])
            if len(backlog) < _WATCHER_QUEUE_SIZE:
                backlog.append(line)

        for watcher in list(self._subs.get(task_id, ())):
            try:
                watcher.queue.put_nowait((line, terminal))
            except asyncio.QueueFull:
                # Too slow to keep up: cut it loose instead of buffering forever.
                watcher.overflowed = True
                self.unsubscribe(task_id, watcher)

    def count(self) -> int:
        return sum(len(s) for s in self._subs.values())


_CREATED_MARKER = f'"type": "{StreamEventType.TASK_CREATED.value}"'


def _is_terminal_line(line: str) -> bool:
    """True for the SSE lines that end a stream: done and error."""
    return f'"type": "{StreamEventType.DONE.value}"' in line or (
        f'"type": "{StreamEventType.ERROR.value}"' in line
    )


# ── Agent invocation ──────────────────────────────────────────────────────────


def streaming_callable(agent: Any) -> Any | None:
    """
    Return the agent's async-generator entry point, or None if it does not
    stream.

    Matches the contract CapabilityGuard already checks for:
      1. a stream() method that is an async generator, or
      2. run() written as an async generator (uses `yield`).

    A class with STREAMING = True declares that its framework adapter handles
    streaming internally; there is no generator for the server to drive, so it
    is treated as non-streaming here and served through run().
    """
    stream = getattr(agent, "stream", None)
    if stream is not None and inspect.isasyncgenfunction(stream):
        return stream

    run = getattr(agent, "run", None)
    if run is not None and inspect.isasyncgenfunction(run):
        return run

    return None


async def _drain_stream(agent: Any, task: Task) -> Any:
    """
    Drain a streaming agent into a single run()-style output.

    A NeedsInput chunk ends the drain and becomes the output, exactly as it
    does in the SSE path — otherwise it would be folded into the chunk list
    and the task would complete instead of pausing.
    """
    gen = streaming_callable(agent)
    if gen is None:  # pragma: no cover - guarded by callers
        raise TypeError("Agent does not expose an async-generator entry point.")

    chunks: list[Any] = []
    async for chunk in gen(task):
        if isinstance(chunk, NeedsInput):
            return chunk
        chunks.append(chunk)
    return _join_chunks(chunks)


def _join_chunks(chunks: list[Any]) -> Any:
    """
    Fold streamed chunks into a single run()-style return value.

    All-strings join into one string, which is the common case (token-by-token
    text). Anything else is returned as a list so structured chunks survive.
    """
    if not chunks:
        return None
    if all(isinstance(c, str) for c in chunks):
        return "".join(chunks)
    # 2.2: with files, the chunks become a multi-part artifact. Flatten
    # yielded lists and join neighbouring text, so tokens streamed before a
    # file make one text part, not one part per token.
    flat = [piece for chunk in chunks for piece in _expand_output(chunk)]
    if any(_is_file_item(piece) for piece in flat):
        merged: list[Any] = []
        for piece in flat:
            if isinstance(piece, str) and merged and isinstance(merged[-1], str):
                merged[-1] += piece
            else:
                merged.append(piece)
        return merged[0] if len(merged) == 1 else merged
    if len(chunks) == 1:
        return chunks[0]
    return chunks


def _is_file_item(item: Any) -> bool:
    return isinstance(item, FileContent | bytes | bytearray | Part)


def _expand_output(item: Any) -> list[Any]:
    """A list that holds files is several parts; anything else is one."""
    if isinstance(item, list | tuple) and any(_is_file_item(x) for x in item):
        return [x for x in item if x is not None]
    return [item]


# ── JSON-RPC helpers ──────────────────────────────────────────────────────────


def _rpc_result(rpc_id: Any, result: dict[str, Any]) -> JSONResponse:
    """Build a JSON-RPC 2.0 success envelope."""
    return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "result": result})


def _rpc_error(
    rpc_id: Any,
    code: int,
    message: str,
    status_code: int = 200,
) -> JSONResponse:
    """
    Build a JSON-RPC 2.0 error envelope.

    Defaults to HTTP 200 because a JSON-RPC error is a well-formed protocol
    response, not a transport failure — the client unwraps it into
    RemoteAgentError with the code preserved.
    """
    return JSONResponse(
        {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": code, "message": message}},
        status_code=status_code,
    )


# ── A2AServer ─────────────────────────────────────────────────────────────────


class A2AServer:
    """
    Serves one @agent-decorated class over the A2A protocol.

    Args:
        agent:        A class decorated with @agent, or an instance of one.
                      A class is instantiated once with no arguments.
        host:         Bind host. Defaults to the agent card's URL host, then
                      '0.0.0.0'.
        port:         Bind port. Defaults to the agent card's URL port, then 8000.
        task_manager: Task lifecycle + persistence. Defaults to an in-memory
                      TaskManager.
        store:        Task store, used only when task_manager is not given.
        security:     SecurityMiddleware to enforce on every inbound RPC.
                      None = no enforcement (the default; harden explicitly).
        public_url:   URL advertised in the served agent card. Defaults to the
                      card's own url.
        log_level:    Uvicorn log level. Defaults to 'warning' (quiet).
        max_body_bytes: Largest request body accepted, enforced while the body
                      is read so an oversized one is never buffered whole.
                      Default: 10 MiB, or enough for one file at the
                      security middleware's FileLimits.max_file_bytes when
                      that is larger. A PayloadValidator's max_bytes, if
                      smaller, takes precedence.
        dashboard:    True (or a DashboardConfig) to also serve the browser
                      dashboard: start() then runs an ops server on
                      127.0.0.1:dashboard_port with the dashboard at /ui, and
                      stop() stops it. See `server.ops` / `server.dashboard`.
        dashboard_port: Port for that ops server. Default 9100.
        wire_format:  How parts are written in responses (2.2): "nexus" (the
                      default, what 2.1 peers read) or "a2a" (the A2A
                      specification's part shape). Both are always accepted
                      on input. Advertised on the agent card.
        admin_token:  Dashboard login token. Default: NEXUS_ADMIN_TOKEN, else
                      one is generated and printed when the server starts.

    Raises:
        InvalidAgentError: agent is not @agent-decorated or has no async run().
    """

    def __init__(
        self,
        agent: Any,
        host: str | None = None,
        port: int | None = None,
        task_manager: TaskManager | None = None,
        store: AbstractTaskStore | None = None,
        security: SecurityMiddleware | None = None,
        public_url: str | None = None,
        log_level: str = "warning",
        input_handler: InputHandler | None = None,
        push_config: WebhookConfig | None = None,
        push_store: AbstractPushStore | None = None,
        stream_heartbeat: float = _DEFAULT_HEARTBEAT_SEC,
        allow_insecure: bool = False,
        max_body_bytes: int | None = None,
        dashboard: bool | DashboardConfig = False,
        dashboard_port: int | None = None,
        admin_token: str | None = None,
        wire_format: str = "nexus",
    ) -> None:
        if max_body_bytes is not None and max_body_bytes <= 0:
            raise ValueError(f"max_body_bytes must be > 0, got {max_body_bytes}")
        self._agent_instance, self._card = self._resolve_agent(agent)
        from nexus_a2a.models.wire import check_wire_format

        self.wire_format = check_wire_format(wire_format)

        card_host, card_port = _split_url(str(self._card.url))
        self.host = host or card_host or "0.0.0.0"
        self.port = port if port is not None else (card_port or 8000)

        self.tasks = task_manager or TaskManager(store=store)
        # Lets agents that suspend via InputHandler.wait_for_input() be resumed
        # by the same wire call that resumes NeedsInput agents.
        self.input_handler = input_handler or InputHandler(self.tasks)
        self.push = WebhookDispatcher(push_config or WebhookConfig())
        self._push_config = push_config or WebhookConfig()
        # Where each task's updates get POSTed. In-memory by default; pass a
        # RedisPushStore so a webhook registered before a restart is honoured.
        self._push_targets: AbstractPushStore = push_store or InMemoryPushStore()
        # Deliveries run detached; keep references so they are not GC'd
        # mid-flight, and so tests can await them.
        self._push_tasks: set[asyncio.Task[None]] = set()
        # Runs started outside a request (dashboard retries).
        self._background: set[asyncio.Task[Any]] = set()
        # Optional observer for security and webhook events (the dashboard's
        # EventHub). None costs nothing.
        self.event_hub: EventHub | None = None
        self.security = security or SecurityMiddleware()
        self.max_body_bytes = _body_cap(max_body_bytes, self.security)
        self._watchers = _TaskWatchers()
        self._stream_heartbeat = stream_heartbeat
        self.allow_insecure = allow_insecure
        self.public_url = (public_url or str(self._card.url)).rstrip("/")
        self.log_level = log_level

        self._started_at: float | None = None
        self._metrics_cache: tuple[float, dict[str, int]] | None = None
        self._server: uvicorn.Server | None = None
        self._serve_task: asyncio.Task[None] | None = None

        # Optional dashboard, served by its own ops server (never this port).
        self.ops: AgentServer | None = None
        self.dashboard: Dashboard | None = None
        if dashboard:
            self._init_dashboard(dashboard, dashboard_port, admin_token)

        self._app = self._build_app()

    def _init_dashboard(
        self,
        option: bool | DashboardConfig,
        port: int | None,
        admin_token: str | None,
    ) -> None:
        """Wire Dashboard + AgentNetwork + AgentServer for dashboard=True."""
        from nexus_a2a.core.agent_server import AgentServer
        from nexus_a2a.dashboard import Dashboard, DashboardConfig
        from nexus_a2a.dashboard.setup import (
            DEFAULT_DASHBOARD_HOST,
            DEFAULT_DASHBOARD_PORT,
            resolve_admin_token,
        )
        from nexus_a2a.network import AgentNetwork

        config = option if isinstance(option, DashboardConfig) else DashboardConfig()
        token, generated = resolve_admin_token(admin_token)
        network = AgentNetwork(task_manager=self.tasks)
        self.dashboard = Dashboard(
            admin_token=token, server=self, network=network, config=config
        )
        if generated:
            self.dashboard.generated_token = token
        # Loopback unless remote access was asked for explicitly.
        ops_host = self.host if config.allow_remote else DEFAULT_DASHBOARD_HOST
        self.ops = AgentServer(
            network=network,
            host=ops_host,
            port=port if port is not None else DEFAULT_DASHBOARD_PORT,
            admin_token=token,
            dashboard=self.dashboard,
        )

    # ── Agent resolution ──────────────────────────────────────────────────────

    @staticmethod
    def _resolve_agent(agent: Any) -> tuple[Any, AgentCard]:
        """
        Accept either an @agent class or an instance of one, and return
        (instance, card).

        Raises:
            InvalidAgentError: Not decorated, or missing an async run().
        """
        target_cls = agent if inspect.isclass(agent) else type(agent)

        try:
            card = get_card(target_cls)
        except TypeError as exc:
            raise InvalidAgentError(
                f"'{target_cls.__name__}' is not decorated with @agent. "
                "Apply @agent to the class before serving it."
            ) from exc

        instance = agent() if inspect.isclass(agent) else agent

        run = getattr(instance, "run", None)
        # An async generator is a valid run(): that is how a streaming agent is
        # written, and iscoroutinefunction() is False for those.
        if run is None or not (
            inspect.iscoroutinefunction(run) or inspect.isasyncgenfunction(run)
        ):
            raise InvalidAgentError(
                f"'{target_cls.__name__}' must define 'async def run(self, task)'."
            )

        return instance, card

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def card(self) -> AgentCard:
        """The AgentCard this server advertises."""
        return self._card

    @property
    def app(self) -> Starlette:
        """The underlying ASGI app — mount it yourself if you prefer."""
        return self._app

    @property
    def uptime_seconds(self) -> float | None:
        """Seconds since start(), or None if not running."""
        if self._started_at is None:
            return None
        return time.monotonic() - self._started_at

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """
        Start serving in a background asyncio task and return immediately.

        Raises:
            RuntimeError: If the server is already running.
        """
        if self._serve_task is not None and not self._serve_task.done():
            raise RuntimeError(f"A2AServer for '{self._card.name}' already running.")

        self._refuse_if_insecure()

        config = uvicorn.Config(
            self._app,
            host=self.host,
            port=self.port,
            log_level=self.log_level,
            lifespan="off",
        )
        self._server = uvicorn.Server(config)
        self._serve_task = asyncio.create_task(self._server.serve())
        self._started_at = time.monotonic()

        await self._wait_until_started()

        logger.info(
            "A2AServer '%s' listening on %s:%d (security: %s)",
            self._card.name,
            self.host,
            self.port,
            self.security.summary() if self.security.enabled else "disabled",
        )

        if self.ops is not None and self.dashboard is not None:
            from nexus_a2a.dashboard.setup import announce, dashboard_url

            try:
                await self.ops.start()
            except BaseException:
                await self.stop()
                raise
            announce(
                dashboard_url(self.ops.host, self.ops.port),
                self.dashboard.generated_token,
            )

    def _refuse_if_insecure(self) -> None:
        """
        Refuse to serve an agent with no security beyond this machine.

        Through 1.9 this was a FutureWarning. Accept the risk deliberately —
        e.g. behind a gateway that authenticates for you — with
        allow_insecure=True (or [security] allow_insecure = true).

        Raises:
            InsecureServerError: Non-loopback bind with no security stage.
        """
        if self.allow_insecure or self.security.enabled:
            return
        if _is_loopback(self.host):
            return
        raise InsecureServerError(
            f"A2AServer '{self._card.name}' would bind {self.host}:{self.port} "
            "with no authentication, trust rules, rate limit or payload "
            "validation, so anyone who can reach it could run the agent. Pass "
            "security=SecurityMiddleware(...), bind 127.0.0.1, or set "
            "allow_insecure=True ([security] allow_insecure = true in "
            "nexus.toml) to accept the risk explicitly — e.g. when a gateway "
            "in front of this container does the authentication."
        )

    # Kept for code that called the 1.9 name.
    _warn_if_insecure = _refuse_if_insecure

    async def stop(self) -> None:
        """Shut the server down cleanly. Safe to call when not running."""
        if self.ops is not None:
            await self.ops.stop()
        if self._server is not None:
            self._server.should_exit = True

        if self._serve_task is not None:
            try:
                await asyncio.wait_for(self._serve_task, timeout=10.0)
            except TimeoutError:
                self._serve_task.cancel()
            except asyncio.CancelledError:
                pass

        self._server = None
        self._serve_task = None
        self._started_at = None
        logger.info("A2AServer '%s' stopped.", self._card.name)

    async def __aenter__(self) -> A2AServer:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()

    async def _wait_until_started(self, timeout: float = 5.0) -> None:
        """Poll uvicorn until it reports started, so start() is not racy."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._server is not None and self._server.started:
                return
            if self._serve_task is not None and self._serve_task.done():
                # Surface a bind failure instead of hanging.
                self._serve_task.result()
                return
            await asyncio.sleep(0.01)
        logger.warning(
            "A2AServer '%s' did not report started within %.1fs.",
            self._card.name,
            timeout,
        )

    # ── ASGI app ──────────────────────────────────────────────────────────────

    def _build_app(self) -> Starlette:
        """Build the Starlette application."""

        async def agent_card(request: Request) -> Response:
            return await self._handle_agent_card(request)

        async def rpc(request: Request) -> Response:
            return await self._handle_rpc(request)

        async def health(request: Request) -> Response:
            return JSONResponse({"status": "ok", "agent": self._card.name})

        async def ready(request: Request) -> Response:
            return await self._handle_ready(request)

        async def stream_get(request: Request) -> Response:
            return await self._handle_stream_get(request)

        async def metrics(request: Request) -> Response:
            return await self._handle_metrics(request)

        return Starlette(
            routes=[
                Route(AGENT_CARD_PATH, agent_card),
                Route("/health", health),
                Route("/ready", ready),
                Route(STREAM_PATH, stream_get),
                Route("/metrics", metrics),
                Route("/", rpc, methods=["POST"]),
            ],
        )

    # ── Handlers ──────────────────────────────────────────────────────────────

    async def _handle_agent_card(self, request: Request) -> Response:
        """GET /.well-known/agent-card.json — the discovery document."""
        data = self._card.to_well_known_dict()
        data["url"] = self.public_url
        # 2.2: this server accepts file parts and writes parts in this shape.
        capabilities = data.setdefault("capabilities", {})
        if isinstance(capabilities, dict):
            capabilities["files"] = True
            capabilities["wireFormat"] = self.wire_format

        # Advertise the auth this server actually ENFORCES. The decorator's
        # card defaults to scheme "none", so an agent secured through
        # SecurityMiddleware (or [security] in nexus.toml) used to tell every
        # client that discovered it that no credentials were needed.
        enforced = self._advertised_auth()
        if enforced is not None:
            data["authentication"] = enforced
        return JSONResponse(data)

    def _advertised_auth(self) -> dict[str, Any] | None:
        """Scheme (and header) the security layer requires, never secrets."""
        auth = self.security.auth
        if auth is None:
            return None
        config = auth.advertised_config()
        if config is None:
            return None
        advertised: dict[str, Any] = {"scheme": config.scheme.value}
        if config.scheme.value == "api_key":
            advertised["header_name"] = config.header_name
        return advertised

    async def _handle_metrics(self, request: Request) -> Response:
        """
        GET /metrics — Prometheus text format.

            nexus_a2a_tasks_active          tasks not yet finished
            nexus_a2a_tasks{state="..."}    tasks currently held, by state
            nexus_a2a_stream_watchers       live GET /stream followers
            nexus_a2a_uptime_seconds

        Public, like AgentServer's, so a scraper needs no credentials. It
        reports counts only — never task content.
        """
        by_state = await self._task_counts()

        active = sum(
            by_state[state.value] for state in TaskState if not state.is_terminal
        )

        lines = [
            "# HELP nexus_a2a_tasks_active Tasks not yet in a terminal state.",
            "# TYPE nexus_a2a_tasks_active gauge",
            f"nexus_a2a_tasks_active {active}",
            "# HELP nexus_a2a_tasks Tasks currently held, by state.",
            "# TYPE nexus_a2a_tasks gauge",
        ]
        lines += [
            f'nexus_a2a_tasks{{state="{state}"}} {count}'
            for state, count in by_state.items()
        ]
        lines += [
            "# TYPE nexus_a2a_stream_watchers gauge",
            f"nexus_a2a_stream_watchers {self._watchers.count()}",
            "# TYPE nexus_a2a_uptime_seconds gauge",
            f"nexus_a2a_uptime_seconds {round(self.uptime_seconds or 0.0, 2)}",
        ]
        return PlainTextResponse(
            "\n".join(lines) + "\n",
            media_type="text/plain; version=0.0.4",
        )

    async def _task_counts(self) -> dict[str, int]:
        """
        Tasks held, by state — cached briefly.

        /metrics is public, and counting means reading every stored task. A
        short cache keeps a scraper (or anyone hammering the endpoint) from
        turning each request into a full scan of the store.
        """
        now = time.monotonic()
        cached = self._metrics_cache
        if cached is not None and now - cached[0] < _METRICS_CACHE_SEC:
            return dict(cached[1])
        by_state: dict[str, int] = {state.value: 0 for state in TaskState}
        try:
            for task in await self.tasks.list_all():
                by_state[_state_value(task.state)] += 1
        except Exception:
            logger.exception("A2AServer /metrics could not read the task store")
            return by_state
        self._metrics_cache = (now, by_state)
        return dict(by_state)

    async def _handle_ready(self, request: Request) -> Response:
        """GET /ready — 200 only when the task store answers."""
        try:
            # A keyed probe, not list_all(): this endpoint is public and was
            # loading every stored task on each request.
            await self.tasks.ping()
        except Exception:
            # The exception can carry hostnames or DSN fragments; keep it in
            # the server log, not in an unauthenticated response.
            logger.warning("A2AServer /ready: task store unreachable", exc_info=True)
            return JSONResponse(
                {"ready": False, "reason": "task store unreachable"},
                status_code=503,
            )
        return JSONResponse({"ready": True, "agent": self._card.name})

    async def _handle_rpc(self, request: Request) -> Response:
        """POST / — the JSON-RPC 2.0 endpoint."""
        # ── Security stage 1: size, while reading — before any parsing ────────
        try:
            raw = await self._read_body(request)
            self.security.check_size(raw)
        except Exception as exc:
            return self._security_refusal(exc, request)

        # ── Parse the envelope ────────────────────────────────────────────────
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            return _rpc_error(None, ERR_PARSE, f"Parse error: {exc}")

        if not isinstance(body, dict):
            return _rpc_error(None, ERR_INVALID_REQUEST, "Request must be an object.")

        rpc_id = body.get("id")
        method = body.get("method")
        params = body.get("params") or {}

        if not isinstance(method, str):
            return _rpc_error(rpc_id, ERR_INVALID_REQUEST, "Missing 'method'.")
        if not isinstance(params, dict):
            return _rpc_error(rpc_id, ERR_INVALID_PARAMS, "'params' must be an object.")

        # ── Security stages 2-4: who is calling, may they ────────────────────
        skill_id = params.get("skillId")
        try:
            identity = await self._authorize(
                request, skill_id=skill_id if isinstance(skill_id, str) else None
            )
        except Exception as exc:
            return self._security_refusal(exc, request)

        # ── Dispatch ──────────────────────────────────────────────────────────
        owner = _owner_of(identity)
        try:
            if method == METHOD_SEND:
                return await self._rpc_send(rpc_id, params, owner=owner)
            if method == METHOD_STREAM:
                return await self._rpc_stream(rpc_id, params, owner=owner)
            if method == METHOD_GET:
                return await self._rpc_get(rpc_id, params, owner=owner)
            if method == METHOD_CANCEL:
                return await self._rpc_cancel(rpc_id, params, owner=owner)
            if method == METHOD_PUSH_SET:
                return await self._rpc_push_set(rpc_id, params, owner=owner)
            if method == METHOD_PUSH_GET:
                return await self._rpc_push_get(rpc_id, params, owner=owner)
            return _rpc_error(
                rpc_id, ERR_METHOD_NOT_FOUND, f"Method not found: {method}"
            )
        except Exception:  # noqa: BLE001 - last-resort RPC boundary
            # Details go to the log only: exception text can expose internals
            # (paths, hostnames, store errors) to an untrusted caller.
            logger.exception("A2AServer: unhandled error in %s", method)
            return _rpc_error(rpc_id, ERR_INTERNAL, "Internal error")

    async def _authorize(self, request: Request, skill_id: str | None = None) -> Any:
        """
        Run the security chain, passing the client address when supported.

        A SecurityMiddleware subclass written against the older
        authorize(headers, skill_id=None) signature keeps working; it just
        does not get address-based rate limiting.
        """
        kwargs: dict[str, Any] = {"skill_id": skill_id}
        if _accepts_kwarg(self.security.authorize, "client_host"):
            kwargs["client_host"] = request.client.host if request.client else None
        # ASGI TLS extension: servers that terminate TLS themselves (and
        # implement it) hand over the verified client certificate chain.
        tls = (request.scope.get("extensions") or {}).get("tls") or {}
        chain = tls.get("client_cert_chain")
        if chain and _accepts_kwarg(self.security.authorize, "peer_cert_chain"):
            kwargs["peer_cert_chain"] = list(chain)
        return await self.security.authorize(dict(request.headers), **kwargs)

    def _task_out(self, task: Task) -> dict[str, Any]:
        """A task as this server writes it, in its wire format."""
        from nexus_a2a.models.wire import to_wire

        result: dict[str, Any] = to_wire(_task_dict(task), self.wire_format)
        return result

    def _body_limit(self) -> int:
        limit = self.max_body_bytes
        if self.security.validator is not None:
            limit = min(limit, self.security.validator.max_bytes)
        return limit

    async def _read_body(self, request: Request) -> bytes:
        """
        Read the request body, refusing it as soon as it exceeds the limit.

        request.body() buffers everything first, so a multi-gigabyte POST was
        held in memory before any size check ran.

        Raises:
            PayloadTooLargeError: Declared or actual size exceeds the limit.
        """
        limit = self._body_limit()
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > limit:
            raise PayloadTooLargeError(int(declared), limit)
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > limit:
                raise PayloadTooLargeError(len(body), limit)
        return bytes(body)

    # ── Push notifications ────────────────────────────────────────────────────

    async def _register_push(
        self,
        task_id: str,
        raw: Any,
    ) -> tuple[int, str] | None:
        """
        Register where a task's updates should be POSTed.

        Returns None on success, or an (error_code, message) pair so the caller
        can build a response with the right RPC id.

        The URL comes from whoever called the agent, so it is validated here —
        this is the boundary where untrusted input enters.
        """
        if not self._card.capabilities.push_notifications:
            return (
                ERR_PUSH_NOT_SUPPORTED,
                f"Agent '{self._card.name}' declares push_notifications=False "
                "and does not deliver webhooks.",
            )

        try:
            config = PushNotificationConfig.model_validate(raw)
        except Exception as exc:
            return ERR_INVALID_PARAMS, f"Invalid pushNotification config: {exc}"

        # Async resolution: the sync check blocked the event loop for as long
        # as the caller's (attacker-chosen) nameserver took to answer. This is
        # only a registration-time check — delivery re-resolves and pins.
        try:
            await resolve_webhook_url(
                config.url,
                allow_private=self._push_config.allow_private_urls,
                timeout=min(self._push_config.timeout, 5.0),
            )
        except WebhookUrlError as exc:
            logger.warning("Refused webhook registration: %s", exc)
            if self.event_hub is not None:
                self.event_hub.record_security(
                    "webhook_refused", f"task {task_id}: {exc}"
                )
            return ERR_PUSH_INVALID_URL, str(exc)

        await self._push_targets.save(task_id, config)
        logger.info("Push target registered for task %s", task_id)
        return None

    async def _notify(self, task: Task, event: str) -> None:
        """
        Fire a push notification for a task, if one is registered.

        Delivery is detached: a slow or dead webhook must not stall the RPC
        response, and retry/backoff can take seconds. Failures are logged, never
        raised — a broken webhook is not the task's problem. Await
        drain_notifications() when you need delivery to have settled.
        """
        try:
            config = await self._push_targets.get(task.id)
        except Exception:
            # A store outage must not fail the task it was reporting on.
            logger.exception("Could not read push target for task %s", task.id)
            return
        if config is None:
            return

        if len(self._push_tasks) >= _MAX_PENDING_DELIVERIES:
            # The dispatcher already limits deliveries in flight; this bounds
            # the queue behind it, so a flood of tasks with slow webhooks
            # cannot pile up unbounded coroutines.
            logger.warning(
                "Push notification for task %s dropped: %d deliveries pending.",
                task.id,
                len(self._push_tasks),
            )
        else:

            async def deliver() -> None:
                payload_task = task
                try:
                    # Only pass token= when there is one, so a replacement
                    # dispatcher written against the older signature keeps
                    # working for webhooks registered without a token.
                    if config.token is None:
                        record = await self.push.dispatch_silent(
                            config.url, payload_task, event=event
                        )
                    else:
                        record = await self.push.dispatch_silent(
                            config.url, payload_task, event=event, token=config.token
                        )
                    if self.event_hub is not None:
                        self.event_hub.record_webhook(
                            task.id,
                            event,
                            redact_url(config.url, keep_path=False),
                            bool(getattr(record, "succeeded", False)),
                            int(getattr(record, "status_code", 0) or 0),
                            int(getattr(record, "attempts", 0) or 0),
                            getattr(record, "error", None),
                        )
                except Exception:  # noqa: BLE001 - detached, must never escape
                    logger.exception("Push notification failed for task %s", task.id)

            job = asyncio.create_task(deliver())
            self._push_tasks.add(job)
            job.add_done_callback(self._push_tasks.discard)

        # A terminal task will get no further updates, so release the target
        # rather than letting the store grow one entry per task forever.
        if task.state in (TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED):
            try:
                await self._push_targets.delete(task.id)
            except Exception:
                logger.exception("Could not release push target for %s", task.id)

    async def drain_notifications(self, timeout: float = 30.0) -> None:
        """Wait for in-flight push deliveries to finish. Mainly for tests."""
        if not self._push_tasks:
            return
        pending = list(self._push_tasks)
        await asyncio.wait(pending, timeout=timeout)

    async def _rpc_push_set(
        self, rpc_id: Any, params: dict[str, Any], owner: str | None = None
    ) -> Response:
        """tasks/pushNotificationConfig/set — register or replace a target."""
        task_id = params.get("taskId") or params.get("id")
        if not isinstance(task_id, str):
            return _rpc_error(rpc_id, ERR_INVALID_PARAMS, "Missing 'taskId' param.")
        task = await self._get_owned(task_id, owner)
        if task is None:
            return _rpc_error(rpc_id, ERR_TASK_NOT_FOUND, f"Task not found: {task_id}")

        raw = params.get("pushNotificationConfig") or params.get("pushNotification")
        if raw is None:
            return _rpc_error(
                rpc_id, ERR_INVALID_PARAMS, "Missing 'pushNotificationConfig' param."
            )

        failure = await self._register_push(task_id, raw)
        if failure is not None:
            return _rpc_error(rpc_id, failure[0], failure[1])

        return _rpc_result(
            rpc_id,
            {
                "taskId": task_id,
                "pushNotificationConfig": _push_dict(
                    await self._push_targets.get(task_id)
                ),
            },
        )

    async def _rpc_push_get(
        self, rpc_id: Any, params: dict[str, Any], owner: str | None = None
    ) -> Response:
        """tasks/pushNotificationConfig/get — read back a registered target."""
        task_id = params.get("taskId") or params.get("id")
        if not isinstance(task_id, str):
            return _rpc_error(rpc_id, ERR_INVALID_PARAMS, "Missing 'taskId' param.")
        try:
            existing = await self.tasks.get(task_id)
        except TaskNotFoundError:
            existing = None
        if existing is not None and not _may_access(existing, owner):
            return _rpc_error(rpc_id, ERR_TASK_NOT_FOUND, f"Task not found: {task_id}")

        config = await self._push_targets.get(task_id)
        if config is None:
            return _rpc_result(
                rpc_id, {"taskId": task_id, "pushNotificationConfig": None}
            )
        return _rpc_result(
            rpc_id, {"taskId": task_id, "pushNotificationConfig": _push_dict(config)}
        )

    # ── Task creation / continuation ──────────────────────────────────────────

    async def _begin_task(
        self,
        message: Message,
        params: dict[str, Any],
        owner: str | None = None,
    ) -> tuple[Task | None, Response | None, bool]:
        """
        Resolve a send/stream request to the task it should run.

        Returns (task, error_response, resumed). Exactly one of task or
        error_response is set. `resumed` is True when a suspended coroutine was
        woken instead — the agent must NOT be invoked again in that case,
        because the original request is still holding it.

        With no 'taskId' this creates a task. With one it continues that task,
        which is how multi-turn works: COMPLETED is terminal, so an agent adds
        turns by returning NeedsInput rather than finishing.
        """
        rpc_id = params.get("__rpc_id")
        raw_task_id = params.get("taskId")

        if raw_task_id is None:
            skill_id = params.get("skillId")
            context_id = params.get("contextId")
            create_kwargs: dict[str, Any] = {
                "initial_message": message,
                "skill_id": skill_id if isinstance(skill_id, str) else None,
                "context_id": context_id if isinstance(context_id, str) else None,
            }
            # Only pass owner= when there is one, so a TaskManager subclass
            # that overrides create() with the older signature keeps working.
            if owner is not None:
                create_kwargs["owner"] = owner
            task = await self.tasks.create(**create_kwargs)

            raw_push = params.get("pushNotification") or params.get(
                "pushNotificationConfig"
            )
            if raw_push is not None:
                failure = await self._register_push(task.id, raw_push)
                if failure is not None:
                    # Refuse the whole call rather than silently running a task
                    # whose updates the caller believes they will receive.
                    return None, _rpc_error(rpc_id, failure[0], failure[1]), False

            return await self.tasks.start(task.id), None, False

        if not isinstance(raw_task_id, str):
            return (
                None,
                _rpc_error(rpc_id, ERR_INVALID_PARAMS, "'taskId' must be a string."),
                False,
            )

        # multi_turn is what continuation IS, so honour the card's own claim
        # rather than leaving the flag decorative.
        if not self._card.capabilities.multi_turn:
            return (
                None,
                _rpc_error(
                    rpc_id,
                    ERR_TASK_NOT_WAITING,
                    f"Agent '{self._card.name}' declares multi_turn=False and does "
                    "not accept continuations. Omit 'taskId' to start a new task.",
                ),
                False,
            )

        found = await self._get_owned(raw_task_id, owner)
        if found is None:
            return (
                None,
                _rpc_error(
                    rpc_id, ERR_TASK_NOT_FOUND, f"Task not found: {raw_task_id}"
                ),
                False,
            )
        task = found

        # An agent suspended inside InputHandler.wait_for_input() is resumed by
        # firing its event; the request that is still holding that coroutine
        # will finish the task.
        if self.input_handler.is_waiting(raw_task_id):
            await self.input_handler.submit_reply(raw_task_id, message)
            return await self.tasks.get(raw_task_id), None, True

        state = task.state
        if state != TaskState.INPUT_REQUIRED:
            return (
                None,
                _rpc_error(
                    rpc_id,
                    ERR_TASK_NOT_WAITING,
                    f"Task '{raw_task_id}' is '{_state_value(state)}', not "
                    "'input_required'. Only a task awaiting input can be continued; "
                    "omit 'taskId' to start a new one.",
                ),
                False,
            )

        # INPUT_REQUIRED -> WORKING, with the reply appended to history.
        return await self.tasks.provide_input(raw_task_id, message), None, False

    # ── RPC methods ───────────────────────────────────────────────────────────

    async def _rpc_send(
        self, rpc_id: Any, params: dict[str, Any], owner: str | None = None
    ) -> Response:
        """
        message/send — create a task, run the agent, return the finished Task.

        Runs the agent inline and returns the terminal Task, which is what
        A2AHttpClient.send_message() expects.
        """
        raw_message = params.get("message")
        if raw_message is None:
            return _rpc_error(rpc_id, ERR_INVALID_PARAMS, "Missing 'message' param.")

        # ── Security stage 5: payload shape and limits ────────────────────────
        try:
            message = self.security.validate_message(raw_message)
        except Exception as exc:
            status = http_status_for(exc)
            if status == 500:
                return _rpc_error(rpc_id, ERR_INVALID_PARAMS, f"Invalid message: {exc}")
            return self._security_refusal(exc)

        task, error, resumed = await self._begin_task(
            message, {**params, "__rpc_id": rpc_id}, owner=owner
        )
        if error is not None:
            return error
        assert task is not None  # _begin_task sets exactly one of the two

        if resumed:
            # A suspended coroutine was woken; the request holding it finishes
            # the task. Report the current state rather than running it twice.
            return _rpc_result(rpc_id, self._task_out(task))

        return _rpc_result(rpc_id, self._task_out(await self._execute(task)))

    async def _execute(self, task: Task) -> Task:
        """
        Run the agent on a started task and record the outcome.

        An agent that raises is a FAILED task, not an RPC error: the caller
        still gets a Task back and can inspect .error, and the DLQ can
        capture it.
        """
        try:
            # A streaming agent must still work over message/send — awaiting an
            # async generator raises TypeError, so drain it and fold the chunks.
            if streaming_callable(self._agent_instance) is not None:
                output = await _drain_stream(self._agent_instance, task)
            else:
                output = await self._agent_instance.run(task)
        except Exception as exc:  # noqa: BLE001 - agent code is untrusted
            logger.exception(
                "Agent '%s' raised while running task %s", self._card.name, task.id
            )
            failed = await self.tasks.fail(task.id, f"{type(exc).__name__}: {exc}")
            await self._notify(failed, "task_failed")
            self._publish_outcome(failed)
            return failed

        finished = await self._finish(task, output)
        self._publish_outcome(finished, output)
        return finished

    # ── Operator actions (dashboard) ──────────────────────────────────────────

    async def retry_task(self, task_id: str) -> Task:
        """
        Run a new task with the same first message, skill and context as an
        existing one, in the background. Returns the new task immediately.

        The original task is left as it is. A multi-turn task is retried from
        its first message only. The new task keeps the original's owner, so
        the caller that created it can still see the retry.

        Raises:
            TaskNotFoundError: Unknown task.
            ValueError:        The task has no message to retry with.
        """
        original = await self.tasks.get(task_id)
        first = next((m for m in original.history if m.role == "user"), None)
        if first is None:
            raise ValueError(f"Task '{task_id}' has no user message to retry.")

        create_kwargs: dict[str, Any] = {
            "initial_message": first,
            "skill_id": original.skill_id,
            "context_id": original.context_id,
        }
        if original.owner is not None:
            create_kwargs["owner"] = original.owner
        task = await self.tasks.create(**create_kwargs)
        task = await self.tasks.start(task.id)
        logger.info("Task %s retried as %s", task_id, task.id)

        async def run() -> None:
            try:
                await self._execute(task)
            except Exception:  # noqa: BLE001 - detached, must never escape
                logger.exception("Retried task %s crashed", task.id)

        job = asyncio.create_task(run())
        self._background.add(job)
        job.add_done_callback(self._background.discard)
        return task

    async def cancel_task(self, task_id: str) -> Task:
        """
        Cancel a task as an operator (no ownership check) and notify its
        webhook, exactly as tasks/cancel does.

        Raises:
            TaskNotFoundError:   Unknown task.
            TaskAlreadyDoneError: The task already finished.
        """
        task = await self.tasks.cancel(task_id)
        await self._notify(task, "task_cancelled")
        return task

    def _publish_outcome(self, task: Task, output: Any = None) -> None:
        """
        Tell GET /stream followers how a message/send run ended.

        message/send produces no chunks of its own, so followers get the
        finished artifacts, the prompt if the task paused, then the status.
        """
        if self._watchers.count() == 0:
            return
        for index, artifact in enumerate(task.artifacts):
            for part in artifact.parts:
                self._watchers.publish(task.id, _chunk_event(part, task.id, index))
        if isinstance(output, NeedsInput):
            self._watchers.publish(
                task.id,
                SSEFormatter.event(
                    StreamEventType.MESSAGE,
                    {"taskId": task.id, "content": output.as_message().text()},
                ),
            )
        self._watchers.publish(
            task.id, SSEFormatter.task_status(_state_value(task.state), task.id)
        )
        self._watchers.publish(task.id, SSEFormatter.done(), terminal=True)

    async def _rpc_stream(
        self, rpc_id: Any, params: dict[str, Any], owner: str | None = None
    ) -> Response:
        """
        message/stream — send a message and stream the result back as SSE.

        Returns a text/event-stream instead of a JSON-RPC envelope. The event
        sequence is:

            task_created     the Task, so the caller learns its id immediately
            artifact_chunk   once per chunk the agent yields
            task_status      the terminal state
            done             stream closed normally

        A non-streaming agent is still served here: it runs to completion and
        its whole output is emitted as a single chunk, so callers can use one
        code path regardless of how the agent is written.

        Everything that can be rejected is rejected BEFORE the stream opens —
        once SSE starts, the status line is already sent and an HTTP error can
        no longer be signalled. Failures after that point arrive as a terminal
        'error' event.
        """
        raw_message = params.get("message")
        if raw_message is None:
            return _rpc_error(rpc_id, ERR_INVALID_PARAMS, "Missing 'message' param.")

        try:
            message = self.security.validate_message(raw_message)
        except Exception as exc:
            status = http_status_for(exc)
            if status == 500:
                return _rpc_error(rpc_id, ERR_INVALID_PARAMS, f"Invalid message: {exc}")
            return self._security_refusal(exc)

        task, error, resumed = await self._begin_task(
            message, {**params, "__rpc_id": rpc_id}, owner=owner
        )
        if error is not None:
            return error
        assert task is not None

        if resumed:
            return _rpc_result(rpc_id, self._task_out(task))

        return StreamingResponse(
            self._stream_task(task),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                # Stops nginx buffering the stream into one lump.
                "X-Accel-Buffering": "no",
            },
        )

    async def _stream_task(self, task: Task) -> AsyncIterator[str]:
        """
        Run the agent and yield SSE lines, copying each one to anyone following
        this task through GET /stream.
        """
        try:
            async for line in self._run_stream(task):
                self._watchers.publish(task.id, line, _is_terminal_line(line))
                yield line
        finally:
            # A client that disconnects mid-run never sees the terminal line,
            # so release the backlog here too.
            self._watchers.end(task.id)

    async def _run_stream(self, task: Task) -> AsyncIterator[str]:
        """Run the agent and yield SSE lines for each stage of the task."""
        yield SSEFormatter.event(StreamEventType.TASK_CREATED, self._task_out(task))

        gen = streaming_callable(self._agent_instance)
        chunks: list[Any] = []

        try:
            if gen is not None:
                index = 0
                async for chunk in gen(task):
                    # A NeedsInput yielded mid-stream pauses the task; the
                    # chunks before it stand, and nothing after it is consumed.
                    if isinstance(chunk, NeedsInput):
                        output = chunk
                        break
                    chunks.append(chunk)
                    for piece in _expand_output(chunk):
                        yield _chunk_event(piece, task.id, index)
                        index += 1
                else:
                    output = _join_chunks(chunks)
            else:
                # Non-streaming agent: one chunk carrying the whole output.
                output = await self._agent_instance.run(task)
                if output is not None and not isinstance(output, NeedsInput):
                    for index, piece in enumerate(_expand_output(output)):
                        yield _chunk_event(piece, task.id, index)

        except Exception as exc:  # noqa: BLE001 - agent code is untrusted
            logger.exception(
                "Agent '%s' raised while streaming task %s", self._card.name, task.id
            )
            reason = f"{type(exc).__name__}: {exc}"
            try:
                await self._notify(
                    await self.tasks.fail(task.id, reason), "task_failed"
                )
            except Exception:  # pragma: no cover - store already unhappy
                logger.exception("Could not mark task %s failed", task.id)
            yield SSEFormatter.error(reason)
            return

        try:
            finished = await self._finish(task, output)
        except Exception as exc:  # noqa: BLE001 - store boundary
            logger.exception("Could not finalise task %s", task.id)
            yield SSEFormatter.error(f"{type(exc).__name__}: {exc}")
            return

        # A paused task ends the stream too, but with the prompt attached so
        # the caller knows what to answer and against which id.
        if isinstance(output, NeedsInput):
            yield SSEFormatter.event(
                StreamEventType.MESSAGE,
                {"taskId": finished.id, "content": output.as_message().text()},
            )

        yield SSEFormatter.task_status(_state_value(finished.state), finished.id)
        yield SSEFormatter.done()

    async def _handle_stream_get(self, request: Request) -> Response:
        """
        GET /stream?taskId=... — observe a task as SSE.

        This is the endpoint SSEStreamer targets.

        A finished task, or one paused waiting for input, is reported and the
        stream closes. A task that is still RUNNING — being served by another
        request's message/send or message/stream — is followed live: the
        follower gets its chunks and status as they happen, with keep-alive
        comments in between, until the run ends. Following is in-process only.
        """
        try:
            self.security.check_size(b"")
            identity = await self._authorize(request)
        except Exception as exc:
            return self._security_refusal(exc, request)
        owner = _owner_of(identity)

        task_id = request.query_params.get("taskId") or request.query_params.get("id")
        if not task_id:
            return JSONResponse(
                {"error": "Missing 'taskId' query parameter."}, status_code=400
            )

        # Subscribe BEFORE reading the snapshot, so an event published in
        # between is queued rather than lost.
        watcher, backlog = self._watchers.subscribe(task_id)
        found = await self._get_owned(task_id, owner)
        if found is None:
            self._watchers.unsubscribe(task_id, watcher)
            return JSONResponse(
                {"error": f"Task not found: {task_id}"}, status_code=404
            )
        task = found

        running = task.state in (TaskState.SUBMITTED, TaskState.WORKING)

        async def emit() -> AsyncIterator[str]:
            try:
                if running and backlog:
                    # Joined mid-run: replay what the run has emitted so far,
                    # which starts with its own task_created.
                    for line in backlog:
                        yield line
                else:
                    yield SSEFormatter.event(
                        StreamEventType.TASK_CREATED, self._task_out(task)
                    )
                    for index, artifact in enumerate(task.artifacts):
                        for part in artifact.parts:
                            yield _chunk_event(part, task.id, index)

                if not running:
                    yield SSEFormatter.task_status(_state_value(task.state), task.id)
                    yield SSEFormatter.done()
                    return

                while True:
                    if watcher.overflowed and watcher.queue.empty():
                        yield SSEFormatter.error(
                            "Follower fell too far behind and was disconnected."
                        )
                        return
                    try:
                        line, terminal = await asyncio.wait_for(
                            watcher.queue.get(), timeout=self._stream_heartbeat
                        )
                    except TimeoutError:
                        yield SSEFormatter.heartbeat()
                        continue
                    # Joined before the run emitted its first line: the store
                    # snapshot above already stood in for task_created.
                    if not backlog and _CREATED_MARKER in line:
                        continue
                    yield line
                    if terminal:
                        return
            finally:
                self._watchers.unsubscribe(task_id, watcher)

        return StreamingResponse(
            emit(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def _get_owned(self, task_id: str, owner: str | None) -> Task | None:
        """
        The task, or None if it does not exist OR the caller may not see it.

        Both cases look identical to the caller, so probing ids cannot tell a
        task that exists but belongs to someone else from one that does not.
        """
        try:
            task = await self.tasks.get(task_id)
        except TaskNotFoundError:
            return None
        if not _may_access(task, owner):
            logger.warning(
                "A2AServer '%s': refused access to task %s by a caller that "
                "does not own it",
                self._card.name,
                task_id,
            )
            if self.event_hub is not None:
                self.event_hub.record_security(
                    "ownership_denied",
                    f"access to task {task_id} refused: caller does not own it",
                    caller=owner,
                )
            return None
        return task

    async def _rpc_get(
        self, rpc_id: Any, params: dict[str, Any], owner: str | None = None
    ) -> Response:
        """tasks/get — look up a task by id."""
        task_id = params.get("taskId") or params.get("id")
        if not isinstance(task_id, str):
            return _rpc_error(rpc_id, ERR_INVALID_PARAMS, "Missing 'taskId' param.")
        task = await self._get_owned(task_id, owner)
        if task is None:
            return _rpc_error(rpc_id, ERR_TASK_NOT_FOUND, f"Task not found: {task_id}")
        return _rpc_result(rpc_id, self._task_out(task))

    async def _rpc_cancel(
        self, rpc_id: Any, params: dict[str, Any], owner: str | None = None
    ) -> Response:
        """tasks/cancel — move a task to CANCELLED."""
        task_id = params.get("taskId") or params.get("id")
        if not isinstance(task_id, str):
            return _rpc_error(rpc_id, ERR_INVALID_PARAMS, "Missing 'taskId' param.")
        if await self._get_owned(task_id, owner) is None:
            return _rpc_error(rpc_id, ERR_TASK_NOT_FOUND, f"Task not found: {task_id}")
        try:
            task = await self.tasks.cancel(task_id)
        except TaskNotFoundError:
            return _rpc_error(rpc_id, ERR_TASK_NOT_FOUND, f"Task not found: {task_id}")
        except TaskAlreadyDoneError as exc:
            # Already terminal — report the real state rather than inventing
            # a cancelled task the caller would then act on.
            return _rpc_error(rpc_id, ERR_INVALID_REQUEST, str(exc))
        await self._notify(task, "task_cancelled")
        return _rpc_result(rpc_id, self._task_out(task))

    # ── Result handling ───────────────────────────────────────────────────────

    async def _finish(self, task: Task, output: Any) -> Task:
        """
        Turn whatever run() returned into a completed Task.

        Accepted return values:
            NeedsInput    — pauses the task at INPUT_REQUIRED, prompt appended
            None          — completed with no artifact
            str           — one text Artifact
            Artifact      — used as-is
            Message       — recorded as the agent's reply
            AdapterResult — .error fails the task, else .to_artifact()
            dict / list   — one JSON Artifact
            anything else — str()-ified into a text Artifact
        """
        # The task watchdog can fail a task while run() is still going. The
        # timeout has already been recorded and notified, so report that rather
        # than erroring on an illegal transition out of a terminal state.
        current = await self.tasks.get(task.id)
        if current.is_done():
            logger.warning(
                "Task %s finished as %s before the agent returned; discarding "
                "the late result.",
                task.id,
                _state_value(current.state),
            )
            return current

        # NeedsInput is a pause, not a result: the task stays open so the
        # caller can answer against the same id.
        if isinstance(output, NeedsInput):
            paused = await self.tasks.request_input(task.id, output.as_message())
            await self._notify(paused, "task_input_required")
            return paused

        artifact, reply, error = _interpret_output(output)

        if error is not None:
            failed = await self.tasks.fail(task.id, error)
            await self._notify(failed, "task_failed")
            return failed

        completed = await self.tasks.complete(
            task.id,
            artifact=artifact,
            reply_message=reply,
        )
        await self._notify(completed, "task_completed")
        return completed

    # ── Security refusals ─────────────────────────────────────────────────────

    def _security_refusal(
        self, exc: Exception, request: Request | None = None
    ) -> Response:
        """
        Turn a security failure into an HTTP response.

        Transport-level refusals carry a real status code and a bare JSON body
        — deliberately not a JSON-RPC envelope, because the request never
        reached dispatch. The reason is included; the credential never is.
        """
        status = http_status_for(exc)
        if status == 500:
            logger.exception("A2AServer: unexpected error in security chain")
            return _rpc_error(None, ERR_INTERNAL, "Internal error", status_code=500)

        logger.warning(
            "A2AServer '%s' refused a request: HTTP %d — %s",
            self._card.name,
            status,
            exc,
        )
        if self.event_hub is not None:
            caller = client = None
            if request is not None:
                caller = request.headers.get(self.security.caller_header)
                client = request.client.host if request.client else None
            self.event_hub.record_security(
                _SECURITY_KIND.get(status, "bad_request"),
                str(exc),
                status=status,
                caller=caller[:300] if caller else None,
                client=client,
            )
        headers: dict[str, str] = {}
        retry_after = getattr(exc, "retry_after", None)
        if status == 429 and isinstance(retry_after, (int, float)):
            headers["Retry-After"] = str(max(1, int(retry_after + 0.5)))

        return JSONResponse(
            {"error": type(exc).__name__, "detail": str(exc)},
            status_code=status,
            headers=headers,
        )


# ── Module helpers ────────────────────────────────────────────────────────────


def _task_dict(task: Task) -> dict[str, Any]:
    """Serialise a Task for the wire, JSON-safe. 'owner' stays server-side."""
    return task.model_dump(mode="json", exclude={"owner"})


def _accepts_kwarg(func: Any, name: str) -> bool:
    """True if func takes keyword argument name (or **kwargs)."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _owner_of(identity: Any) -> str | None:
    """
    The identity a task created by this caller is bound to.

    Only a VERIFIED caller can own a task. With no auth, or one shared key,
    callers are indistinguishable, so tasks stay open to anyone who holds the
    id — exactly as before; binding them to a self-asserted header would add
    nothing but the illusion of isolation.
    """
    # A custom authorize() may return something else (or None): unverified.
    if not isinstance(identity, CallerIdentity):
        return None
    if identity.verified and identity.url:
        return identity.url
    return None


def _may_access(task: Task, owner: str | None) -> bool:
    """An unowned task is open; an owned one only to its owner."""
    return task.owner is None or task.owner == owner


def _push_dict(config: PushNotificationConfig | None) -> dict[str, Any] | None:
    """
    Serialise a push config for a response, or None when none is registered.

    The token is a shared secret the caller supplied; it is reported as present
    or absent but never echoed back, so reading a config cannot be used to
    recover one set by someone else.
    """
    if config is None:
        return None
    return {"url": config.url, "hasToken": config.token is not None}


def _is_loopback(host: str) -> bool:
    """True if a bind address is only reachable from this machine."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _state_value(state: Any) -> str:
    """Return a task state as its wire string, whether enum or already str."""
    return state.value if isinstance(state, TaskState) else str(state)


# File bytes larger than this are left out of a streamed chunk (the whole
# file is in the finished task's artifact): an SSE line holds the event, and
# clients cap lines at 1 MiB by default.
_MAX_STREAMED_FILE_BYTES = 512 * 1024


def _body_cap(explicit: int | None, security: SecurityMiddleware) -> int:
    """
    The request-body limit. By default it grows to fit one file at the
    configured per-file limit (base64 adds a third, plus room for the rest
    of the request), so raising [files] max_file_bytes alone is enough.
    """
    limits = getattr(security, "file_limits", None)
    max_file = int(getattr(limits, "max_file_bytes", 0) or 0)
    needed = -(-max_file // 3) * 4 + 1024 * 1024 if max_file else 0
    cap = explicit if explicit is not None else max(DEFAULT_MAX_BODY_BYTES, needed)
    validator = getattr(security, "validator", None)
    effective = min(cap, validator.max_bytes) if validator is not None else cap
    if needed and effective < needed:
        logger.warning(
            "Inline files up to %s bytes need request bodies of about %s bytes, "
            "but the limit is %s bytes (max_body_bytes or the payload "
            "validator's max_bytes); raise it or such files are refused.",
            f"{max_file:,}",
            f"{needed:,}",
            f"{effective:,}",
        )
    return cap


def _as_part(item: Any) -> Part:
    """One element of an agent's output as a Part."""
    if isinstance(item, Part):
        return item
    if isinstance(item, FileContent):
        return Part.from_file(item)
    if isinstance(item, bytes | bytearray):
        return Part.from_file(FileContent.from_bytes(bytes(item)))
    if isinstance(item, str):
        return Part(type=PartType.TEXT, content=item)
    if isinstance(item, dict | list):
        return Part(type=PartType.JSON, content=item)
    return Part(type=PartType.TEXT, content=str(item))


def _chunk_event(chunk: Any, task_id: str, index: int) -> str:
    """
    One artifact_chunk SSE event, typed by `kind` (2.2).

    `content` stays a string, as 2.1 clients read it: the text, the JSON of
    a data chunk, a file's URI, or an inline file's base64 (up to
    _MAX_STREAMED_FILE_BYTES; above it, the file's name). Data chunks add
    `data`; file chunks add `file`, the metadata, without the bytes, which
    are sent once, in `content`, as in a serialised Part.
    """
    if isinstance(chunk, FileContent | bytes | bytearray) or (
        isinstance(chunk, Part) and chunk.type == PartType.FILE
    ):
        part = _as_part(chunk)
        file = part.file
        if file is None:  # a 2.1 file part with an opaque content string
            return SSEFormatter.artifact_chunk(
                _chunk_text(part.content), task_id, index=index, kind="file"
            )
        info = file.model_dump(mode="json", exclude_none=True)
        info.pop("bytes", None)
        too_big = file.bytes is not None and (file.size or 0) > _MAX_STREAMED_FILE_BYTES
        if file.bytes is not None:
            info["inline"] = True
        if too_big:
            info["bytes_omitted"] = True
        # `content` is what 2.1 clients read: the URI, or the base64 as 2.1
        # sent it (when it fits), else the name.
        if file.uri is not None:
            label = file.uri
        elif not too_big and file.bytes is not None:
            label = file.bytes
        else:
            label = file.name or "file"
        return SSEFormatter.artifact_chunk(
            label, task_id, index=index, kind="file", extra={"file": info}
        )
    if isinstance(chunk, Part):
        if chunk.type == PartType.JSON:
            chunk = chunk.content
        else:
            return SSEFormatter.artifact_chunk(
                _chunk_text(chunk.content), task_id, index=index
            )
    if isinstance(chunk, dict | list):
        return SSEFormatter.artifact_chunk(
            _chunk_text(chunk), task_id, index=index, kind="data", extra={"data": chunk}
        )
    return SSEFormatter.artifact_chunk(_chunk_text(chunk), task_id, index=index)


def _chunk_text(chunk: Any) -> str:
    """
    Render one streamed chunk as text for an artifact_chunk event.

    Strings pass through untouched. Anything else is JSON-encoded when it can
    be, so structured chunks stay machine-readable on the wire rather than
    arriving as a Python repr.
    """
    if isinstance(chunk, str):
        return chunk
    if isinstance(chunk, (dict, list, int, float, bool)) or chunk is None:
        try:
            return json.dumps(chunk)
        except (TypeError, ValueError):
            return str(chunk)
    if isinstance(chunk, Artifact):
        return " ".join(str(p.content) for p in chunk.parts)
    if isinstance(chunk, Message):
        return chunk.text()
    return str(chunk)


def _split_url(url: str) -> tuple[str | None, int | None]:
    """Extract (host, port) from a URL, tolerating a missing port."""
    from urllib.parse import urlparse

    try:
        parsed = urlparse(url)
        return parsed.hostname, parsed.port
    except ValueError:
        return None, None


def _interpret_output(
    output: Any,
) -> tuple[Artifact | None, Message | None, str | None]:
    """
    Normalise an agent's return value into (artifact, reply_message, error).

    Kept as a free function so the mapping can be tested without a server.
    """
    if output is None:
        return None, None, None

    if isinstance(output, Artifact):
        return output, None, None

    if isinstance(output, Message):
        return None, output, None

    # AdapterResult, duck-typed so importing the adapters package stays optional.
    if hasattr(output, "to_artifact") and hasattr(output, "error"):
        if output.error:
            return None, None, str(output.error)
        return output.to_artifact(), None, None

    if isinstance(output, str):
        return (
            Artifact(name="result", parts=[Part(type=PartType.TEXT, content=output)]),
            None,
            None,
        )

    # 2.2: files, and lists that mix text, data and files.
    if isinstance(output, FileContent | bytes | bytearray | Part):
        return Artifact(name="result", parts=[_as_part(output)]), None, None

    if isinstance(output, list | tuple) and any(_is_file_item(i) for i in output):
        parts = [_as_part(item) for item in output if item is not None]
        if parts:
            return Artifact(name="result", parts=parts), None, None

    if isinstance(output, (dict, list)):
        return (
            Artifact(name="result", parts=[Part(type=PartType.JSON, content=output)]),
            None,
            None,
        )

    return (
        Artifact(name="result", parts=[Part(type=PartType.TEXT, content=str(output))]),
        None,
        None,
    )


__all__ = [
    "A2AServer",
    "A2AServerError",
    "InvalidAgentError",
    "AGENT_CARD_PATH",
    "TaskState",
]
