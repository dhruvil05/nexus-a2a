# Changelog

All notable changes to **nexus-a2a** are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [2.2.0] — Files — 2026-12-18

Files and structured data become first-class message content, and the
dashboard becomes easier to turn on. Code that worked in 2.1 keeps working.
The one exception is that inbound file parts are now size-limited (see
Changed).

### Added — files

- **`FileContent`** (and the `File` shorthand): a file as inline base64 or a
  URI, never both, with name, MIME type and size. Names are sanitised, and
  sizes are computed, not trusted.
- **Helpers:** `Message.with_file()` (bytes, a path or a `FileContent`),
  `with_file_uri()`, `with_data()`, `Message.user_data()`, and `files()` /
  `data()` on `Message` and `Artifact`. `FileContent.read_bytes()` is
  size-checked before decoding.
- **Return values:** an agent may return a `File`, `bytes`, or a list mixing
  text, dicts and files. Each becomes a multi-part artifact. Lists without
  files keep their 2.1 meaning (one JSON part).
- **Inbound limits:** `FileLimits` (10 files per message, 5 MiB per inline
  file; optional MIME allow-list, signature check and scanner hook). Applied
  to every message by `SecurityMiddleware`, and configured with `[files]` in
  `nexus.toml`.
- **Safe fetching:** `fetch_uri()` / `FileContent.fetch()` under
  `FetchPolicy`, reusing the webhook address policy: https only, public
  addresses only and pinned, no redirects, no compressed bodies, a byte cap
  and a deadline.
- **Typed streaming:** `artifact_chunk` events carry `kind`, plus `data` or
  `file`. `content` stays a string for 2.1 clients (an inline file's base64
  is sent once, there). Streamed files over 512 KiB omit their bytes. A
  non-streaming agent's list output streams as one chunk per part, and text
  tokens streamed before a file join into one text part.
- **A2A part shape:**
  - Both shapes are read everywhere.
  - Writing is chosen with `A2AServer(wire_format=...)`, `[agent] wire_format`,
    or `A2AHttpClient(wire_format="nexus" | "a2a" | "auto")`. It applies to
    message parts; `artifact_chunk` events and webhook payloads keep nexus's
    shape. `"auto"` reads the card once (one attempt, outside the circuit
    breaker) and asks again after a failed read.
  - The agent card advertises `capabilities.files` and `capabilities.wireFormat`.
- **Dashboard:**
  - File parts show name, type and size, and never their bytes in the task
    view. URIs are redacted to their host.
  - With `show_content = true`, `GET /ui/api/tasks/{id}/files/{loc}` serves
    inline files: PNG/JPEG/GIF/WebP previews up to 2 MiB, and everything else
    (SVG included) as an `application/octet-stream` attachment. Both carry a
    sandbox CSP and nosniff.
- **Adapters:** the input text lists attached files (metadata only). The
  Google ADK adapter passes inline files as native parts. It forwards file
  URIs only with `forward_file_uris=True` and a matching
  `allowed_uri_prefixes` entry, because Google fetches `gs://` and Files API
  URIs with the operator's credentials.

### Changed

- **Inbound file parts are checked.** A message with more than 10 file parts,
  or an inline file over 5 MiB, is refused with HTTP 400. A 2.1 file part
  whose `content` held base64 over 5 MiB now needs `[files] max_file_bytes`
  raised. The request-size limit grows with it unless `max_body_bytes` is
  set explicitly.
- **File parts serialise a `file` object** next to the 2.1 `content` /
  `mime_type` fields. Inline bytes are sent once, inside `content`. Text and
  JSON parts are unchanged on the wire.
- **File parts whose `content` is neither a URI nor base64 are refused**
  (HTTP 400) on inbound messages: their size and type could not be checked.
  Line-wrapped base64 from 2.1 senders is accepted and checked like any
  other file. Other strings are never rewritten.
- **A part's `mime_type` and its file's `mime_type` must agree.** File URIs are
  capped at 8,192 characters, MIME types at 255, names at 1,024. Control
  characters are refused in URIs and MIME types. Invisible format characters
  (such as right-to-left overrides) are stripped from names.
- **MIME types guessed from file names** use Python's built-in table only, so
  they are the same on every platform (the Windows registry is not consulted).

### Security

An independent review of the file feature before release confirmed these
issues, each with a working exploit, and all are fixed:

- the ADK adapter forwarding caller URIs to Gemini;
- loosely encoded 2.1 file parts skipping every `FileLimits` check, including
  the scanner hook;
- part and file MIME types disagreeing;
- unbounded URI and MIME type lengths, a CPU and log-size cost;
- invalid A2A output for opaque parts;
- right-to-left overrides in names;
- base64 with a trailing newline;
- malformed URIs raising the wrong error.

Each has a regression test in `tests/test_files.py`.

### Added — dashboard setup

- **`[dashboard] enabled = true` is enough on its own.**
  - Without `[ops] port`, the ops server starts on `127.0.0.1:9100`.
  - Without an admin token (`[ops] admin_token` or `NEXUS_ADMIN_TOKEN`), one
    is generated at startup and shown once in the terminal. It is never
    written to the logs or put in a URL.
  - Configs that already set `[ops]` keep their values.
- **`nexus run` prints the dashboard address,** and the login token when it
  was generated for that run.
- **`A2AServer(MyAgent, dashboard=True)`** starts the dashboard alongside the
  agent, with no manual wiring. It takes a `DashboardConfig`, plus
  `dashboard_port=` and `admin_token=`.
- **`nexus dashboard`** finds the default port when only
  `[dashboard] enabled` is set. It no longer falls back to the agent's own
  URL, where no dashboard is served.
- A dashboard screenshot in the README.

### Changed — dashboard design

- **Redesigned dashboard UI.**
  - A sidebar layout on desktop; on phones and tablets it becomes a compact
    top bar with scrolling navigation.
  - One design system for colour, type, spacing, radius and motion, used by
    every page and component.
  - **Light and dark themes** with a switcher (System / Light / Dark). The
    choice is remembered in the browser and applied before the first paint,
    and "System" follows the OS setting live.
  - No features changed. Everything still loads from the dashboard itself,
    under the same strict Content-Security-Policy: no web fonts, no inline
    scripts or styles. `prefers-reduced-motion` is respected.
- **Dashboard details.** Downloads keep non-ASCII file names
  (`filename*=UTF-8''…`). Static files are served with fixed content types,
  so a Windows registry that maps `.js` to `text/plain` cannot block the
  scripts. The live-status text stays available to screen readers on phones.
- **Python 3.13** is supported and tested in CI.

## [2.1.1] — 2026-11-14

Fixes for problems found by building a multi-agent app on nexus-a2a. Code
that worked in 2.1 keeps working, except `max_retries = 0`, which never sent
a request (see Changed).

### Added

- **`AgentRefusedError`**, raised by `A2AHttpClient` when an agent answers
  401, 403, 413 or 429 (credentials refused, trust rule denied, body too
  large, rate limited). It carries `status_code`, the server's `detail`, and
  `retry_after` from a 429's `Retry-After`. It subclasses
  `AgentUnreachableError`, which these responses raised before, so existing
  `except` clauses still catch it; the message now says "refused the request"
  instead of "is unreachable". Covers `send_message`, `get_task`,
  `cancel_task`, the push-config calls and `stream_message`. Other 4xx
  responses still raise a plain `AgentUnreachableError`.
- **`SqliteTaskStore`** (`nexus_a2a.storage.sqlite_store`, exported from
  `nexus_a2a`): a task store that survives restarts with no server, for local
  development and single-machine agents. Standard library only, no extra to
  install. Same table layout and query methods as `PostgresTaskStore`
  (`list_by_state`, `list_by_context`, `count`, `count_by_state`,
  `delete_older_than`, `clear`). Also available as
  `[storage] backend = "sqlite"` with `url` set to the database file.
- `py.typed` marker and the `Typing :: Typed` classifier. Type checkers now
  use nexus-a2a's annotations instead of reporting `import-untyped` and
  treating every name as `Any`.

### Changed

- `RetryConfig(max_retries=...)` must be an int of at least 1; anything else
  raises `ValueError` (or `TypeError` for a non-int). The value counts
  attempts including the first, so `0` used to send no request and then
  raise `AgentUnreachableError("... unreachable: unknown")`. Use
  `max_retries=1` for a single attempt with no retries.
  `[reliability] max_retries = 0` in `nexus.toml` is now a `ConfigError`
  for the same reason.

### Fixed

- README: the "Auth fails closed" example used
  `AuthManager(allow_unregistered=True)`, which raises `TypeError` since 2.0.
  It now shows `AuthManager(default=AgentCredentialConfig(scheme=AuthScheme.NONE))`,
  and the "Upgrading to 2.0" list names the replacement.

## [2.1.0] — Dashboard — 2026-11-12

A browser dashboard for a running agent. Nothing that worked in 2.0 changes:
the dashboard is off unless you enable it.

### Added

- **Dashboard** at `<ops server>/ui`, enabled with `[dashboard] enabled = true`
  (needs `[ops] port` and `admin_token`), or `NEXUS_DASHBOARD=1`.
  - Pages:
    - Overview: live counts, error rate, p50/p95 latency, throughput, DLQ,
      security events, webhooks.
    - Agents: this agent's card and registered peers with their health.
    - Tasks: a live list plus per-task detail (timeline, trace, messages),
      with Cancel and Retry.
    - Issues: failed tasks, DLQ replay, security events, webhook failures.
    - Logs: a live, filterable tail.
  - Login with the ops admin token. The token is exchanged for an HttpOnly,
    SameSite=Strict session cookie, and login attempts are throttled.
  - Every action requires a CSRF token and a same-origin request, and is
    logged.
  - Loopback-only by default, with a Host-header check against DNS
    rebinding (`allowed_hosts` for remote use). The ops server ignores
    `X-Forwarded-For`.
  - Message content, including error text and log lines that quote it, is
    hidden unless `show_content = true`. Strict CSP, and no external assets.
  - Hardened before release by an independent review. Covered: static files
    served only by exact name (a Windows `D:` name could read local files),
    throttling and recording of wrong `X-Admin-Token` values, live streams
    ending at logout, failed-only login throttling, and de-duplicated,
    capped DLQ replay.
  - Single process: with replicas, each serves its own view.
- **`nexus dashboard`** opens it. **`nexus dev --dashboard`** gives every dev
  agent a dashboard and prints a one-time login token.
- `nexus_a2a.dashboard`: `Dashboard`, `DashboardConfig`, `EventHub`,
  `RingLogHandler`, and `AgentServer(dashboard=...)`. The JSON API is
  documented in `nexus_a2a/dashboard/API.md`.
- `TaskManager.add_listener()` / `remove_listener()` observe every lifecycle
  change (created, started, input_required, resumed, completed, failed,
  cancelled, timed_out) without polling the store.
- `A2AServer.retry_task()` and `A2AServer.cancel_task()` let an operator
  retry or cancel a task. `A2AServer.event_hub` reports security and webhook
  events.
- `AgentRegistry.entries()`.

## [2.0.0] — Security release — 2026-11-10

A security-focused major release. It fixes the findings of a full security
audit and makes the four 1.9 warnings errors, as announced. See
**MIGRATING.md** ("1.9 → 2.0") before upgrading.

### Fixed — security

- **Webhook SSRF via DNS rebinding.** Webhook URLs were checked once, when they
  were registered, and resolved again by httpx at delivery. A hostname that
  resolved to a public address at registration and to `169.254.169.254` or
  `127.0.0.1` at delivery got the task posted to an internal address.
  `WebhookDispatcher` now re-resolves on every attempt, requires every
  resolved address to be public, and connects to the address it checked. The
  original `Host` header and TLS SNI/certificate name are kept.
- **Webhook address policy missed `100.64.0.0/10`.** That range includes
  Alibaba Cloud's metadata service at `100.100.100.200`. Addresses are now
  accepted only when `is_global` is true; IPv4-mapped IPv6 is unwrapped first.
- **Webhook validation blocked the event loop.** Registration now resolves
  asynchronously with a timeout, using the new `resolve_webhook_url()`.
  Webhook URLs containing control characters or spaces are refused.
- **The rate limiter could be bypassed by changing a header.** Buckets were
  keyed on the self-asserted `X-Nexus-Caller` header, so a fresh value on
  every request bought a fresh bucket. Now:
  - A caller whose identity is verified gets its own bucket, keyed by its URL.
  - Everyone else is limited by client address (`ip:<addr>`), or the
    `client_ip_header=` value when the server sits behind a proxy.
  - Failed authentication attempts use up the address's bucket.
- **Trust rules relied on a header anyone can set.** With no auth, or a single
  shared key, any caller could claim an allowed URL. Trust is now evaluated
  only against a *verified* caller: one whose URL has its own registered
  credential, or that sends a JWT whose `sub` equals the URL. Other callers
  get `UnverifiedCallerError` (HTTP 403), or a warning in `trust_warn_only`
  mode.
- **Trust wildcards matched look-alike domains.** `fnmatch`'s `*` crossed `.`,
  `/` and `@`, so `http://internal-*` matched
  `http://internal-x.attacker.example`. A `*` now stays within one host label or
  path segment. A bare `*` still matches everything.
- **PyJWT floor raised to 2.15** to clear PYSEC-2026-4140..4152, -4183 and
  GHSA-pxh4-856f-4h89. The lockfile now pins 2.15.1.
- **Request bodies were read in full before the size check.** With no
  `PayloadValidator`, there was no limit at all. `A2AServer` now reads the
  body with a hard cap and refuses an oversized one with 413 as soon as it
  crosses the limit. The cap is `max_body_bytes=`, default 10 MiB; a smaller
  validator `max_bytes` wins.
- **Any caller holding a task id could act on that task.** This covered
  reading it, cancelling it, answering its prompt, redirecting its webhook,
  or following its stream. A task created by a *verified* caller is now
  bound to that caller, and anyone else gets "task not found". Tasks created
  without a verified identity (no auth, or one shared key) stay open, as
  before. The new `Task.owner` field is kept server-side and never sent on
  the wire or in webhooks.
- **Internal exception text reached clients.** It was returned in
  `Internal error: ...` responses and in `/ready` failure reasons, on both
  `A2AServer` and `AgentServer`. Responses are now generic; the details are
  logged.
- **Webhook delivery could be used to exhaust resources.**
  - The response body is no longer read.
  - Each attempt has one overall deadline (`timeout`), not a per-phase one.
  - Deliveries in flight are capped (`WebhookConfig.max_concurrent`, 100),
    and so is the queue behind them.
  - The delivery log is bounded (`max_log_entries`, 1000).
- **Webhook authenticity:**
  - The per-task `PushNotificationConfig.token` is now actually sent, as
    `X-A2A-Notification-Token`.
  - Deliveries carry `X-Nexus-Delivery-Id` and `X-Nexus-Timestamp`.
  - Deliveries carry a timestamped signature,
    `X-Nexus-Signature-256-Timestamped`. Verify it with the new
    `WebhookDispatcher.verify_timestamped_signature()`, which rejects replays
    outside a 5-minute window.
  - `X-Nexus-Signature-256` is unchanged, for existing receivers.
- **Webhook URLs (and any tokens in their query) were logged.** Logs and error
  messages now show them redacted (`nexus_a2a.security.redaction.redact_url`).
- **The public `/ready` and `/metrics` endpoints scanned the whole task
  store** on every request. `/ready` now does a keyed probe
  (`AbstractTaskStore.ping()`), and `/metrics` caches its counts for 5 s.
  The timeout watchdog queries by state (`list_by_state`) rather than loading
  every task.
- **New opt-in `TaskManager(input_timeout_sec=...)`** fails tasks left
  `SUBMITTED` or `INPUT_REQUIRED` longer than this, so abandoned
  conversations cannot pile up. It is off by default, so human-in-the-loop
  replies are unaffected.
- **Dependencies:**
  - New floors: `certifi>=2026.10.18`, `anyio>=4.14.2`,
    `cryptography>=50.0` (in the `jwks` and `all` extras), and pytest
    `>=9.0.3` (dev).
  - The `adk` extra now floors `urllib3`, `pyasn1`, `authlib`, `joserfc` and
    `opentelemetry-api` at their fixed versions, which moves the lockfile's
    `google-adk` to 2.14.0. The adapter's API usage is unchanged.
  - The security workflow now also audits `uv.lock` and runs on pull
    requests.

- **Caller identity and shared key material.** A registered credential proves
  the caller only when no other registration, and not the default, shares the
  same API key, HMAC secret, public key or JWKS URL. Shared material (for
  example one identity provider for every agent) proves identity only through
  a JWT whose `sub` equals the caller URL.
- **Rate limiting before signature checks.** An address that has used up its
  allowance is now refused before any signature check or JWKS lookup is done.
- **Webhook addresses:** `64:ff9b::/96` (NAT64) is judged by the IPv4 address
  it embeds, and deprecated `::a.b.c.d` addresses are refused.
- **Webhooks behind an egress proxy.** When an HTTP proxy applies
  (`HTTP(S)_PROXY`, `NO_PROXY`), delivery is not pinned to an IP, so TLS and
  the proxy's allow-lists still see the hostname. In that setup the proxy
  must enforce the egress policy.
- **Webhook URL paths are hidden in logs,** since Slack- and Discord-style
  hooks carry their secret in the path. Use
  `redact_url(url, keep_path=False)`.
- **JWKS:** during an outage, stale keys are served for at most `max_stale`
  seconds past their TTL (default 3600). A key the issuer has revoked cannot
  stay valid indefinitely.
- **mTLS:** `verify_peer_certificate()` now really parses the certificate and
  checks it against the CA bundle. Before, it returned made-up "valid" data.
- **The `nexus` CLI and `nexus verify` cap response bodies at 10 MiB.** They
  ask for uncompressed responses and refuse compressed ones, so a hostile
  agent cannot exhaust the CLI's memory with a huge or zip-bomb reply. See
  `nexus_a2a.transport.limits.capped_client`.
- **`verify_peer_certificate(..., intermediates=[...])`** follows chains of
  up to 4 intermediate CA certificates presented by the peer. Each must be in
  date and marked CA:TRUE, and the chain must end at the CA bundle.
- **mTLS client certificates can prove the caller's identity:**
  - Use `SecurityMiddleware(mtls=MutualTLSConfig(...))`.
  - The certificate's SAN must name the caller:
    `URI:<X-Nexus-Caller URL>` or `DNS:<caller host>`.
  - The certificate is read from the ASGI `tls` extension, or behind a
    TLS-terminating proxy from `client_cert_header=`, e.g. nginx's
    `$ssl_client_escaped_cert`.
  - A caller proven this way can own tasks and pass trust rules, like one
    with a per-caller key.
- **Admin token protection:** `nexus trace` / `nexus replay` refuse to send
  the admin token to a non-loopback URL that came from `nexus.toml` (https
  included), unless you pass `--agent` or set `NEXUS_OPS_URL`.

### Changed — breaking

- **The four 1.9 warnings are now errors**, as announced in 1.9:
  - An unsecured agent on a public address refuses to start (below).
  - `AuthManager(allow_unregistered=True)` raises `TypeError`. Use
    `default=AgentCredentialConfig(scheme=AuthScheme.NONE)` instead.
  - HS256 secrets shorter than 32 bytes raise `ValueError`, or `ConfigError`
    when the secret comes from `nexus.toml`.
  - Unknown `nexus.toml` keys raise `ConfigError`. The "did you mean" hint is
    kept.
- **An agent with no security now refuses to start on a public address.**
  `A2AServer.start()` raises `InsecureServerError`, replacing the 1.9
  `FutureWarning`. This applies to non-loopback binds with no auth, trust,
  rate limit or payload validation. Behind an authenticating gateway, set
  `allow_insecure=True` or `[security] allow_insecure = true`.
- **JWTs must carry `exp`.** Tokens without an expiry are rejected.
  `issue_jwt()` always sets one.
- **`A2AHttpClient` caps responses at 10 MiB and SSE lines at 1 MiB.** Raise
  them with `max_response_bytes=` and `max_sse_line=`.
- **Trust wildcards no longer cross `.`, `/` or `@`.** Use one `*` per label:
  `"http://10.0.*.*"` rather than `"http://10.0.*"`.
- **`verify_peer_certificate()` needs `cryptography`** (`pip install
  nexus-a2a[jwks]`), and fails closed without it. Intermediate CAs must be in
  the bundle.
- **Routing follows the registered URL** when an agent's `card.url` points to
  a different origin. To keep a separate card host and endpoint host, pass
  `AgentRegistry(trusted_card_origins=["https://api.example.com"])`, or add
  the origin to `network.registry.trusted_card_origins`. `"*"` restores the
  old behaviour.
- `trust_mode = "strict"` in `nexus.toml` now requires `auth_scheme = "jwt"`,
  and raises `ConfigError` otherwise. Callers must send a JWT whose `sub`
  equals their `X-Nexus-Caller` URL. A shared HS256 secret stops outsiders,
  but anyone holding it can mint any `sub`. Where peers must not be able to
  impersonate each other, use per-agent keys or JWKS.
- `set_limit(caller_url, ...)` now only applies to verified callers. To give
  an unauthenticated client a custom limit, use `set_limit("ip:<addr>", ...)`.
- `WebhookDispatcher` used on its own now enforces the address policy as well.
  Pass `WebhookConfig(allow_private_urls=True)` for local development.

---

## [1.9.0] — Configuration, tooling, and the road to 2.0 — Unreleased

This is the last minor release before 2.0. It makes `nexus.toml` do what it was
always documented to do, adds conformance and local-development tooling, and
fixes a set of bugs that shipped in earlier releases, several of them
security-relevant. No public signature changes. See **MIGRATING.md** for the
behaviour that did change and how to prepare for 2.0.

### Fixed — security

- **The `nexus.toml` auth secret was never checked.**
  `NexusConfig.build_auth_manager()` registered the secret under the literal
  URL `"*"`, which `AuthManager` looked up by exact match and so never matched a
  caller. Through 1.4 every caller was therefore let in **without a check**.
  From 1.5.0, when auth began failing closed, every caller was refused. The
  secret now applies to every caller that isn't registered individually, and
  `register_agent("*", ...)` works as documented.
- **Agent cards misrepresented their auth.** An agent secured through
  `SecurityMiddleware` published `"scheme": "none"` from the decorator default,
  so discovering clients were told no credentials were needed. The served card
  now advertises the scheme actually enforced, and the header name for API keys.
  It never includes the secret.
- **Prometheus label values were not escaped.** An `agent_url` containing a
  quote or newline corrupted `/metrics`, and a crafted one could inject whole
  metric lines. Values are now escaped per the exposition format.
- **Unknown `nexus.toml` keys were silently ignored,** so a typo such as
  `auth_schem` left an agent open without any sign. They now raise a
  `ConfigWarning` with a "did you mean" suggestion.

### Fixed — resource use

- **The default task store grew forever.** `InMemoryTaskStore` had no retention.
  The watchdog only moves timed-out tasks to `FAILED` and never deletes them,
  and `A2AServer` never deleted anything either, so a default server kept every
  task it handled, with full history, until it exited. Finished tasks are now
  evicted after `retention_sec` (default one hour, matching `RedisTaskStore`),
  and the oldest finished tasks go first beyond `max_tasks` (default 10,000).
  Running and paused tasks are **never** evicted.
- **A Redis or Postgres backend from `nexus.toml` was never connected.**
  `AgentNetwork.from_config()` built the store without calling `connect()`,
  so every operation raised "not connected". `nexus run` and the new
  `AgentRuntime` now connect stores before serving.

### Fixed — CLI

Each of these was invisible to the test suite, because the integration mock
emits unprefixed metric names and has no admin gating.

- **`nexus trace --agent` and `nexus replay` always got 403.** The admin
  endpoints have required a token since 1.5.0, and neither command sent one.
  Both now take `--admin-token`, `NEXUS_ADMIN_TOKEN` or `[ops].admin_token`,
  and turn a 403 into an actionable message.
- **`nexus trace <task_id>` never found anything.** Traces are keyed by trace id.
  A task id now resolves to the trace that produced it, locally and through
  `GET /traces/{id}`.
- **`nexus status` always showed 0 DLQ pending.** It read
  `nexus_dlq_pending`, but real servers emit `nexus_a2a_dlq_pending`. It now
  reads the real names, and shows `—` rather than `0` for values a server
  doesn't report.
- **`nexus inspect` always showed auth scheme `none`.** It read
  `authentication.schemes`, but the card field is `scheme`.
- **Any command could crash on a Windows console.** The status icons aren't in
  cp1252, so printing one — even inside a warning — raised
  `UnicodeEncodeError`. Output now replaces unencodable characters, and the icons
  fall back to ASCII where the console can't show them.

### Fixed — other

- **The watchdog could fail a task while `run()` was still going,** and the
  late result then raised on an illegal transition out of `FAILED`. The late
  result is now discarded with a warning, and the timeout stands.
- **`mypy --strict` passes with no errors** for the first time. The two
  long-standing errors in the Google ADK adapter are fixed.
- The README documented `nexus.toml` keys that nothing reads —
  `[security] mtls_*` and `[reliability] dlq_*` — and `mtls.py` documented a
  `MutualTLSConfig.from_config()` that doesn't exist. Both corrected. mTLS is
  configured through `NEXUS_MTLS_*` and `MutualTLSConfig.from_env()`.

### Added — `nexus.toml` drives the server

`nexus run` now applies every section of the file. Before 1.9.0 it read none of
them, so the CLI could only start an open, in-memory server.

- **`NexusConfig.build_runtime(agent)`** returns an **`AgentRuntime`**. That's
  the agent server, an optional ops server, the stores it needs connected and
  the task watchdog, all under one lifecycle. Startup runs resources, then the
  watchdog, then the agent, then ops, and shutdown runs in reverse. A failed
  start tears down whatever did start.
- **`NexusConfig.build_security(server_url)`** builds the `SecurityMiddleware`
  that `[security]` describes.
- New keys:
  - `[security]`: `rate_limit`, `rate_burst`, `max_payload_bytes`,
    `allow_insecure`
  - `[storage]`: `task_retention_sec`, `max_tasks`
  - `[push]` (new section): `signing_secret`, `allow_private_urls`,
    `max_retries`
  - `[ops]` (new section): `port`, `host`, `url`, `admin_token`. A non-zero
    `port` starts an `AgentServer` alongside the agent, sharing its task
    manager.
- New environment overrides: `NEXUS_RATE_LIMIT`, `NEXUS_PUSH_SECRET`,
  `NEXUS_ADMIN_TOKEN`, `NEXUS_OPS_PORT`, `NEXUS_OPS_URL`.
- **`trust_mode = "warn"`** is now implemented. Violations are logged and
  allowed, so you can see what `strict` would block before you enforce it.
  `strict` admits only the callers listed in `[network].agents`.
- With the Redis backend, the rate limiter, push targets and the DLQ are Redis
  too, so every replica enforces one shared limit and sees one queue.
- The agent class supplies `[agent].name` and `[agent].url` when the file omits
  them, so a `nexus.toml` holding only `[security]` is enough.

### Added — tooling

- **`nexus verify <url>`** checks any A2A agent, not only a nexus-a2a one,
  against the protocol and against its own card. It covers:
  - **card:** reachable, valid, self-consistent
  - **protocol:** JSON-RPC error codes
  - **task:** send, get and cancel round-trip
  - **stream:** checked when the card claims streaming
  - **push:** checked when the card claims push notifications, including an
    SSRF probe with a cloud-metadata webhook
  - **auth:** the scheme the card advertises is the one actually enforced

  Each check is PASS, WARN, FAIL or SKIP. The command exits 1 on any FAIL, or
  on any WARN with `--strict`, which suits CI. `--read-only` skips anything that
  makes the agent do work. When the agent requires credentials you didn't
  supply, the checks that need them are skipped rather than failed. The
  library entry point is `nexus_a2a.verify.verify_agent()`.
- **`nexus dev`** runs several agents in one process, from `--agent` flags,
  `[[dev.agents]]`, or both. Each agent binds loopback, and its card advertises
  its dev address whatever its own `url=` says. Dev agents are added to
  `[network].agents`, so `strict` trust lets them call each other, and their
  webhooks may target loopback. `--verify` checks each agent once it's up.

### Added — server

- **`GET /stream` follows a running task live.** A follower gets chunks and
  status as they happen, with keep-alive comments between them, until the run
  ends. A follower that joins mid-run is first sent everything already
  emitted, from a bounded backlog. A follower that falls more than 256 events
  behind is disconnected rather than buffered without limit. This works within
  one process only. Finished and paused tasks are still reported and closed.
- **`GET /metrics` on `A2AServer`** reports `nexus_a2a_tasks_active`,
  `nexus_a2a_tasks{state}`, `nexus_a2a_stream_watchers` and uptime — counts
  only, never task content. `AgentServer` also gained `nexus_a2a_tasks_active`.
- **`AuthManager(default=...)`**, `set_default()`, `has_default` and
  `advertised_config()`. A shared default credential still fails closed on a
  wrong secret. Callers checked against it need no `X-Nexus-Caller` header,
  because a self-asserted identity adds nothing to a shared-secret check.
  Per-caller credentials and trust rules still require one.
- `RedisDLQStore(client=...)`, matching the other Redis stores.
- `TraceStore.find_by_task_id()` and `resolve()`.
- `InMemoryTaskStore(retention_sec=, max_tasks=, clock=)` and `evict_expired()`.
- Exports: `AgentRuntime`, `ConfigWarning`.

### Deprecated — preparing for 2.0

Each of these becomes an error in 2.0. The full guide is in **MIGRATING.md**.

- `FutureWarning` when an `A2AServer` with no security binds a non-loopback
  address. Silence it deliberately with `allow_insecure=True` or
  `[security] allow_insecure = true`.
- `FutureWarning` for an HS256 `jwt_secret` shorter than 32 bytes, per
  RFC 7518 §3.2.
- `DeprecationWarning` for `AuthManager(allow_unregistered=True)`. Use
  `default=AgentCredentialConfig(scheme=AuthScheme.NONE)` instead.
- `ConfigWarning` for unknown `nexus.toml` keys.

Three changes previously planned for 2.0 have been dropped: security on by
default, `caller_url` required, and durable stores by default. MIGRATING.md
explains why.

### Changed

- Classifier `Development Status :: 3 - Alpha` → `4 - Beta`.
- `httpx2` added to the `dev` extra. `starlette.testclient` warns without it
  and is moving to require it. It's needed at test time only; the core install
  is unchanged at 20 packages with no known vulnerabilities.

### Tests

1,276 tests (up from 1,030). Total coverage is 90%, up from 82%. The CLI
modules, previously 17–44% covered, are now 61–100%; what remains uncovered is
mostly the serve-forever loops, exercised by subprocess checks instead.

---

## [1.8.0] — Production scale — 2026-09-14

1.7.0 finished the protocol. This release is about what happens when you run
more than one copy of it, and what survives a restart.

### Added — durable Dead Letter Queue
- **`AbstractDLQStore`, `InMemoryDLQStore`, `RedisDLQStore`** — the DLQ can now
  persist. `DeadLetterQueue(store=...)` writes entries through; `load()`
  rehydrates them at startup.
- `DLQEntry.to_storage_dict()` / `from_storage_dict()` — a full round trip
  including the failed Task. `to_dict()` stays the display summary and
  deliberately omits it.
- `DeadLetterQueue.is_durable`, `.store`, `.refresh()`, `.purge_replayed()`.
- `AgentNetwork(dlq_store=...)`.
- `tests/test_dlq_persistence.py` (38 tests).

**Why it mattered:** the DLQ lived in a process-local dict, so a crash or a
redeploy lost every failed task in it — the one piece of state you least want
to lose, because an entry exists precisely because work did NOT complete and
replaying it is the only way that work ever happens.

The local view is kept as a write-through cache because every read accessor is
synchronous (`count()`, `pending_entries()`, `summary()`) and AgentServer's
`/dlq` and `/metrics`, the CLI, and anything written against them depend on
that. Eviction removes from the store too, so `load()` cannot resurrect entries
the queue already dropped.

`clear_replayed()` is synchronous and therefore cannot reach an async store;
`purge_replayed()` is its durable counterpart. Both are documented as such.

### Added — distributed rate limiting
- **`RedisRateLimiter`** — one token bucket per agent in Redis, so a limit
  holds across replicas. A drop-in for `RateLimiter` anywhere one is accepted,
  including `SecurityMiddleware`.
- **`AbstractRateLimiter`** — the shared interface both implement, so the two
  are interchangeable. `SecurityMiddleware` now types against it.
- `is_distributed` on both, so a production check can assert it.
- `RedisRateLimiter(client=...)` to share an existing pool.
- `tests/test_redis_rate_limiter.py` (31 tests).

**Why it mattered:** `RateLimiter` keeps buckets in a process-local dict, so
three replicas configured for 10 req/s actually allowed 30. The limit scaled
with the deployment, silently, which is the opposite of what a limit is for.

Refill-and-consume runs as a **Lua script** so it is atomic: doing that
read-modify-write from Python races, and two replicas both seeing one token
left would both proceed. The script reads the clock from Redis (`TIME`) rather
than the caller, so a skewed replica cannot rewind a bucket and mint itself
tokens. Bucket keys carry a TTL covering a full refill, so idle agents expire
instead of accumulating and none is ever recreated full early.

Requires Redis 7+ (the script calls `TIME`).

### Fixed
- `rate_limiter.py` pointed readers at "RedisRateLimiter (Phase 5)", a class
  that had never been written. It now exists, and the note points at it.
- Three circuit-breaker tests used a 10ms recovery timeout with a 20ms sleep —
  a 10ms margin that scheduler jitter clears on a loaded machine. One failed
  intermittently in full-suite runs while passing in isolation. Widened to a
  100ms margin.

### Testing
`fakeredis[lua]` is a dev dependency, so the Lua script is executed in the test
suite rather than skipped for want of a server. Two limiter instances sharing
one client stand in for two replicas — which is exactly what they are to Redis.
A concurrency test asserts that 20 simultaneous consumers against a 5-token
bucket get exactly 5 successes.

### Added — asymmetric JWT and JWKS
- **`AgentCredentialConfig.jwt_public_key` / `jwt_private_key` / `jwks_url` /
  `jwt_algorithm` / `jwt_issuer`** — RS256/384/512, PS256/384/512 and
  ES256/384/512 alongside the existing HS256.
- **`JWKSClient`** (`security/jwks.py`) — fetches an issuer's published key
  set, caches it, and resolves a token's signing key by `kid`. Rotation
  becomes a publish instead of a coordinated secret swap.
- `iss` is now issued and validated when `jwt_issuer` is set.
- `tests/test_jwks_auth.py` (41 tests).
- New `jwks` extra: `pip install nexus-a2a[jwks]`. HS256 needs no crypto
  library, so `cryptography` stays OUT of the core tree, which remains 20
  packages with no known vulnerabilities.

**Why it mattered:** with HS256 the verifier holds the same secret as the
signer, so any agent that can CHECK a peer's token can also MINT one. In a
network of more than two parties every verifier is also a forger. A key pair
splits those roles.

### Security — algorithm confusion is structurally prevented
An RSA public key is public by definition. A verifier that accepted HS256
alongside RS256 would therefore accept a token signed with that public key used
as an HMAC secret — the classic JWT forgery.

The acceptable algorithms are now derived from the CONFIGURED key material and
never from the token's `alg` header, and the symmetric and asymmetric families
never overlap. `AgentCredentialConfig` rejects, at registration time, any
config that sets more than one of `jwt_secret` / `jwt_public_key` / `jwks_url`,
and refuses a symmetric `jwt_algorithm` on an asymmetric key.

With JWKS, `kid` selects only WHICH public key to try; it cannot widen the
algorithm set.

The test for this hand-rolls the forged token, because PyJWT refuses to encode
or decode a PEM as an HMAC secret — an attacker writes the bytes directly, so
asking PyJWT would have proved nothing. `alg: none` and the mirror case (an
HS256 verifier handed an RS256 token) are covered too.

### Notes — JWKS
- Key sets are cached for `cache_ttl` (default 300s). An unknown `kid` triggers
  one refresh so rotation is picked up early, but refreshes are rate-limited:
  otherwise a stream of tokens bearing junk kids would turn the agent into a
  traffic amplifier aimed at the issuer's JWKS endpoint.
- A single unusable key in a document is skipped with a warning rather than
  failing the whole set, so one bad entry cannot lock out every other key.
- A JWKS outage surfaces as an authentication failure, not a crash.

### Added — durable push targets
- **`AbstractPushStore`, `InMemoryPushStore`, `RedisPushStore`** —
  `A2AServer(push_store=...)` persists where each task's updates get POSTed.
- `tests/test_push_persistence.py` (23 tests).

**Why it mattered:** registering a webhook is what a caller does precisely
because they will NOT sit and wait. The target lived in a dict on the
A2AServer instance, so the caller got nothing if the agent restarted mid-task,
and nothing if the follow-up landed on a different replica — both the normal
case in production.

`_register_push()` and `_notify()` became async, which every call site already
was. Unlike the DLQ there were no synchronous public accessors to preserve, so
this is a plain store rather than a write-through cache.

A push config carries the caller's `token`, the shared secret their receiver
checks callbacks against. Persisting it means it is at rest in the backing
store, so point `RedisPushStore` at a Redis you would keep credentials in.
Targets are released when a task reaches a terminal state, and carry a TTL to
reap tasks that never finish.

A store outage is contained: reading or releasing a target may fail without
failing the task it was reporting on.

### 1.8.0 is feature-complete
Nothing important in the library lives only in one process's memory any more,
and no security control silently weakens as replicas are added:

| | 1.7.0 | 1.8.0 |
|---|---|---|
| Dead Letter Queue | lost on restart | `RedisDLQStore` |
| Push targets | lost on restart | `RedisPushStore` |
| Rate limits | per process (N replicas = N x limit) | shared, atomic |
| JWT | HS256 — every verifier can forge | RS/PS/ES + JWKS |

---

## [1.7.0] — Streaming, multi-turn and push notifications — 2026-09-10

`AgentCapabilities.streaming` has existed since 1.0 and `SSEStreamer` /
`SSEFormatter` since Phase 4, but nothing ever served a stream — the classes
were constructed nowhere in the package, their only usage being their own
docstrings. An agent could declare `streaming=True` and no client could act on
it. This release serves it.

### Added
- **`message/stream`** — JSON-RPC method that sends a message and returns a
  `text/event-stream` instead of a JSON envelope. Event sequence:
  `task_created` (so the caller gets the task id immediately), one
  `artifact_chunk` per chunk the agent yields, then `task_status` and `done`.
- **`GET /stream?taskId=...`** — the endpoint the existing `SSEStreamer`
  already targeted. Reports a task's state and artifacts, then closes.
- **`A2AHttpClient.stream_message()`** — async iterator of `StreamEvent`,
  stopping at the first terminal event. Works against any A2A agent, streaming
  or not. Retries and the circuit breaker deliberately do NOT apply: a
  half-consumed stream cannot be safely replayed once the caller has seen part
  of the output.
- `iter_sse_events()` and `parse_sse_data()` in `transport/sse.py` — one wire
  parser shared by `SSEStreamer` and `stream_message()`, so both read the
  format identically.
- `tests/test_streaming.py` (53 tests) and 7 real-HTTP streaming tests in
  `tests/integration/test_a2a_roundtrip.py`.

### Agent contract
An agent streams by writing `run()` as an async generator, or by adding a
`stream()` method that is one — the contract `CapabilityGuard` already checked
for. `stream()` wins when both are present.

    @agent(name="Writer", description="...", streaming=True, url=...)
    class Writer:
        async def run(self, task):
            for word in ["hello", " ", "world"]:
                yield word

### Fixed
- **A streaming agent could not be constructed at all.** Both
  `@agent`'s `_has_async_run()` and `A2AServer._resolve_agent()` gated on
  `inspect.iscoroutinefunction()`, which returns **False** for an async
  generator. Any agent written the way `CapabilityGuard` documents was
  rejected — `TypeError` at decoration, `InvalidAgentError` at serve time.
  Both now also accept `inspect.isasyncgenfunction()`.
- **`message/send` broke on a streaming agent.** It did
  `await self._agent_instance.run(task)`; awaiting an async generator raises
  `TypeError`. It now drains the generator and folds the chunks into a single
  result, so a streaming agent serves both methods.

### Cross-compatibility
Neither side has to know how the other is written:
- a **non-streaming** agent called over `message/stream` runs to completion and
  its output is emitted as one `artifact_chunk`;
- a **streaming** agent called over `message/send` has its chunks folded into
  one artifact (strings concatenate; mixed chunks become a list).

### Added — task continuation (multi-turn / INPUT_REQUIRED)
- **`NeedsInput`** — returned from `run()` to pause a task and ask the caller
  for more. The task parks at `INPUT_REQUIRED` with the prompt appended to its
  history instead of completing:

      class Planner:
          async def run(self, task):
              if len(task.history) == 1:
                  return NeedsInput("What is your budget?")
              return f"Plan for {task.history[-1].text()}"

- **`taskId` on `message/send` and `message/stream`** — continues a task that
  is awaiting input instead of creating one. `A2AHttpClient.send_message()` and
  `stream_message()` take a matching `task_id=` argument.
- **`multi_turn` on `@agent`** — the flag could not be set at all before; the
  decorator only passed `streaming` and `push_notifications` to
  `AgentCapabilities`, so every card carried the model default.
- **`A2AServer.input_handler`** — an agent suspended inside
  `InputHandler.wait_for_input()` is resumed by the same wire call, which fires
  its event rather than re-invoking `run()`. `submit_reply()`'s docstring had
  promised a `POST /tasks/{id}/reply` endpoint that never existed.
- `tests/test_task_continuation.py` (36 tests) plus 5 real-HTTP multi-turn
  tests.

### Fixed — multi_turn was a false claim
`AgentCapabilities.multi_turn` defaults to **`True`**, so every card ever
published by this package claimed it, while `message/send` always created a new
task and `COMPLETED` is terminal in the state machine — there was no way to add
a turn to anything. It is now honoured, and an agent that sets
`multi_turn=False` has its continuations refused, so the flag means something
in both directions.

A streaming agent that yielded `NeedsInput` also failed to pause over
`message/send`: the chunk was folded into the result list and the task
completed. Draining now stops at `NeedsInput`, matching the SSE path. (Caught
by the cross-method parametrized test, not by hand.)

### Notes — continuation
- Continuation is stateless: the conversation lives in the task store, not in a
  parked coroutine, so it survives a restart and works from a different client
  or connection. That is why `NeedsInput` is preferred over
  `InputHandler.wait_for_input()` for anything served over HTTP — the latter
  holds the original request open for its timeout.
- Continuing a task that is not awaiting input returns `-32002` naming the
  actual state; an unknown id returns `-32001`.
- Over SSE, a pause emits the prompt as a `message` event before
  `task_status: input_required` and `done`.

### Notes
- Every security refusal happens **before** the stream opens — once SSE starts,
  the status line is already sent and an HTTP status can no longer be
  signalled. Failures after that point arrive as a terminal `error` event and
  the task is marked `FAILED`.
- Responses set `X-Accel-Buffering: no` so nginx does not buffer a stream into
  one lump.
- `GET /stream` reports state rather than following a run in progress: because
  `message/send` executes the agent inline, a task is already terminal by the
  time it can be looked up. Use `message/stream` to watch work as it happens.

### Added — push notifications
- **Webhook registration** — a caller that will not wait registers a callback,
  either with the message that creates the task (`pushNotification` in the
  params) or later with the new `tasks/pushNotificationConfig/set`.
  `tasks/pushNotificationConfig/get` reads it back.
- **`PushNotificationConfig`** (`url`, optional `token`), exported from the
  package root, plus `A2AHttpClient.set_push_config()` / `get_push_config()`
  and a `push_notification=` argument on `send_message()` / `stream_message()`.
- **`A2AServer(push_config=WebhookConfig(...))`** — delivery, retry and signing
  settings. The agent POSTs `task_completed`, `task_failed`, `task_cancelled`
  and `task_input_required`.
- `WebhookConfig.allow_private_urls`, `validate_webhook_url()`,
  `WebhookUrlError`, `sign_body()`, and `A2AServer.drain_notifications()`.
- `tests/test_push_notifications.py` (47 tests) and
  `tests/integration/test_push_webhooks.py` (8 tests against a real receiving
  endpoint on another port).

### Fixed — HMAC signatures never validated
`WebhookDispatcher` signed `json.dumps(payload)` and then handed the payload to
httpx as `json=`, which re-encodes with compact separators. The bytes signed
were not the bytes sent, so `verify_signature()` returned False for every
genuine delivery:

    signed:  b'{"event": "task_completed", "task_id": "abc"}'
    sent:    b'{"event":"task_completed","task_id":"abc"}'

The payload is now serialised once, canonically (compact separators, sorted
keys), and those exact bytes are both signed and posted. Signing had never
worked in any released version.

### Security — webhook URLs are an SSRF vector
A webhook URL arrives from whoever called the agent, and the server then makes
a request to it. Without validation a caller could point an agent at cloud
metadata (169.254.169.254), at localhost admin ports, or at hosts inside the
server's private network, and use the agent as a proxy.

Registration now resolves the host and refuses private, loopback, link-local,
reserved, multicast and unspecified addresses, and any scheme other than http
or https. Set `WebhookConfig(allow_private_urls=True)` for local development —
tests do. An agent declaring `push_notifications=False` refuses registration
outright (`-32003`), and a rejected URL returns `-32004`.

Registration failure aborts the whole call rather than running a task whose
updates the caller believes they will receive.

### Notes — push delivery
- Delivery is detached: a slow or dead receiver must not stall the RPC
  response, and retry with backoff can take seconds. Failures are logged, never
  raised — a broken webhook is not the task's problem. `drain_notifications()`
  awaits in-flight deliveries, mainly for tests.
- The registered target is dropped once a task reaches a terminal state, so the
  map does not grow one entry per task forever.
- A config read back never echoes the token, only whether one is set, so
  reading cannot recover a secret someone else chose.
- Targets are held in memory, like the DLQ — they do not survive a restart.

### Known limitations
- Push targets and the DLQ are in-memory; both are candidates for the
  persistence work in 1.8.0.

Every capability flag a card can raise — `streaming`, `push_notifications`,
`multi_turn` — is now honoured by the server.

---

## [1.6.0] — A2AServer: the inbound protocol — 2026-09-09

nexus-a2a can now BE an agent, not just call one. Through v1.5.0 the library
shipped a complete client (`A2AHttpClient`) with no server behind it: nothing
served `/.well-known/agent-card.json`, nothing handled the JSON-RPC methods,
and `nexus run` imported your agent class and then discarded it. Two nexus-a2a
agents could not actually talk to each other. This release closes that loop.

### Added
- **`A2AServer`** (`core/a2a_server.py`) — serves one `@agent`-decorated class
  over the A2A protocol:
  - `GET /.well-known/agent-card.json` — the discovery document `@agent` built.
  - `POST /` — JSON-RPC 2.0: `message/send`, `tasks/get`, `tasks/cancel`,
    matching `A2AHttpClient` byte for byte.
  - `GET /health`, `GET /ready` — probes; readiness checks the task store.
  Accepts an agent class or an instance, derives host/port from the agent
  card's URL, and runs the task through `TaskManager` so state transitions,
  persistence and the store backends all apply.
- **`SecurityMiddleware`** (`security/middleware.py`) — the wiring that makes
  the security layer actually enforce. `AuthManager`, `TrustBoundary`,
  `RateLimiter` and `PayloadValidator` were correct, tested classes that
  nothing in the library ever called, because there was no inbound request to
  call them on. `A2AServer` now runs them in order on every RPC:
  size → rate limit → auth → trust → payload validation. Every stage is
  optional; the default is a no-op so an agent works out of the box and
  hardens incrementally.
- **`A2AHttpClient(caller_url=...)`** — announces the calling agent's own URL
  in the `X-Nexus-Caller` header. Auth and trust both need to know who is
  calling, and trust rules are `caller -> target`; without it a call is
  anonymous and a server with auth or trust enabled will reject it.
- `CallerIdentity`, `MissingCallerError`, `InvalidAgentError`, `A2AServerError`
  and `PayloadValidator.max_bytes` / `.max_parts` / `.config` accessors.
- 87 tests: `tests/test_a2a_server.py` (dispatch, error envelopes, return-value
  handling, the full security chain) and
  `tests/integration/test_a2a_roundtrip.py` — the first integration tests where
  BOTH halves are nexus-a2a's own code, over real HTTP on real ports. Every
  other integration test still talks to the hand-rolled Starlette mock in
  `conftest.py`, which existed only because there was no server to point at.

### Fixed
- **`nexus run --module pkg:Agent` now actually serves the agent.** It imported
  the class, passed it to `_run_server()`, and never referenced it again —
  starting the ops server instead and advertising an agent-card URL that
  returned 404. It now starts an `A2AServer`. With no `--module` it starts the
  ops server only, and says so.
- The README Quickstart works end to end. Steps 2 and 3 (`nexus run`, then
  `client.send_message(...)`) previously could not succeed against anything
  this package produced; both paths are now covered by tests.
- **CLI import cycle removed.** `main.py` registers every sub-command at import
  time and each sub-command imported `NexusContext` / `pass_ctx` back from
  `main.py`, so the graph was `main -> commands.* -> main`. That broke both
  `python -m nexus_a2a.cli.main` and a plain
  `import nexus_a2a.cli.commands.ping`:

      ImportError: cannot import name 'ping' from partially initialized
      module 'nexus_a2a.cli.commands.ping'

  It was also a latent runtime bug beyond the import error — under `-m`,
  `main.py` was executed twice under two names, producing two distinct
  `NexusContext` classes, and `click.make_pass_decorator` matches on class
  identity, so `pass_ctx` would have failed to find the context the root group
  stored.

  The shared state moved to the new **`nexus_a2a/cli/context.py`**, which
  imports nothing from `main`. `NexusContext` and `pass_ctx` are still
  re-exported from `nexus_a2a.cli.main`, and are the same objects, so existing
  imports keep working.

### Added (CLI)
- **`nexus_a2a/cli/__main__.py`** — `python -m nexus_a2a.cli` now works, for
  environments where the `nexus` console script is not on PATH.
- `tests/test_cli.py` — 38 tests covering all three entry points, context
  identity, and a static guard that fails the moment a command module imports
  from `cli.main` again, before anyone hits the ImportError.

### Error model
Transport-level rejections that happen before dispatch return real HTTP status
codes — 401 auth, 403 trust, 413 too large, 429 rate limit (with `Retry-After`),
400 malformed — so proxies and dashboards can see them and the client does not
retry a rejected credential. Application-level failures after dispatch return
JSON-RPC error objects (-32601 method not found, -32602 invalid params, -32001
task not found), which reach the caller as `RemoteAgentError` with the code
intact. An agent that raises is neither: the task is recorded as `FAILED` and
returned as a normal result, so callers can inspect `task.error` and the Dead
Letter Queue can capture it.

### Notes
- Ops endpoints (`/metrics`, `/info`, `/dlq`, traces) remain in `AgentServer`,
  designed to run on a separate port — the standard app-port / admin-port
  split. `A2AServer` serves the protocol plus probes.
- `run()` may return `None`, `str`, `dict`/`list`, `Artifact`, `Message`, or an
  `AdapterResult`; each maps onto the task result predictably. An
  `AdapterResult` carrying `.error` fails the task.

### Known limitations
- Streaming (`message/stream`) and push notifications are advertised by
  `AgentCapabilities` but not yet served — `CapabilityGuard` can still check
  them on remote cards.
- `INPUT_REQUIRED` is reachable through `TaskManager` but `A2AServer` has no
  wire method for supplying the follow-up input yet.

---

## [1.5.0] — Security hardening — not released separately (shipped in 1.6.0)

Security release. Two fixes intentionally change runtime behaviour; both are
noted under **Changed (breaking)** with the flag that restores the old default.

### Security
- **CRITICAL — Admin endpoints no longer unauthenticated.** `GET /info`,
  `GET /traces/{id}`, `GET /dlq` and `POST /dlq/replay` were served with no
  authentication on a server whose default bind is `0.0.0.0:8080`. Anyone who
  could reach the port could re-execute every failed task in the Dead Letter
  Queue (duplicate writes, repeated LLM spend, an amplification primitive) and
  read task payloads, error strings and the full agent topology.
  They now require a token supplied via `AgentServer(admin_token=...)` or the
  `NEXUS_ADMIN_TOKEN` environment variable, sent as `X-Admin-Token: <token>` or
  `Authorization: Bearer <token>`, compared with `hmac.compare_digest`.
  With no token configured the endpoints return `403` and are effectively off.
  `/health`, `/ready` and `/metrics` remain public so Kubernetes probes and
  Prometheus scraping keep working unauthenticated.
- **HIGH — `AuthManager` no longer fails open.** `_get_config()` returned
  `AuthScheme.NONE` for any agent URL that was not registered, so a request
  presenting an unregistered URL — a typo, a trailing-slash variant, or an
  attacker-chosen string — bypassed authentication entirely. Unregistered
  agents now raise the new `UnknownAgentError`.
- **MEDIUM — JWT `aud` claim is now actually validated.** `jwt_audience` was
  passed inside the `options` dict, where it is not a recognised key, so it was
  silently discarded and a token with no `aud` claim passed validation. It is
  now passed as the top-level `audience` parameter.
- **MEDIUM — Payload size is checked before parsing.** `validate_dict()` could
  only reject an oversized body after Pydantic had already deserialised it into
  memory, so the documented memory-exhaustion protection did not hold. New
  `PayloadValidator.validate_raw(body)` enforces `max_bytes` against the raw
  bytes first. Prefer it for anything arriving off the network.
- **MEDIUM — `RateLimiter` bucket map is bounded.** Buckets were created lazily
  per agent URL into an uncapped dict with no eviction, so attacker-influenced
  URLs could grow it without bound. Now an LRU `OrderedDict` capped by the new
  `max_tracked` argument (default 10,000).
- **MEDIUM — `TrustBoundary` matching is platform-independent.** Rules used
  `fnmatch.fnmatch()`, which applies `os.path.normcase()` and is therefore
  case-insensitive and slash-rewriting on Windows but case-sensitive on Linux —
  the same ACL produced different decisions per OS. Now `fnmatch.fnmatchcase()`.
- **Dependencies — dropped `python-jose` for `PyJWT`.** `python-jose` pulled in
  `ecdsa`, `rsa` and `pyasn1` transitively; `ecdsa` carries PYSEC-2026-1325
  (Minerva timing attack), which upstream has declared unfixable in pure Python.
  Only HS256 was ever used, so none of them were needed. Removes 5 of the 9
  advisories `pip-audit` reported against the dependency tree.

### Changed (breaking)
- `AuthManager.verify()` raises `UnknownAgentError` for unregistered agents.
  Pass `AuthManager(allow_unregistered=True)` for the pre-1.5.0 fail-open
  behaviour (logs a warning; development only).
  `build_auth_headers()` is unaffected and still returns `{}` for unknown
  agents — fail-closed applies to inbound verification, not outbound headers.
- `AgentServer` admin endpoints return `403` unless a token is configured.
- `google-adk` moved from a required dependency to the `adk` extra. It is
  imported lazily — exactly like the CrewAI, LangGraph and AutoGen adapters,
  none of which were ever required — but was pulling ~40 transitive packages
  into every install. Use `pip install nexus-a2a[adk]` (it is also in `[all]`).

### Fixed
- `TrustBoundary` skill ACLs are deterministic. `_check_skill()` returned on the
  first matching rule while iterating an insertion-ordered dict, so when a
  wildcard rule and a specific rule both matched, the outcome depended on
  registration order. All matching rules are now considered; since rules are
  additive grants, access is permitted if any matching rule grants the skill.
- `__version__` is derived from installed package metadata instead of being
  hardcoded. It had drifted to `1.2.0` while `pyproject.toml` said `1.4.1`,
  which would have failed the publish workflow's version-equality gate.
- `nexus run` no longer advertises a `/.well-known/agent-card.json` URL that
  the server does not serve.

### Added
- `AgentServer(admin_token=...)` and `NEXUS_ADMIN_TOKEN`.
- `AuthManager(allow_unregistered=...)` and `UnknownAgentError` (exported).
- `PayloadValidator.validate_raw()`.
- `RateLimiter(max_tracked=...)`.
- Tests covering admin-endpoint authorisation and auth fail-closed behaviour.

### Known limitations (as of this release)
- The security classes (`AuthManager`, `TrustBoundary`, `RateLimiter`,
  `PayloadValidator`, `CapabilityGuard`) are still opt-in building blocks that
  nothing in the library calls automatically, because there is no inbound A2A
  server to enforce them on.

  **Resolved in 1.6.0** by `A2AServer` + `SecurityMiddleware`. 1.5.0 was never
  published, so these changes ship inside 1.6.0 and this limitation never
  reached a release.

---

## [1.4.0] — Observability + CLI — 2026-07-25

### Added
- **`nexus` CLI** (`cli/main.py`) — Click-based entry point wired into `pyproject.toml`
  as `[project.scripts] nexus = "nexus_a2a.cli.main:cli"`.
  Global flags: `--config`, `--verbose / -v`, `--format json|table`.
- **`nexus run`** — Start the agent server defined in `nexus.toml`.
  Accepts `--host`, `--port`, `--module MODULE:CLASS` overrides.
- **`nexus ping <url>`** — Fetch AgentCard + hit `/health`. Reports agent name,
  version, skills count, round-trip latency (ms), health status.
- **`nexus inspect <url>`** — Pretty-print full AgentCard: capabilities, auth scheme,
  input/output modes, all skills with tags and example counts.
- **`nexus status --network`** — Table of all registered agents: name, URL,
  health (✓/✗), task queue depth, DLQ pending count, last seen timestamp.
  Summary row: total, healthy, unhealthy, total DLQ pending.
- **`nexus trace <task_id>`** — Render full distributed call tree with per-hop latency,
  status icons, error messages. Slow hops (>500 ms) highlighted in yellow.
  Supports `--agent URL` for remote TraceStore queries and `--format json`.
- **`nexus replay --failed`** — Query DLQ with filters (`--skill`, `--last DURATION`,
  `--dry-run`, `--yes`). Preview table → confirm → progress bar → summary.
- **`cli/output.py`** — Rich terminal rendering: tables, trees, progress bars,
  status icons. All display logic in one place; commands stay lean.
- **Integration tests** (`tests/integration/`) — Real end-to-end tests using
  in-process Starlette servers on random ports. No mocking of HTTP layer.
  - `test_two_agents.py` — Two agents exchange a task; AgentCard discovery;
    trace ID propagation; `find_by_skill()` routing.
  - `test_sequential_pipeline.py` — Three-agent sequential chain; output chaining;
    step timing; `stop_on_error` halts pipeline; parallel workflow concurrency.
  - `test_failure_recovery.py` — Failed task → DLQ; DLQ replay against healthy
    agent; circuit breaker opens after N failures; `INPUT_REQUIRED` state;
    graceful shutdown drains; concurrent task handling.
- **`CHANGELOG.md`** — This file. Version history in Keep a Changelog format
  with migration notes for breaking changes.

### Changed
- `pyproject.toml` — Added `[project.scripts]` entry for `nexus` CLI.
  Added `click` and `rich` to core dependencies.
  Added `pytest-asyncio` and `uvicorn` to `[dev]` extras.
- `__init__.py` — `__version__` bumped to `"1.3.0"`.
- `README.md` — Updated with CLI quickstart, integration test instructions,
  `nexus.toml` observability section documentation.

### Migration notes (v1.2 → v1.3)
- No breaking API changes. All public classes, decorators, and config keys
  from v1.2 remain unchanged.
- New CLI requires `click>=8.1` and `rich>=13.0`. Install via:
  ```
  pip install "nexus-a2a[cli]"
  ```
  or add `cli` to your extras in `pyproject.toml`:
  ```toml
  dependencies = ["nexus-a2a[cli]"]
  ```
- Integration tests require `pytest-asyncio>=0.23` and `uvicorn>=0.29`.
  Install the `dev` extra: `pip install "nexus-a2a[dev]"`.

---

## [1.2.0] — Enforcement + Infrastructure

### Added
- **`core/graceful_shutdown.py`** — `SIGTERM`/`SIGINT` handler. Stops accepting new
  tasks, waits for `WORKING` tasks up to `drain_timeout`, publishes shutdown events.
- **`core/agent_server.py`** — Built-in Starlette server with `GET /health`,
  `GET /ready`, `GET /metrics` (Prometheus text format). Kubernetes-compatible.
- **`security/mtls.py`** — Mutual TLS for agent-to-agent calls. File paths or
  in-memory PEM bytes. `from_env()` reads `NEXUS_MTLS_*` environment variables.
- **`storage/postgres_store.py`** — `asyncpg` backend. Three tables: `tasks`,
  `task_messages`, `task_artifacts`. SQL-queryable for compliance and analytics.
  Connection pooling. Migration support via versioned SQL scripts.
- **`config.py`** — `nexus.toml` parser. `AgentNetwork.from_config()` wires
  everything from one TOML file. `NEXUS_*` env var overrides for containers.
- **`.github/workflows/ci.yml`** — PR gate: `ruff` + `mypy --strict` + `pytest`
  + `pip-audit`. Matrix: Python 3.11 + 3.12.
- **`.github/workflows/publish.yml`** — Tag push `v*.*.*` → auto-publish PyPI via
  OIDC Trusted Publisher. No stored API tokens.
- **`.github/workflows/security.yml`** — Weekly `pip-audit` + `safety` CVE scan.
  Creates GitHub Issue on `HIGH`/`CRITICAL` severity findings.
- **`nexus.toml`** — Zero-config project file added to repository root.

### Changed
- `__init__.py` — `__version__` bumped to `"1.2.0"`.

### Migration notes (v1.1 → v1.2)
- No breaking API changes.
- `AgentNetwork.from_config("nexus.toml")` is now the recommended setup method.
- Postgres store requires `asyncpg` extra: `pip install "nexus-a2a[postgres]"`.
- mTLS requires valid certificate files or PEM strings. Self-signed certs work
  in dev via `verify=False` on `MutualTLSConfig`.

---

## [1.1.0] — Critical Production Fixes

### Added
- **`core/task_manager.py`** — Background asyncio watchdog auto-fails tasks stuck
  in `WORKING` beyond `timeout_sec`.
- **`core/input_handler.py`** — True pause/resume for `INPUT_REQUIRED` using
  `asyncio.Event`. No polling, no threads, no CPU waste.
- **`core/dead_letter.py`** — `DeadLetterQueue`: `replay()`, `replay_all()`,
  `replay_where()` with filters. `@dlq.on_failure` hooks. Exponential backoff.
  `max_queue_size` cap. `clear_replayed()` cleanup.
- **`transport/http_client.py`** — `CircuitBreaker` (`CLOSED`/`OPEN`/`HALF_OPEN`).
  Retry on `ConnectError` AND `5xx` status codes. Exponential backoff with 20% jitter.
  Automatic `X-Nexus-Trace-ID` injection.
- **`transport/tracing.py`** — `Tracer.inject()` / `extract()` for header propagation.
  `Tracer.span()` async context manager. `TraceStore` in-memory with `max_traces` cap.
  Optional OTEL span export. `format_tree()` for CLI display.
- **`security/capability_guard.py`** — Enforces declared capabilities match
  implementation. Three modes: `strict` (raise), `warn` (log), `off`.

### Fixed
- `Task` model: `FAILED → INPUT_REQUIRED` transition now permitted (was missing from
  `_TRANSITIONS`).
- `A2AHttpClient._require_client()` error message now references "async context manager"
  for clarity.
- `test_phase2.py`: `RetryConfig` import path corrected; mock responses include
  `status_code=200`.

### Changed
- `__init__.py` — `__version__` bumped to `"1.1.0"`.

### Migration notes (v1.0 → v1.1)
- `A2AHttpClient` now accepts `RetryConfig` via `retry=` parameter (replaces positional
  `max_retries`). Update call sites:
  ```python
  # Before
  A2AHttpClient(url, max_retries=3)
  # After
  A2AHttpClient(url, retry=RetryConfig(max_retries=3))
  ```

---

## [1.0.0] — Adapters + Observability

### Added
- `adapters/langgraph.py` — `LangGraphAdapter`
- `adapters/crewai.py` — `CrewAIAdapter`
- `adapters/google_adk.py` — `GoogleADKAdapter`
- `adapters/autogen.py` — `AutoGenAdapter`
- `storage/redis_store.py` — `RedisTaskStore` (`redis.asyncio`). `SCAN` not `KEYS`.
  Configurable TTL. Async context manager lifecycle.
- `storage/audit_logger.py` — `AuditLogger` — NDJSON to any `TextIO`. 8 event types.
  In-memory buffer with configurable max size.
- `storage/metrics.py` — `MetricsCollector` — Standalone or OTEL mode. Tracks tasks,
  per-agent latency (avg + p99), errors, rate limits, auth failures.
- `tests/test_phase5.py` — Adapter, Redis, AuditLogger, MetricsCollector tests.

### Changed
- `__init__.py` — `__version__` bumped to `"1.0.0"`. All public symbols exported.

---

## [0.4.0] — Orchestration + Streaming

### Added
- `core/orchestrator.py` — `sequential()`, `parallel()`, `dag()` workflow modes.
  DFS cycle detection for DAG. `OrchestratorResult` + `StepResult` with timing.
- `transport/sse.py` — `SSEStreamer` (async generator, client-side) + `SSEFormatter`
  (server-side static methods). Event types: `task_created`, `task_status`,
  `artifact_chunk`, `artifact_complete`, `done`, `error`, `heartbeat`.
- `transport/webhook.py` — `WebhookDispatcher` — HMAC-SHA256 signed delivery.
  Exponential backoff retries. No retry on 4xx. `dispatch_silent()`. `verify_signature()`.
- `network.py` — `AgentNetwork` top-level API. `EventBus` pub/sub.

---

## [0.3.0] — Security Layer

### Added
- `security/auth.py` — `AuthManager`: `NONE`, `API_KEY` (constant-time compare), `JWT`
  (`python-jose` HS256). `issue_jwt()`. `build_auth_headers()`.
- `security/trust.py` — `TrustBoundary`: default-deny permission matrix. `allow()`,
  `block()`, `revoke()`, `is_allowed()`. `fnmatch` wildcard support.
- `security/rate_limiter.py` — `RateLimiter`: token bucket per agent. `RateLimitConfig`.
  `RateLimitError` with `retry_after`.
- `security/validator.py` — `PayloadValidator`: size, part count, Pydantic re-validation,
  blank text detection. `validate_dict()` one-call helper.

---

## [0.2.0] — Core Engine

### Added
- `storage/task_store.py` — `AbstractTaskStore` ABC + `InMemoryTaskStore`.
- `core/task_manager.py` — 10-method task lifecycle manager. `TaskNotFoundError`,
  `TaskAlreadyDoneError`.
- `transport/http_client.py` — JSON-RPC 2.0 async HTTP client using `httpx`.
  Connection pooling. Retry on `ConnectError` and `TimeoutException`.
- `core/registry.py` — `AgentRegistry`: `register_url()`, `register_card()`,
  health checks, TTL refresh, `find_by_skill()`.

---

## [0.1.0] — Foundation

### Added
- `models/agent.py` — `AgentCard`, `AgentSkill`, `AgentCapabilities`,
  `AgentAuthentication`, `AuthScheme`, `InputMode`, `OutputMode`.
- `models/task.py` — `Task` (state machine), `TaskState`, `Message`, `Part`,
  `PartType`, `Artifact`.
- `decorators.py` — `@agent` decorator. Supports both `@agent` and `@agent(...)` forms.
  Auto-generates `AgentCard`. Validates `async def run()` present.
- `pyproject.toml` — `hatchling` build system. Optional extras: `redis`, `postgres`,
  `otel`, `dev`.
- `tests/test_models.py` — 30+ model and state machine tests.
- `tests/test_decorator.py` — `@agent` decorator tests.

[1.3.0]: https://github.com/your-org/nexus-a2a/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/your-org/nexus-a2a/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/your-org/nexus-a2a/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/your-org/nexus-a2a/compare/v0.4.0...v1.0.0
[0.4.0]: https://github.com/your-org/nexus-a2a/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/your-org/nexus-a2a/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/your-org/nexus-a2a/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/your-org/nexus-a2a/releases/tag/v0.1.0