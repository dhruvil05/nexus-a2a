"""
nexus_a2a/dashboard/setup.py

Defaults that make the dashboard a one-line opt-in.

- Port: 9100 on 127.0.0.1 when no ops server is configured.
- Login token: [ops] admin_token, else NEXUS_ADMIN_TOKEN, else one generated
  for this run and shown once in the terminal (never logged, never in a
  URL). Set NEXUS_ADMIN_TOKEN to keep the same token across restarts, and
  always in containers, where terminal output usually ends up in log storage.
"""

from __future__ import annotations

import os
import secrets
import sys

DEFAULT_DASHBOARD_PORT = 9100
DEFAULT_DASHBOARD_HOST = "127.0.0.1"


def resolve_admin_token(explicit: str | None = None) -> tuple[str, bool]:
    """
    The dashboard login token and whether it was generated just now.

    Order: explicit value, NEXUS_ADMIN_TOKEN, then a new random token.
    """
    token = explicit or os.environ.get("NEXUS_ADMIN_TOKEN") or ""
    if token.strip():
        return token, False
    return secrets.token_urlsafe(24), True


def dashboard_url(host: str, port: int) -> str:
    """Browser address of the dashboard on an ops server."""
    shown = "127.0.0.1" if host in ("", "0.0.0.0", "::") else host
    if ":" in shown and not shown.startswith("["):
        shown = f"[{shown}]"
    return f"http://{shown}:{port}/ui/"


def announce(url: str, generated_token: str | None) -> None:
    """
    Tell the person at the terminal where the dashboard is.

    Written to stderr, not to the logging system, so a generated token is
    shown once to whoever started the process and is not kept in log files.
    """
    lines = [f"nexus-a2a dashboard: {url}"]
    if generated_token:
        lines.append(
            f"  login token: {generated_token}  (generated for this run; set "
            "NEXUS_ADMIN_TOKEN to choose your own)"
        )
    else:
        lines.append("  log in with your admin token")
    sys.stderr.write("\n".join(lines) + "\n")
    sys.stderr.flush()


__all__ = [
    "DEFAULT_DASHBOARD_HOST",
    "DEFAULT_DASHBOARD_PORT",
    "announce",
    "dashboard_url",
    "resolve_admin_token",
]
