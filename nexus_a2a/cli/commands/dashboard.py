"""
nexus dashboard
~~~~~~~~~~~~~~~
Open a running agent's dashboard in the browser.

The dashboard is served by the ops server under /ui when [dashboard] enabled
= true (or `nexus dev --dashboard`). Log in with the ops admin token — it is
never put in the URL.

    nexus dashboard                      # [ops].url / NEXUS_OPS_URL
    nexus dashboard --agent http://127.0.0.1:9100
    nexus dashboard --no-browser         # just print the address
"""

from __future__ import annotations

import os
import webbrowser
from typing import Any

import click

from nexus_a2a.cli.context import NexusContext, pass_ctx
from nexus_a2a.cli.output import console, print_error


def dashboard_url(ops_url: str) -> str:
    """The dashboard address on an ops server."""
    return ops_url.rstrip("/") + "/ui/"


def resolve_dashboard_ops_url(explicit: str | None, cfg: dict[str, Any]) -> str | None:
    """
    Where the ops server serving the dashboard listens.

    --agent, NEXUS_OPS_URL, [ops].url, then [ops].port, then the default
    (127.0.0.1:9100) when [dashboard] enabled. Never the agent's own URL: the
    dashboard is not served there.
    """
    from nexus_a2a.dashboard.setup import (
        DEFAULT_DASHBOARD_HOST,
        DEFAULT_DASHBOARD_PORT,
    )

    ops = cfg.get("ops", {})
    if explicit or os.environ.get("NEXUS_OPS_URL") or ops.get("url"):
        return explicit or os.environ.get("NEXUS_OPS_URL") or ops.get("url")
    port = os.environ.get("NEXUS_OPS_PORT") or ops.get("port")
    host = ops.get("host") or DEFAULT_DASHBOARD_HOST
    if port:
        return f"http://{host}:{port}"
    if cfg.get("dashboard", {}).get("enabled") or os.environ.get("NEXUS_DASHBOARD"):
        return f"http://{host}:{DEFAULT_DASHBOARD_PORT}"
    return None


@click.command("dashboard")
@click.option(
    "--agent",
    "agent_url",
    default=None,
    metavar="URL",
    help="Ops server URL. Default: NEXUS_OPS_URL, [ops] url/port, then "
    "127.0.0.1:9100 when [dashboard] is enabled.",
)
@click.option(
    "--no-browser",
    is_flag=True,
    default=False,
    help="Print the address instead of opening a browser.",
)
@pass_ctx
def dashboard(ctx: NexusContext, agent_url: str | None, no_browser: bool) -> None:
    """Open the dashboard of a running agent.

    \b
    Examples:
      nexus dashboard
      nexus dashboard --agent http://127.0.0.1:9100
    """
    ops_url = resolve_dashboard_ops_url(agent_url, ctx.load_config())
    if not ops_url:
        print_error(
            "No dashboard configured. Add [dashboard] enabled = true to "
            "nexus.toml, or pass --agent URL of a running ops server."
        )
        raise SystemExit(1)

    url = dashboard_url(ops_url)
    console.print(f"Dashboard: [cyan]{url}[/cyan]")
    console.print("[dim]Log in with the ops admin token.[/dim]")
    if not no_browser:
        webbrowser.open(url)
