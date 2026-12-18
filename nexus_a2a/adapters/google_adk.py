"""
nexus_a2a/adapters/google_adk.py

GoogleADKAdapter — wraps a Google Agent Development Kit (ADK) agent
so it can receive A2A Tasks and return AdapterResults.

ADK agents are run with:
    runner = Runner(agent=agent, app_name="...", session_service=...)
    async for event in runner.run_async(user_id=..., session_id=..., new_message=...):
        if event.is_final_response():
            output = event.content.parts[0].text

The adapter handles the Runner setup and event loop internally.

Install: pip install nexus-a2a google-adk
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from nexus_a2a.adapters.base import (
    AdapterConfigError,
    AdapterResult,
    BaseAdapter,
)
from nexus_a2a.models.task import Task

logger = logging.getLogger(__name__)


class GoogleADKAdapter(BaseAdapter):
    """
    Wraps a Google ADK Agent as an A2A-compatible agent.

    Usage:
        from google.adk.agents import Agent
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService

        adk_agent = Agent(name="my_agent", model="gemini-2.0-flash", ...)
        session_svc = InMemorySessionService()

        adapter = GoogleADKAdapter(
            agent=adk_agent,
            app_name="my_app",
            session_service=session_svc,
        )
        result = await adapter.execute(a2a_task)

    Args:
        agent:           A Google ADK Agent object.
        app_name:        Application name passed to the ADK Runner.
        session_service: ADK session service instance.
                         Defaults to InMemorySessionService if not provided
                         (requires google-adk installed).
        user_id:         User ID for ADK session. Default: "nexus-a2a-user".
        config:          Optional extra settings.
    """

    framework_name = "google_adk"

    def __init__(
        self,
        agent: Any,
        app_name: str = "nexus-a2a",
        session_service: Any = None,
        user_id: str = "nexus-a2a-user",
        config: dict[str, Any] | None = None,
        forward_file_uris: bool = False,
        allowed_uri_prefixes: tuple[str, ...] = (),
    ) -> None:
        """
        Args (2.2):
            forward_file_uris:    Pass file URIs from callers to Gemini as
                file-data parts. Off by default: Google fetches gs:// and
                Files API URIs with YOUR project's credentials, so a caller
                could make the model read your private objects. When off,
                URI files are only listed in the input text.
            allowed_uri_prefixes: With forward_file_uris, only URIs starting
                with one of these (e.g. "https://files.example.com/") are
                forwarded. Empty = none.
        """
        self._app_name = app_name
        self._session_service = session_service
        self._user_id = user_id
        self._forward_file_uris = forward_file_uris
        self._allowed_uri_prefixes = tuple(allowed_uri_prefixes)
        super().__init__(agent=agent, config=config)

    def validate(self) -> None:
        """Assert the agent has a name attribute (basic ADK Agent check)."""
        super().validate()
        if not hasattr(self.agent, "name"):
            raise AdapterConfigError(
                "GoogleADKAdapter requires a Google ADK Agent object "
                "with a 'name' attribute."
            )

    async def execute(self, task: Task) -> AdapterResult:
        """
        Run the ADK agent with the task's latest message.

        Creates a new ADK session per task, runs the agent, and
        collects the final response event.

        Returns:
            AdapterResult with the agent's text reply.
        """
        # ADK takes inline files natively, as parts. URI files are passed
        # only when the operator allowed them (see __init__); otherwise they
        # are listed in the text like any other adapter does.
        latest = task.latest_message()
        files = latest.files() if latest is not None else []
        input_files = [f for f in files if f.is_inline or self._may_forward(f.uri)]
        withheld = [f for f in files if f not in input_files]
        input_text = latest.text() if latest is not None else ""
        if withheld:
            from nexus_a2a.adapters.base import _describe_file

            note = "[Attached files: " + "; ".join(map(_describe_file, withheld)) + "]"
            input_text = f"{input_text}\n\n{note}" if input_text else note
        if not input_text and not input_files:
            return self.make_error("Task has no message content to process.")

        try:
            runner, session_id = await self._build_runner(task.id)
            output_text = await self._run_agent(
                runner, session_id, input_text, input_files
            )
        except Exception as exc:
            logger.error("GoogleADKAdapter error: %s", exc)
            raise self._wrap_exception(exc) from exc

        logger.debug(
            "GoogleADKAdapter: task %s completed output=%r",
            task.id,
            output_text[:80],
        )

        return self.make_result(
            output=output_text,
            artifact_name="adk_result",
            metadata={
                "framework": "google_adk",
                "task_id": task.id,
                "app_name": self._app_name,
                "session_id": str(task.id),
            },
        )

    async def _build_runner(self, task_id: str) -> tuple[Any, str]:
        """Create the ADK Runner and a fresh session for this task."""
        try:
            from google.adk.runners import Runner
            from google.adk.sessions import InMemorySessionService
        except ImportError as exc:
            raise AdapterConfigError(
                "google-adk is not installed. Run: pip install nexus-a2a google-adk"
            ) from exc

        # Treat the service as Any at this boundary: older google-adk releases
        # shipped InMemorySessionService without annotations.
        session_svc: Any = self._session_service or InMemorySessionService()
        session_id = str(uuid.uuid4())

        await session_svc.create_session(
            app_name=self._app_name,
            user_id=self._user_id,
            session_id=session_id,
        )

        runner = Runner(
            agent=self.agent,
            app_name=self._app_name,
            session_service=session_svc,
        )
        return runner, session_id

    def _may_forward(self, uri: str | None) -> bool:
        return bool(
            uri
            and self._forward_file_uris
            and any(uri.startswith(prefix) for prefix in self._allowed_uri_prefixes)
        )

    async def _run_agent(
        self,
        runner: Any,
        session_id: str,
        input_text: str,
        files: list[Any] | None = None,
    ) -> str:
        """Stream ADK events and return the final response text."""
        # Either a google.genai Content or a plain dict, depending on which
        # packages are installed; the runner accepts both.
        new_message: Any
        try:
            from google.genai import types as genai_types

            parts: list[Any] = [genai_types.Part(text=input_text)] if input_text else []
            for file in files or []:
                mime = file.mime_type or "application/octet-stream"
                if file.is_inline:
                    # Already within the server's FileLimits; decode at its
                    # own size rather than a fixed default.
                    data = file.read_bytes(max_bytes=file.size or 0)
                    parts.append(genai_types.Part.from_bytes(data=data, mime_type=mime))
                elif file.uri:
                    parts.append(
                        genai_types.Part.from_uri(file_uri=file.uri, mime_type=mime)
                    )
            new_message = genai_types.Content(role="user", parts=parts)
        except ImportError:
            # Fallback: build a plain dict if google-genai not available
            new_message = {"role": "user", "parts": [{"text": input_text}]}

        output_parts: list[str] = []

        async for event in runner.run_async(
            user_id=self._user_id,
            session_id=session_id,
            new_message=new_message,
        ):
            if hasattr(event, "is_final_response") and event.is_final_response():
                if hasattr(event, "content") and event.content:
                    for part in event.content.parts:
                        if hasattr(part, "text") and part.text:
                            output_parts.append(part.text)
                break

        return " ".join(output_parts) if output_parts else ""
