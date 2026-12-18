"""
nexus_a2a/models/task.py

Pydantic models for the A2A task lifecycle — the core unit of
work exchanged between agents.

Lifecycle:
    SUBMITTED → WORKING → COMPLETED
                        → FAILED
                        → CANCELLED
              → INPUT_REQUIRED → (client replies) → WORKING
"""

from __future__ import annotations

import base64
import binascii
import builtins
import mimetypes
import os
import re
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from typing import TYPE_CHECKING, Any

from pydantic import (
    BaseModel,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

if TYPE_CHECKING:
    from nexus_a2a.files import FetchPolicy

# ── Helpers ───────────────────────────────────────────────────────────────────


def _new_id() -> str:
    """Generate a short, unique ID using uuid4."""
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    """Return the current UTC time (timezone-aware)."""
    return datetime.now(UTC)


# ── Enums ─────────────────────────────────────────────────────────────────────


class TaskState(str, Enum):
    """
    All possible states a Task can be in.
    Mirrors the A2A protocol specification's task lifecycle.
    """

    SUBMITTED = "submitted"  # Client sent the task, not yet picked up
    WORKING = "working"  # Agent is actively processing
    INPUT_REQUIRED = "input_required"  # Agent needs more info from client
    COMPLETED = "completed"  # Task finished successfully
    FAILED = "failed"  # Task ended with an error
    CANCELLED = "cancelled"  # Task was cancelled by client or system

    @property
    def is_terminal(self) -> bool:
        """True if the task cannot transition to any further state."""
        return self in {
            TaskState.COMPLETED,
            TaskState.FAILED,
            TaskState.CANCELLED,
        }


class PartType(str, Enum):
    """The kind of content carried inside a Part."""

    TEXT = "text"
    JSON = "json"
    FILE = "file"


class MessageRole(str, Enum):
    """Who sent this message — the human-side client or the agent."""

    USER = "user"
    AGENT = "agent"


# ── Files ─────────────────────────────────────────────────────────────────────

# Default cap on one inline file, decoded. Leaves room inside the 10 MiB request
# cap for base64's ~33% overhead. Raise it with FileLimits / [files].
DEFAULT_MAX_FILE_BYTES = 5 * 1024 * 1024

_B64 = re.compile(r"[A-Za-z0-9+/]*+={0,2}")  # possessive: no backtracking
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
MAX_URI_LENGTH = 8192
MAX_MIME_LENGTH = 255
_URI = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://", re.ASCII)
_UNSAFE_NAME = re.compile(r"[\x00-\x1f\x7f/\\]")


# Python's own extension table only: the module-level guess_type() also reads
# the Windows registry, so ".csv" would guess differently per machine.
_MIME_TABLE = mimetypes.MimeTypes()


def _guess_mime(name: str) -> tuple[str | None, str | None]:
    return _MIME_TABLE.guess_type(name)


def _decoded_size(b64: str) -> int:
    """Exact decoded length of padded base64, computed without decoding."""
    if not b64:
        return 0
    return len(b64) * 3 // 4 - (
        2 if b64.endswith("==") else 1 if b64.endswith("=") else 0
    )


def _is_base64(value: str) -> bool:
    return bool(value) and len(value) % 4 == 0 and _B64.fullmatch(value) is not None


def _loose_base64(value: str) -> str | None:
    """
    2.1 senders often base64-encoded with line breaks (base64.encodebytes,
    MIME): equal-width lines, a multiple of 4 wide, the last one shorter.
    Return the strict form (strict input is returned as is), or None.
    Anything looser (spaces, unpadded,
    ragged lines) is not taken as base64: "Quarterly report" or
    "hello\nworld" must not turn into file bytes.
    """
    if "\n" not in value:
        return value if _is_base64(value) else None
    lines = value.replace("\r\n", "\n").rstrip("\n").split("\n")
    width = len(lines[0])
    if (
        width == 0
        or width % 4
        or any(len(line) != width for line in lines[:-1])
        or not 0 < len(lines[-1]) <= width
    ):
        return None
    compact = "".join(lines)
    return compact if _is_base64(compact) else None


def _safe_name(name: str | None) -> str | None:
    """
    A file name fit for display only: no path separators, no control
    characters, at most 255 characters. Never use it as a filesystem path.
    """
    if name is None:
        return None
    # Drop invisible / format characters (e.g. U+202E RIGHT-TO-LEFT OVERRIDE,
    # which makes "invoice\u202egpj.exe" display as "invoiceexe.jpg").
    name = "".join(
        ch for ch in str(name) if unicodedata.category(ch) not in ("Cc", "Cf")
    )
    cleaned = _UNSAFE_NAME.sub("_", name).strip()
    cleaned = cleaned.lstrip(".") or "file"
    return cleaned[:255]


class FileContent(BaseModel):
    """
    A file inside a message or artifact: inline bytes or a URI, never both.

    Fields:
        name:      Display name only, sanitised; never used as a path.
        mime_type: Declared MIME type ("application/pdf"). Not trusted: see
                   FileLimits(verify_mime=True) to check it against the bytes.
        bytes:     Base64 (standard alphabet, padded) for inline files.
        uri:       Where to fetch the file. nexus never fetches it by itself;
                   call fetch() with a FetchPolicy when you want it.
        size:      Decoded size in bytes. Computed for inline files.

    Build one with FileContent.from_bytes() / from_path(), or File(...).
    """

    name: str | None = Field(default=None, max_length=1024)
    mime_type: str | None = Field(default=None, max_length=MAX_MIME_LENGTH)
    bytes: str | None = None
    uri: str | None = Field(default=None, max_length=MAX_URI_LENGTH)
    size: int | None = Field(default=None, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _accept_a2a_keys(cls, data: Any) -> Any:
        # The A2A spec spells it mimeType.
        if isinstance(data, dict) and "mimeType" in data and "mime_type" not in data:
            data = {**data, "mime_type": data["mimeType"]}
            data.pop("mimeType", None)
        return data

    @model_validator(mode="after")
    def _check(self) -> FileContent:
        if (self.bytes is None) == (self.uri is None):
            raise ValueError("A file needs exactly one of 'bytes' or 'uri'.")
        if self.bytes is not None:
            if self.bytes and not _is_base64(self.bytes):
                raise ValueError("File 'bytes' must be standard, padded base64.")
            self.size = _decoded_size(self.bytes)
        if self.uri is not None and (
            not self.uri.strip() or _CONTROL.search(self.uri) is not None
        ):
            raise ValueError("File 'uri' is empty or contains control characters.")
        if self.mime_type is not None and _CONTROL.search(self.mime_type):
            raise ValueError("File 'mime_type' contains control characters.")
        self.name = _safe_name(self.name)
        return self

    # ── Construction ──────────────────────────────────────────────────────────

    @classmethod
    def from_bytes(
        cls,
        data: builtins.bytes,
        name: str | None = None,
        mime_type: str | None = None,
    ) -> FileContent:
        """An inline file from raw bytes."""
        if mime_type is None and name:
            mime_type = _guess_mime(name)[0]
        return cls(
            name=name,
            mime_type=mime_type or "application/octet-stream",
            bytes=base64.b64encode(data).decode("ascii"),
        )

    @classmethod
    def from_path(
        cls,
        path: str | os.PathLike[str],
        name: str | None = None,
        mime_type: str | None = None,
        max_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ) -> FileContent:
        """
        An inline file read from disk, refusing anything over max_bytes
        (checked before reading).
        """
        size = os.path.getsize(path)
        if size > max_bytes:
            raise ValueError(
                f"{os.fspath(path)!r} is {size} bytes, over the {max_bytes}-byte "
                "inline limit; send large files as a URI instead."
            )
        with open(path, "rb") as fh:
            data = fh.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"{os.fspath(path)!r} grew past {max_bytes} bytes.")
        return cls.from_bytes(
            data, name=name or os.path.basename(os.fspath(path)), mime_type=mime_type
        )

    @classmethod
    def from_uri(
        cls, uri: str, name: str | None = None, mime_type: str | None = None
    ) -> FileContent:
        """A file passed by reference."""
        if mime_type is None and name:
            mime_type = _guess_mime(name)[0]
        return cls(name=name, mime_type=mime_type, uri=uri)

    # ── Reading ───────────────────────────────────────────────────────────────

    @property
    def is_inline(self) -> bool:
        return self.bytes is not None

    def read_bytes(self, max_bytes: int = DEFAULT_MAX_FILE_BYTES) -> builtins.bytes:
        """
        Decode an inline file.

        Raises:
            ValueError: The file is a URI (use fetch()), or is over max_bytes
                        (checked before decoding).
        """
        if self.bytes is None:
            raise ValueError("This file is a URI; use await file.fetch(policy).")
        size = _decoded_size(self.bytes)
        if size > max_bytes:
            raise ValueError(f"File is {size} bytes, over the {max_bytes}-byte limit.")
        try:
            return base64.b64decode(self.bytes, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("File 'bytes' is not valid base64.") from exc

    async def fetch(self, policy: FetchPolicy | None = None) -> builtins.bytes:
        """
        The file's bytes: decoded if inline, otherwise downloaded under
        `policy` (default FetchPolicy(): https only, public addresses only,
        no redirects, 25 MiB cap).
        """
        from nexus_a2a.files import FetchPolicy, fetch_uri

        policy = policy or FetchPolicy()
        if self.bytes is not None:
            return self.read_bytes(max_bytes=policy.max_bytes)
        assert self.uri is not None
        return await fetch_uri(self.uri, policy)


class File(FileContent):
    """
    Shorthand for building a file, mainly as an agent's return value:

        return File(pdf_bytes, name="report.pdf", mime_type="application/pdf")
        return File(uri="https://files.example.com/q3.csv", mime_type="text/csv")
        return ["Here is the chart", File(png, name="chart.png")]
    """

    def __init__(
        self,
        data: builtins.bytes | None = None,
        /,
        **kwargs: Any,
    ) -> None:
        if data is not None:
            if "bytes" in kwargs or "uri" in kwargs:
                raise TypeError("Pass raw data positionally, or bytes=/uri=, not both.")
            name = kwargs.get("name")
            if not kwargs.get("mime_type") and name:
                kwargs["mime_type"] = _guess_mime(name)[0]
            kwargs.setdefault("mime_type", None)
            if not kwargs["mime_type"]:
                kwargs["mime_type"] = "application/octet-stream"
            kwargs["bytes"] = base64.b64encode(data).decode("ascii")
        super().__init__(**kwargs)


# ── Content building blocks ───────────────────────────────────────────────────


class Part(BaseModel):
    """
    The smallest unit of content inside a Message or Artifact.
    Every piece of data — text, JSON payload, file reference — is a Part.

    Examples:
        Part(type=PartType.TEXT, content="Hello, agent!")
        Part(type=PartType.JSON, content={"query": "AI papers 2025"})
        Part(type=PartType.FILE, file=FileContent.from_uri("https://example.com/doc.pdf"))
        Part.from_file(FileContent.from_path("report.pdf"))

    File parts (2.2): `file` holds a FileContent. For compatibility with 2.1
    peers, `content` mirrors it — the URI, or the base64 for inline files —
    and a 2.1-style `Part(type=FILE, content="https://...")` is turned into
    `file` when it is loaded. Parts in the A2A specification's shape
    (`{"kind": "text" | "data" | "file", ...}`) are accepted too.
    """

    type: PartType
    content: Any = Field(
        default=None, description="The actual payload — string, dict, or URL."
    )
    mime_type: str | None = Field(
        default=None,
        max_length=MAX_MIME_LENGTH,
        description="MIME type hint — mainly used when type=FILE.",
    )
    file: FileContent | None = Field(
        default=None, description="The file, for type=FILE parts (2.2)."
    )

    @model_validator(mode="before")
    @classmethod
    def _normalise(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if "kind" in data and "type" not in data:
            data = _from_a2a_part(data)
        if (
            str(data.get("type")) in ("file", "PartType.FILE")
            or data.get("type") is PartType.FILE
        ):
            data = _normalise_file_part(data)
        return data

    @model_validator(mode="after")
    def _check(self) -> Part:
        if self.file is not None:
            if self.type != PartType.FILE:
                raise ValueError("Only type='file' parts can carry 'file'.")
            # One declared type: limits check file.mime_type, while 2.1
            # code reads part.mime_type, so they must not disagree.
            if (
                self.mime_type
                and self.file.mime_type
                and _base_mime(self.mime_type) != _base_mime(self.file.mime_type)
            ):
                raise ValueError(
                    "Part 'mime_type' and file 'mime_type' disagree; send one type."
                )
            # 2.1 peers read content and mime_type.
            self.content = (
                self.file.uri if self.file.uri is not None else self.file.bytes
            )
            self.mime_type = self.mime_type or self.file.mime_type
            if self.file.mime_type is None and self.mime_type:
                self.file.mime_type = self.mime_type
        if self.content is None:
            raise ValueError("Part.content must not be None.")
        return self

    @model_serializer(mode="wrap")
    def _serialise(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        # Inline bytes already travel in `content` (for 2.1 peers); do not send
        # them twice. A loader rebuilds file.bytes from content.
        if isinstance(data, dict):
            file = data.get("file")
            if isinstance(file, dict) and file.get("bytes") is not None:
                data["file"] = {k: v for k, v in file.items() if k != "bytes"}
                data["file"]["inline"] = True
            elif file is None:
                data.pop("file", None)
        return data

    @classmethod
    def from_file(cls, file: FileContent) -> Part:
        """A file part."""
        return cls(type=PartType.FILE, file=file)


def _from_a2a_part(data: dict[str, Any]) -> dict[str, Any]:
    """A2A spec part -> nexus part dict."""
    kind = data.get("kind")
    if kind == "text":
        return {"type": "text", "content": data.get("text")}
    if kind == "data":
        return {"type": "json", "content": data.get("data")}
    if kind == "file":
        file = data.get("file")
        if not isinstance(file, dict):
            raise ValueError("A2A file part needs a 'file' object.")
        return {"type": "file", "file": dict(file)}
    raise ValueError(f"Unknown part kind {kind!r}.")


def _normalise_file_part(data: dict[str, Any]) -> dict[str, Any]:
    """
    Fill `file` for a file part from whatever shape it arrived in:
    a full `file` object, a 2.2 `file` whose bytes ride in `content`, or a
    2.1 part with only `content` (+ `mime_type`).
    """
    data = dict(data)
    content = data.get("content")
    file = data.get("file")
    if isinstance(file, FileContent):
        return data
    if isinstance(file, dict):
        file = dict(file)
        if "mimeType" in file:
            file["mime_type"] = file.pop("mimeType")
        inline = file.pop("inline", None)
        if (
            file.get("bytes") is None
            and file.get("uri") is None
            and isinstance(content, str)
        ):
            if inline or not _URI.match(content):
                file["bytes"] = content
            else:
                file["uri"] = content
        if file.get("mime_type") is None:
            file["mime_type"] = data.get("mime_type")
        data["file"] = file
        return data
    # 2.1 shape: content only.
    if isinstance(content, str) and content:
        if _URI.match(content):
            data["file"] = {"uri": content, "mime_type": data.get("mime_type")}
        else:
            strict = _loose_base64(content)
            if strict is not None:
                data["content"] = strict
                data["file"] = {"bytes": strict, "mime_type": data.get("mime_type")}
    return data


def _base_mime(value: str) -> str:
    return value.split(";", 1)[0].strip().lower()


class Message(BaseModel):
    """
    One turn of communication between a client and an agent.
    A task is made up of one or more Messages going back and forth.

    Example:
        Message(
            role=MessageRole.USER,
            parts=[Part(type=PartType.TEXT, content="Summarise this article.")],
        )
    """

    id: str = Field(default_factory=_new_id)
    role: MessageRole
    parts: list[Part] = Field(min_length=1)
    created_at: datetime = Field(default_factory=_utcnow)

    model_config = {"use_enum_values": True}

    # ── Convenience constructors ──────────────────────────────────────────────

    @classmethod
    def user_text(cls, text: str) -> Message:
        """Shortcut: create a plain-text user message."""
        return cls(
            role=MessageRole.USER,
            parts=[Part(type=PartType.TEXT, content=text)],
        )

    @classmethod
    def agent_text(cls, text: str) -> Message:
        """Shortcut: create a plain-text agent reply."""
        return cls(
            role=MessageRole.AGENT,
            parts=[Part(type=PartType.TEXT, content=text)],
        )

    @classmethod
    def user_data(cls, data: dict[str, Any] | list[Any]) -> Message:
        """Shortcut: a user message carrying structured data (a JSON part)."""
        return cls(
            role=MessageRole.USER, parts=[Part(type=PartType.JSON, content=data)]
        )

    def text(self) -> str:
        """
        Extract all TEXT parts and join them into a single string.
        Useful for simple agents that only deal with plain text.
        """
        return " ".join(str(p.content) for p in self.parts if p.type == PartType.TEXT)

    def files(self) -> list[FileContent]:
        """Every file attached to this message, in order."""
        return _files_of(self.parts)

    def data(self) -> Any:
        """
        The structured data in this message's JSON parts: the dicts merged
        (later keys win), a single non-dict value as is, or None if there is
        none.
        """
        return _data_of(self.parts)

    def with_file(
        self,
        source: builtins.bytes | str | os.PathLike[str] | FileContent,
        *,
        name: str | None = None,
        mime_type: str | None = None,
        max_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ) -> Message:
        """
        A copy of this message with a file attached inline.

        `source` is raw bytes, a path (read and size-checked before reading;
        MIME type guessed from the name), or a FileContent.
        """
        if isinstance(source, FileContent):
            file = source
        elif isinstance(source, builtins.bytes | bytearray):
            if len(source) > max_bytes:
                raise ValueError(
                    f"File is {len(source)} bytes, over the {max_bytes}-byte inline "
                    "limit; use with_file_uri() for large files."
                )
            file = FileContent.from_bytes(builtins.bytes(source), name, mime_type)
        else:
            file = FileContent.from_path(source, name, mime_type, max_bytes=max_bytes)
        return self.model_copy(update={"parts": [*self.parts, Part.from_file(file)]})

    def with_file_uri(
        self, uri: str, *, name: str | None = None, mime_type: str | None = None
    ) -> Message:
        """A copy of this message with a file attached by reference."""
        file = FileContent.from_uri(uri, name=name, mime_type=mime_type)
        return self.model_copy(update={"parts": [*self.parts, Part.from_file(file)]})

    def with_data(self, data: dict[str, Any] | list[Any]) -> Message:
        """A copy of this message with a JSON part added."""
        part = Part(type=PartType.JSON, content=data)
        return self.model_copy(update={"parts": [*self.parts, part]})


class Artifact(BaseModel):
    """
    An immutable output produced by an agent when a task completes.
    Unlike Messages (which are conversational), Artifacts are final results
    — documents, structured data, files.

    Example:
        Artifact(
            name="summary",
            description="Summarised article",
            parts=[Part(type=PartType.TEXT, content="The article discusses...")],
        )
    """

    id: str = Field(default_factory=_new_id)
    name: str = Field(min_length=1, max_length=128)
    description: str | None = None
    parts: list[Part] = Field(min_length=1)
    created_at: datetime = Field(default_factory=_utcnow)

    def files(self) -> list[FileContent]:
        """Every file in this artifact, in order."""
        return _files_of(self.parts)

    def data(self) -> Any:
        """The structured data in this artifact's JSON parts (see Message.data)."""
        return _data_of(self.parts)


def _files_of(parts: list[Part]) -> list[FileContent]:
    return [p.file for p in parts if p.type == PartType.FILE and p.file is not None]


def _data_of(parts: list[Part]) -> Any:
    values = [p.content for p in parts if p.type == PartType.JSON]
    if not values:
        return None
    if all(isinstance(v, dict) for v in values):
        merged: dict[str, Any] = {}
        for value in values:
            merged.update(value)
        return merged
    return values[0] if len(values) == 1 else values


# ── Control signal ────────────────────────────────────────────────────────────


@dataclass
class NeedsInput:
    """
    Returned from an agent's run() to pause a task and ask the caller for more.

    The task moves to INPUT_REQUIRED instead of COMPLETED, and the prompt is
    appended to its history. The caller answers by sending another message
    against the SAME task id, which resumes run() with the full history:

        class Planner:
            async def run(self, task: Task):
                if len(task.history) == 1:
                    return NeedsInput("What is your budget?")
                budget = task.history[-1].text()
                return f"Plan for {budget}"

    This is a control signal, not wire data — it never leaves the process. The
    client sees a Task in INPUT_REQUIRED whose last message is the prompt.

    Prefer this over InputHandler.wait_for_input() for anything served over
    HTTP: it holds no connection open and survives a restart, because the whole
    conversation lives in the task store rather than in a parked coroutine.
    """

    prompt: Message | str

    def as_message(self) -> Message:
        """Return the prompt as an agent Message, wrapping a bare string."""
        if isinstance(self.prompt, Message):
            return self.prompt
        return Message.agent_text(str(self.prompt))


class PushNotificationConfig(BaseModel):
    """
    Where an agent should POST updates for a task, and how the receiver can
    tell the delivery is genuine.

    Registered per task, either with the message that creates it or later via
    tasks/pushNotificationConfig/set. Useful when the caller will not sit and
    wait — a long task, a mobile client, a serverless function that cannot
    hold a connection open, or a task that pauses at INPUT_REQUIRED and needs
    to tell somebody.

    Fields:
        url:   Endpoint the agent POSTs to. Must be http or https, and must not
               resolve to a private or loopback address unless the server was
               configured to allow it.
        token: Opaque value echoed back in every delivery, so the receiver can
               tie a callback to the request that asked for it. Never logged.
    """

    url: str = Field(min_length=1)
    token: str | None = None


# ── Primary model ─────────────────────────────────────────────────────────────


class Task(BaseModel):
    """
    The core unit of work in A2A — a stateful, trackable job
    assigned to a remote agent.

    Created by the TaskManager when a client sends a message.
    Progresses through TaskState until it reaches a terminal state.

    Example:
        task = Task.create(
            skill_id="web_search",
            initial_message=Message.user_text("Find AI papers from 2025"),
        )
    """

    # Identity
    id: str = Field(default_factory=_new_id)
    context_id: str = Field(
        default_factory=_new_id,
        description="Groups related tasks together in one conversation context.",
    )
    skill_id: str | None = Field(
        default=None,
        description="Which agent skill this task targets.",
    )

    # State
    state: TaskState = Field(default=TaskState.SUBMITTED)
    error: str | None = Field(
        default=None,
        description="Human-readable error message — populated when state=FAILED.",
    )

    # Content
    history: list[Message] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)

    # Timestamps
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)

    # Access control
    owner: str | None = Field(
        default=None,
        description=(
            "Verified identity of the caller that created the task. When set, "
            "only that caller may read, cancel, continue or re-target it. "
            "Server-side only: never sent on the wire."
        ),
    )

    model_config = {"use_enum_values": False}  # keep enum objects, not raw strings

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def create(
        cls,
        initial_message: Message,
        skill_id: str | None = None,
        context_id: str | None = None,
        owner: str | None = None,
    ) -> Task:
        """
        Create a new Task in SUBMITTED state with an initial user message.

        Args:
            initial_message: The first Message from the client.
            skill_id:        Optional skill this task targets.
            context_id:      Optional context ID to group related tasks.
            owner:           Verified caller identity, for access control.
        """
        return cls(
            skill_id=skill_id,
            context_id=context_id or _new_id(),
            state=TaskState.SUBMITTED,
            history=[initial_message],
            owner=owner,
        )

    # ── State transitions ─────────────────────────────────────────────────────

    # Valid transitions: which states can move to which
    _TRANSITIONS: dict[TaskState, set[TaskState]] = {
        TaskState.SUBMITTED: {TaskState.WORKING, TaskState.CANCELLED},
        TaskState.WORKING: {
            TaskState.COMPLETED,
            TaskState.FAILED,
            TaskState.INPUT_REQUIRED,
            TaskState.CANCELLED,
        },
        TaskState.INPUT_REQUIRED: {
            TaskState.WORKING,
            TaskState.FAILED,
            TaskState.CANCELLED,
        },
        TaskState.COMPLETED: set(),  # terminal
        TaskState.FAILED: set(),  # terminal
        TaskState.CANCELLED: set(),  # terminal
    }

    def transition(self, new_state: TaskState, error: str | None = None) -> None:
        """
        Move the task to a new state, validating the transition is legal.

        Args:
            new_state: The state to move to.
            error:     Required when transitioning to FAILED.

        Raises:
            ValueError: If the transition is not allowed.
        """
        allowed = self._TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            raise ValueError(
                f"Cannot transition task {self.id!r} "
                f"from {self.state.value!r} to {new_state.value!r}. "
                f"Allowed: {[s.value for s in allowed]}"
            )
        if new_state == TaskState.FAILED and not error:
            raise ValueError(
                "Must provide an error message when transitioning to FAILED."
            )

        self.state = new_state
        self.error = error
        self.updated_at = _utcnow()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def add_message(self, message: Message) -> None:
        """Append a message to the task's conversation history."""
        self.history.append(message)
        self.updated_at = _utcnow()

    def add_artifact(self, artifact: Artifact) -> None:
        """Attach a completed output artifact to this task."""
        self.artifacts.append(artifact)
        self.updated_at = _utcnow()

    def is_done(self) -> bool:
        """Return True if the task has reached a terminal state."""
        return self.state.is_terminal

    def latest_message(self) -> Message | None:
        """Return the most recent message in history, or None if empty."""
        return self.history[-1] if self.history else None
