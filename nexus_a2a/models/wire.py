"""
nexus_a2a/models/wire.py

Part encodings on the wire (nexus-a2a 2.2).

Two shapes exist:

    "nexus"  — nexus-a2a's own: {"type", "content", "mime_type", "file"?}.
               The default in 2.x; what every 2.1 peer understands.
    "a2a"    — the A2A specification's part shape:
               {"kind": "text", "text"} / {"kind": "data", "data"} /
               {"kind": "file", "file": {"name", "mimeType", "bytes" | "uri"}}

Reading accepts both everywhere (Part's validator). Writing uses one, chosen
per server (A2AServer(wire_format=...)) and per client
(A2AHttpClient(wire_format=...)). Only parts change shape; the envelope
around them (task, message, artifact fields) is the same in both.
"""

from __future__ import annotations

from typing import Any, Literal

WireFormat = Literal["nexus", "a2a"]
WIRE_FORMATS: tuple[str, ...] = ("nexus", "a2a")


def check_wire_format(value: str) -> WireFormat:
    """Validate a wire_format setting."""
    if value not in WIRE_FORMATS:
        raise ValueError(f"wire_format must be one of {WIRE_FORMATS}, got {value!r}")
    return value  # type: ignore[return-value]


def part_to_a2a(part: dict[str, Any]) -> dict[str, Any]:
    """One nexus-shaped part dict (as Part.model_dump gives it) -> A2A shape."""
    kind = part.get("type")
    if kind == "text":
        return {"kind": "text", "text": part.get("content")}
    if kind == "json":
        return {"kind": "data", "data": part.get("content")}
    if kind == "file":
        if not part.get("file"):
            # A 2.1 file part with opaque content cannot be expressed as an
            # A2A file; send its content as text rather than invalid bytes.
            return {"kind": "text", "text": str(part.get("content", ""))}
        file = dict(part.get("file") or {})
        out: dict[str, Any] = {}
        if file.get("name") is not None:
            out["name"] = file["name"]
        mime = file.get("mime_type") or part.get("mime_type")
        if mime is not None:
            out["mimeType"] = mime
        if file.get("uri") is not None:
            out["uri"] = file["uri"]
        else:
            # Inline bytes travel in `content` in the nexus shape.
            out["bytes"] = part.get("content")
        return {"kind": "file", "file": out}
    return part


def to_wire(data: Any, wire_format: WireFormat = "nexus") -> Any:
    """
    Re-shape every part inside a dumped task / message / artifact (or a list
    of them) for the given wire format. "nexus" returns `data` unchanged.
    """
    if wire_format == "nexus":
        return data
    return _convert(data)


def _convert(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key == "parts" and isinstance(item, list):
                out[key] = [
                    part_to_a2a(p) if isinstance(p, dict) and "type" in p else p
                    for p in item
                ]
            else:
                out[key] = _convert(item)
        return out
    if isinstance(value, list):
        return [_convert(item) for item in value]
    return value


__all__ = ["WIRE_FORMATS", "WireFormat", "check_wire_format", "part_to_a2a", "to_wire"]
