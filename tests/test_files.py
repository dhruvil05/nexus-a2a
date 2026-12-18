"""
tests/test_files.py

File support (nexus-a2a 2.2): the FileContent model and 2.1 compatibility,
the A2A wire shape, inbound limits, the safe URI fetcher, typed streaming,
server/client wiring, the dashboard file view, adapters and config.
"""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx
import pytest
import respx
from starlette.testclient import TestClient

from nexus_a2a import (
    A2AServer,
    FetchPolicy,
    File,
    FileContent,
    FileFetchError,
    FileLimits,
    FileRejectedError,
    agent,
    fetch_uri,
)
from nexus_a2a.config import ConfigError, NexusConfig
from nexus_a2a.core.a2a_server import _interpret_output
from nexus_a2a.files import check_file_parts, sniff_matches
from nexus_a2a.models.task import Message, Part, PartType, Task
from nexus_a2a.models.wire import part_to_a2a, to_wire
from nexus_a2a.security.middleware import SecurityMiddleware
from nexus_a2a.transport.http_client import A2AHttpClient

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 40
PDF = b"%PDF-1.7\n" + b"x" * 40
PUBLIC_IP = "93.184.216.34"


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


# ── Model ─────────────────────────────────────────────────────────────────────


class TestFileContent:
    def test_exactly_one_of_bytes_or_uri(self):
        with pytest.raises(ValueError):
            FileContent()
        with pytest.raises(ValueError):
            FileContent(bytes=b64(b"x"), uri="https://h/x")

    def test_bytes_must_be_strict_base64(self):
        with pytest.raises(ValueError, match="base64"):
            FileContent(bytes="not base64!")

    def test_size_computed_and_not_trusted(self):
        f = FileContent(bytes=b64(b"hello"), size=999)
        assert f.size == 5

    @pytest.mark.parametrize(
        ("raw", "safe"),
        [
            ("../../etc/passwd", "_.._etc_passwd"),
            ("a\\b.txt", "a_b.txt"),
            ("nul\x00.txt", "nul.txt"),
            (".hidden", "hidden"),
            ("x" * 300, "x" * 255),
        ],
    )
    def test_names_are_sanitised(self, raw, safe):
        assert FileContent(bytes="", name=raw).name == safe

    def test_uri_with_control_characters_rejected(self):
        with pytest.raises(ValueError, match="control"):
            FileContent(uri="https://h/x\r\nX: y")

    def test_from_path_checks_size_before_reading(self, tmp_path):
        big = tmp_path / "big.bin"
        big.write_bytes(b"0" * 2000)
        with pytest.raises(ValueError, match="inline limit"):
            FileContent.from_path(big, max_bytes=1000)
        small = tmp_path / "doc.pdf"
        small.write_bytes(PDF)
        f = FileContent.from_path(small)
        assert (f.name, f.mime_type, f.read_bytes()) == (
            "doc.pdf",
            "application/pdf",
            PDF,
        )

    def test_read_bytes_limit_checked_before_decoding(self):
        f = FileContent(bytes=b64(b"0" * 100))
        with pytest.raises(ValueError, match="over the 10-byte"):
            f.read_bytes(max_bytes=10)

    def test_read_bytes_on_uri_explains(self):
        with pytest.raises(ValueError, match="fetch"):
            FileContent(uri="https://h/x").read_bytes()

    def test_file_shorthand(self):
        f = File(PDF, name="r.pdf")
        assert f.mime_type == "application/pdf" and f.read_bytes() == PDF
        assert File(b"x").mime_type == "application/octet-stream"
        assert File(uri="https://h/a.csv", mime_type="text/csv").uri
        with pytest.raises(TypeError):
            File(b"x", uri="https://h/x")


class TestPartCompatibility:
    def test_21_uri_part_normalised(self):
        p = Part(
            type=PartType.FILE, content="https://h/a.pdf", mime_type="application/pdf"
        )
        assert p.file.uri == "https://h/a.pdf" and p.content == "https://h/a.pdf"
        assert p.file.mime_type == "application/pdf"

    def test_21_base64_part_normalised(self):
        p = Part(type=PartType.FILE, content=b64(PDF), mime_type="application/pdf")
        assert p.file.read_bytes() == PDF

    def test_21_opaque_content_still_loads(self):
        p = Part(type=PartType.FILE, content="some id, not a url")
        assert p.file is None and p.content == "some id, not a url"
        assert Message(role="user", parts=[p]).files() == []

    def test_inline_bytes_sent_once(self):
        p = Part.from_file(FileContent.from_bytes(PDF, name="r.pdf"))
        dumped = p.model_dump(mode="json")
        assert dumped["content"] == b64(PDF)
        assert "bytes" not in dumped["file"] and dumped["file"]["inline"] is True
        assert Part.model_validate(dumped).file.read_bytes() == PDF

    def test_text_parts_unchanged_on_the_wire(self):
        dumped = Part(type=PartType.TEXT, content="hi").model_dump(mode="json")
        assert dumped == {"type": "text", "content": "hi", "mime_type": None}

    def test_task_round_trip_through_json(self):
        msg = Message.user_text("x").with_file(PNG, name="a.png")
        task = Task.model_validate_json(
            Task.create(initial_message=msg).model_dump_json()
        )
        assert task.history[0].files()[0].read_bytes() == PNG

    def test_text_part_without_content_still_rejected(self):
        with pytest.raises(ValueError):
            Part(type=PartType.TEXT)

    def test_file_field_only_on_file_parts(self):
        with pytest.raises(ValueError):
            Part(type=PartType.TEXT, content="x", file=FileContent(uri="https://h/x"))


class TestMessageHelpers:
    def test_with_file_variants(self, tmp_path):
        path = tmp_path / "chart.png"
        path.write_bytes(PNG)
        msg = (
            Message.user_text("look")
            .with_file(path)
            .with_file(PDF, name="r.pdf")
            .with_file_uri("https://h/q3.csv", mime_type="text/csv")
        )
        names = [f.name for f in msg.files()]
        assert names == ["chart.png", "r.pdf", None]
        assert msg.files()[2].uri == "https://h/q3.csv"
        assert msg.text() == "look"

    def test_with_file_returns_copy(self):
        base = Message.user_text("x")
        base.with_file(b"y")
        assert len(base.parts) == 1

    def test_with_file_bytes_limit(self):
        with pytest.raises(ValueError, match="inline"):
            Message.user_text("x").with_file(b"0" * 20, max_bytes=10)

    def test_data(self):
        msg = Message.user_data({"a": 1}).with_data({"b": 2})
        assert msg.data() == {"a": 1, "b": 2}
        assert Message.user_text("x").data() is None
        assert Message.user_data([1, 2]).data() == [1, 2]


# ── Wire format ───────────────────────────────────────────────────────────────


class TestWireFormat:
    def test_part_to_a2a(self):
        assert part_to_a2a({"type": "text", "content": "t"}) == {
            "kind": "text",
            "text": "t",
        }
        assert part_to_a2a({"type": "json", "content": {"a": 1}}) == {
            "kind": "data",
            "data": {"a": 1},
        }
        inline = Part.from_file(FileContent.from_bytes(PNG, name="a.png")).model_dump(
            mode="json"
        )
        assert part_to_a2a(inline) == {
            "kind": "file",
            "file": {"name": "a.png", "mimeType": "image/png", "bytes": b64(PNG)},
        }
        link = Part.from_file(FileContent.from_uri("https://h/a.pdf", name="a.pdf"))
        assert part_to_a2a(link.model_dump(mode="json"))["file"] == {
            "name": "a.pdf",
            "mimeType": "application/pdf",
            "uri": "https://h/a.pdf",
        }

    def test_round_trip_through_a2a_shape(self):
        msg = (
            Message.user_text("x")
            .with_file(PNG, name="a.png")
            .with_data({"k": 1})
            .with_file_uri("https://h/a.pdf")
        )
        wire = to_wire(msg.model_dump(mode="json"), "a2a")
        assert [p["kind"] for p in wire["parts"]] == ["text", "file", "data", "file"]
        back = Message.model_validate(wire)
        assert back.files()[0].read_bytes() == PNG
        assert back.data() == {"k": 1}
        assert back.files()[1].uri == "https://h/a.pdf"

    def test_nexus_shape_is_unchanged(self):
        dumped = Message.user_text("x").model_dump(mode="json")
        assert to_wire(dumped, "nexus") is dumped

    def test_unknown_kind_rejected(self):
        with pytest.raises(ValueError):
            Part.model_validate({"kind": "video"})


# ── Limits ────────────────────────────────────────────────────────────────────


def _msg_with(*files: FileContent) -> Message:
    msg = Message.user_text("x")
    for f in files:
        msg = msg.with_file(f)
    return msg


class TestFileLimits:
    def test_size_from_encoded_length(self):
        big = FileContent(bytes=b64(b"0" * 3000))
        with pytest.raises(FileRejectedError, match="inline limit"):
            check_file_parts(_msg_with(big), FileLimits(max_file_bytes=1000))

    def test_max_files(self):
        files = [FileContent.from_bytes(b"x") for _ in range(3)]
        with pytest.raises(FileRejectedError, match="more than 2"):
            check_file_parts(_msg_with(*files), FileLimits(max_files=2))

    def test_allowed_types(self):
        limits = FileLimits(allowed_mime_types=("image/*", "application/pdf"))
        check_file_parts(_msg_with(FileContent.from_bytes(PNG, "a.png")), limits)
        check_file_parts(_msg_with(FileContent.from_bytes(PDF, "a.pdf")), limits)
        with pytest.raises(FileRejectedError, match="not allowed"):
            check_file_parts(_msg_with(FileContent.from_bytes(b"x", "a.exe")), limits)
        with pytest.raises(FileRejectedError):
            check_file_parts(_msg_with(FileContent(bytes=b64(b"x"))), limits)

    def test_verify_mime(self):
        limits = FileLimits(verify_mime=True)
        check_file_parts(
            _msg_with(FileContent.from_bytes(PNG, mime_type="image/png")), limits
        )
        spoofed = FileContent.from_bytes(
            b"MZ\x90\x00" + b"\x00" * 40, mime_type="image/png"
        )
        with pytest.raises(FileRejectedError, match="does not match"):
            check_file_parts(_msg_with(spoofed), limits)
        # Unknown formats cannot be checked, so they pass.
        check_file_parts(
            _msg_with(FileContent.from_bytes(b"a,b\n", mime_type="text/csv")), limits
        )

    def test_sniff(self):
        assert sniff_matches("image/png", PNG) is True
        assert sniff_matches("application/pdf", PNG) is False
        assert sniff_matches("text/plain", b"hi") is None
        assert sniff_matches("image/webp", b"RIFF\x00\x00\x00\x00WEBPVP8") is True

    def test_hook(self):
        def scanner(file: FileContent) -> None:
            if b"EICAR" in file.read_bytes():
                raise ValueError("malware signature")

        limits = FileLimits(hook=scanner)
        check_file_parts(_msg_with(FileContent.from_bytes(b"clean")), limits)
        with pytest.raises(FileRejectedError, match="malware"):
            check_file_parts(_msg_with(FileContent.from_bytes(b"EICAR")), limits)


# ── Server and client ─────────────────────────────────────────────────────────

SKILLS = [{"id": "files", "name": "Files", "description": "Echo files."}]


@agent(
    name="FileEcho",
    description="Echoes files.",
    skills=SKILLS,
    url="http://127.0.0.1:8010",
)
class FileEcho:
    async def run(self, task: Task):
        msg = task.latest_message()
        files = msg.files() if msg else []
        names = ", ".join(f.name or "?" for f in files)
        out: list[Any] = [f"got {len(files)}: {names}"]
        for f in files:
            if f.is_inline:
                out.append(
                    File(f.read_bytes(), name=f"echo-{f.name}", mime_type=f.mime_type)
                )
        if msg and msg.data():
            out.append({"echo": msg.data()})
        return out


@agent(
    name="FileStreamer",
    description="Streams mixed chunks.",
    skills=SKILLS,
    url="http://127.0.0.1:8011",
    streaming=True,
)
class FileStreamer:
    async def run(self, task: Task):
        yield "text "
        yield {"k": 1}
        yield File(PNG, name="a.png")
        yield File(b"0" * (600 * 1024), name="big.bin")


def _send(client: TestClient, message: dict[str, Any], method: str = "message/send"):
    return client.post(
        "/",
        json={
            "jsonrpc": "2.0",
            "id": "1",
            "method": method,
            "params": {"message": message},
        },
    )


class TestServer:
    def test_files_in_and_out_nexus_shape(self):
        client = TestClient(A2AServer(FileEcho).app)
        msg = Message.user_text("hi").with_file(PNG, name="a.png").with_data({"q": 1})
        result = _send(client, msg.model_dump(mode="json")).json()["result"]
        task = Task.model_validate(result)
        parts = task.artifacts[0].parts
        assert parts[0].content == "got 1: a.png"
        assert task.artifacts[0].files()[0].read_bytes() == PNG
        assert task.artifacts[0].files()[0].name == "echo-a.png"
        assert task.artifacts[0].data() == {"echo": {"q": 1}}

    def test_a2a_shaped_request_accepted_by_default_server(self):
        client = TestClient(A2AServer(FileEcho).app)
        wire = to_wire(
            Message.user_text("hi")
            .with_file(PDF, name="r.pdf")
            .model_dump(mode="json"),
            "a2a",
        )
        result = _send(client, wire).json()["result"]
        assert result["artifacts"][0]["parts"][0]["content"] == "got 1: r.pdf"

    def test_a2a_server_writes_a2a_parts(self):
        client = TestClient(A2AServer(FileEcho, wire_format="a2a").app)
        msg = Message.user_text("hi").with_file(PNG, name="a.png")
        result = _send(client, msg.model_dump(mode="json")).json()["result"]
        kinds = [p["kind"] for p in result["artifacts"][0]["parts"]]
        assert kinds == ["text", "file"]
        assert Task.model_validate(result).artifacts[0].files()[0].read_bytes() == PNG

    def test_card_advertises_files(self):
        card = (
            TestClient(A2AServer(FileEcho, wire_format="a2a").app)
            .get("/.well-known/agent-card.json")
            .json()
        )
        assert card["capabilities"]["files"] is True
        assert card["capabilities"]["wireFormat"] == "a2a"

    def test_invalid_wire_format(self):
        with pytest.raises(ValueError):
            A2AServer(FileEcho, wire_format="xml")

    def test_oversized_file_refused_400(self):
        client = TestClient(
            A2AServer(
                FileEcho,
                security=SecurityMiddleware(file_limits=FileLimits(max_file_bytes=10)),
            ).app
        )
        msg = Message.user_text("x").with_file(b"0" * 100)
        resp = _send(client, msg.model_dump(mode="json"))
        assert resp.status_code == 400
        assert "inline limit" in resp.json()["detail"]

    def test_default_limits_apply_without_validator(self):
        client = TestClient(A2AServer(FileEcho).app)
        msg = Message.user_text("x")
        for _ in range(11):
            msg = msg.with_file(b"x")
        assert _send(client, msg.model_dump(mode="json")).status_code == 400

    def test_streaming_chunks_are_typed(self):
        client = TestClient(A2AServer(FileStreamer).app)
        resp = _send(
            client, Message.user_text("go").model_dump(mode="json"), "message/stream"
        )
        chunks = [
            json.loads(line[6:])
            for line in resp.text.splitlines()
            if line.startswith("data: ") and '"artifact_chunk"' in line
        ]
        data = chunks
        kinds = [d["kind"] for d in data]
        assert kinds == ["text", "data", "file", "file"]
        assert all(isinstance(d["content"], str) for d in data)  # 2.1 clients
        assert data[1]["data"] == {"k": 1}
        assert data[2]["content"] == b64(PNG)  # bytes sent once, as in a Part
        assert "bytes" not in data[2]["file"] and data[2]["file"]["inline"]
        assert "bytes" not in data[3]["file"] and data[3]["file"]["bytes_omitted"]

    def test_interpret_output_lists(self):
        artifact, _, _ = _interpret_output(["a", File(b"x", name="f.bin"), {"k": 1}])
        assert [p.type for p in artifact.parts] == [
            PartType.TEXT,
            PartType.FILE,
            PartType.JSON,
        ]
        # Lists without files keep the 2.1 meaning: one JSON part.
        artifact, _, _ = _interpret_output(["a", "b"])
        assert artifact.parts[0].type == PartType.JSON
        artifact, _, _ = _interpret_output(b"raw")
        assert artifact.files()[0].mime_type == "application/octet-stream"


class TestClient_:
    async def test_client_writes_a2a_parts(self):
        with respx.mock() as router:
            route = router.post("http://peer.test/").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": "1",
                        "result": Task.create(
                            initial_message=Message.user_text("x")
                        ).model_dump(mode="json"),
                    },
                )
            )
            async with A2AHttpClient("http://peer.test", wire_format="a2a") as client:
                await client.send_message(
                    Message.user_text("x").with_file(PNG, name="a.png")
                )
        sent = json.loads(route.calls.last.request.content)
        assert [p["kind"] for p in sent["params"]["message"]["parts"]] == [
            "text",
            "file",
        ]

    @pytest.mark.parametrize(
        ("advertised", "expected"), [("a2a", "kind"), (None, "type")]
    )
    async def test_auto_reads_card_once(self, advertised, expected):
        card = {
            "name": "p",
            "description": "d",
            "url": "http://peer.test",
            "version": "1",
            "capabilities": {"wireFormat": advertised} if advertised else {},
            "skills": [],
        }
        result = Task.create(initial_message=Message.user_text("x")).model_dump(
            mode="json"
        )
        with respx.mock() as router:
            card_route = router.get(
                "http://peer.test/.well-known/agent-card.json"
            ).mock(return_value=httpx.Response(200, json=card))
            send = router.post("http://peer.test/").mock(
                return_value=httpx.Response(
                    200, json={"jsonrpc": "2.0", "id": "1", "result": result}
                )
            )
            async with A2AHttpClient("http://peer.test", wire_format="auto") as client:
                await client.send_message(Message.user_text("x"))
                await client.send_message(Message.user_text("y"))
        assert card_route.call_count == 1
        part = json.loads(send.calls.last.request.content)["params"]["message"][
            "parts"
        ][0]
        assert expected in part

    def test_invalid_client_wire_format(self):
        with pytest.raises(ValueError):
            A2AHttpClient("http://x", wire_format="xml")


# ── Fetching URIs ─────────────────────────────────────────────────────────────


@pytest.fixture
def public_dns(monkeypatch):
    async def fake(host: str) -> list[str]:
        return [PUBLIC_IP]

    monkeypatch.setattr("nexus_a2a.transport.webhook._resolve_host", fake)


class TestFetch:
    @pytest.mark.parametrize(
        "uri", ["http://h.example/x", "file:///etc/passwd", "ftp://h/x", "data:,x"]
    )
    async def test_schemes_refused_by_default(self, uri):
        with pytest.raises(FileFetchError, match="refusing"):
            await fetch_uri(uri)

    async def test_private_address_refused(self, monkeypatch):
        async def internal(host: str) -> list[str]:
            return ["169.254.169.254"]

        monkeypatch.setattr("nexus_a2a.transport.webhook._resolve_host", internal)
        with pytest.raises(FileFetchError, match="non-public"):
            await fetch_uri("https://metadata.example/latest")

    async def test_success_pinned_to_vetted_address(self, public_dns):
        with respx.mock() as router:
            route = router.get(f"https://{PUBLIC_IP}/r.pdf").mock(
                return_value=httpx.Response(
                    200, content=PDF, headers={"Content-Type": "application/pdf"}
                )
            )
            data = await fetch_uri("https://files.example/r.pdf")
        assert data == PDF
        assert route.calls.last.request.headers["host"] == "files.example"

    async def test_redirect_refused(self, public_dns):
        with respx.mock() as router:
            router.get(f"https://{PUBLIC_IP}/x").mock(
                return_value=httpx.Response(
                    302, headers={"Location": "http://169.254.169.254/"}
                )
            )
            with pytest.raises(FileFetchError, match="redirect"):
                await fetch_uri("https://files.example/x")

    async def test_size_caps(self, public_dns):
        with respx.mock() as router:
            router.get(f"https://{PUBLIC_IP}/declared").mock(
                return_value=httpx.Response(200, content=b"0" * 100)
            )

            async def endless():
                for _ in range(100):
                    yield b"0" * 100

            router.get(f"https://{PUBLIC_IP}/streamed").mock(
                return_value=httpx.Response(200, content=endless())
            )
            policy = FetchPolicy(max_bytes=50)
            with pytest.raises(FileFetchError, match="limit"):
                await fetch_uri("https://files.example/declared", policy)
            with pytest.raises(FileFetchError, match="limit"):
                await fetch_uri("https://files.example/streamed", policy)

    async def test_compressed_and_type_refused(self, public_dns):
        with respx.mock() as router:
            router.get(f"https://{PUBLIC_IP}/gz").mock(
                return_value=httpx.Response(
                    200, content=b"x", headers={"Content-Encoding": "gzip"}
                )
            )
            router.get(f"https://{PUBLIC_IP}/exe").mock(
                return_value=httpx.Response(
                    200,
                    content=b"x",
                    headers={"Content-Type": "application/x-msdownload"},
                )
            )
            with pytest.raises(FileFetchError, match="encoded"):
                await fetch_uri("https://files.example/gz")
            with pytest.raises(FileFetchError, match="not allowed"):
                await fetch_uri(
                    "https://files.example/exe",
                    FetchPolicy(allowed_mime_types=("image/*",)),
                )

    async def test_file_content_fetch(self, public_dns):
        assert await FileContent.from_bytes(PDF).fetch() == PDF
        with respx.mock() as router:
            router.get(f"https://{PUBLIC_IP}/r.pdf").mock(
                return_value=httpx.Response(200, content=PDF)
            )
            assert (
                await FileContent.from_uri("https://files.example/r.pdf").fetch() == PDF
            )

    async def test_error_does_not_leak_query_tokens(self):
        with pytest.raises(FileFetchError) as exc_info:
            await fetch_uri("ftp://h/x?token=hunter2")
        assert "hunter2" not in str(exc_info.value)


# ── Dashboard ─────────────────────────────────────────────────────────────────

TOKEN = "files-dashboard-token-0123456789"


def _dash(show_content: bool) -> tuple[A2AServer, TestClient, TestClient]:
    from nexus_a2a.core.agent_server import AgentServer
    from nexus_a2a.dashboard import Dashboard, DashboardConfig
    from nexus_a2a.network import AgentNetwork

    server = A2AServer(FileEcho)
    network = AgentNetwork(task_manager=server.tasks)
    dashboard = Dashboard(
        admin_token=TOKEN,
        server=server,
        network=network,
        config=DashboardConfig(show_content=show_content),
    )
    ops = AgentServer(network=network, admin_token=TOKEN, dashboard=dashboard)
    ui = TestClient(
        ops._app, base_url="http://127.0.0.1:9100", client=("127.0.0.1", 5000)
    )
    ui.headers["X-Admin-Token"] = TOKEN
    return server, TestClient(server.app), ui


class TestDashboard:
    def _task_with_files(self, agent_client: TestClient) -> str:
        msg = (
            Message.user_text("x")
            .with_file(PNG, name="a.png")
            .with_file(
                b'<svg onload="alert(1)"/>', name="x.svg", mime_type="image/svg+xml"
            )
            .with_file_uri(
                "https://u:p@files.example/q.csv?token=hunter2", name="q.csv"
            )
        )
        return _send(agent_client, msg.model_dump(mode="json")).json()["result"]["id"]

    def test_metadata_only_when_hidden(self):
        _, agent_client, ui = _dash(show_content=False)
        task_id = self._task_with_files(agent_client)
        body = ui.get(f"/ui/api/tasks/{task_id}").text
        assert b64(PNG) not in body and "hunter2" not in body and "u:p" not in body
        parts = json.loads(body)["history"][0]["parts"]
        png = parts[1]
        assert png["file"]["name"] == "a.png" and png["file"]["size"] == len(PNG)
        assert png["loc"] is None and png["preview"] is False
        assert ui.get(f"/ui/api/tasks/{task_id}/files/h0.1").status_code == 403

    def test_preview_and_download_when_shown(self):
        _, agent_client, ui = _dash(show_content=True)
        task_id = self._task_with_files(agent_client)
        detail = ui.get(f"/ui/api/tasks/{task_id}").json()
        parts = detail["history"][0]["parts"]
        assert b64(PNG) not in json.dumps(detail)  # never inline in the task view
        assert parts[1]["preview"] is True
        assert parts[2]["preview"] is False  # SVG never previewed
        assert parts[3]["loc"] is None  # links are not served
        img = ui.get(f"/ui/api/tasks/{task_id}/files/h0.1?preview=1")
        assert img.content == PNG and img.headers["content-type"] == "image/png"
        assert "sandbox" in img.headers["content-security-policy"]
        svg = ui.get(f"/ui/api/tasks/{task_id}/files/h0.2?preview=1")
        assert svg.headers["content-type"] == "application/octet-stream"
        assert svg.headers["content-disposition"].startswith("attachment")
        assert svg.headers["x-content-type-options"] == "nosniff"

    @pytest.mark.parametrize(
        "loc", ["h0.3", "h9.0", "x0.1", "h0.1x", "a0.99", "h01.1.1"]
    )
    def test_bad_locations(self, loc):
        _, agent_client, ui = _dash(show_content=True)
        task_id = self._task_with_files(agent_client)
        assert ui.get(f"/ui/api/tasks/{task_id}/files/{loc}").status_code == 404


# ── Adapters ──────────────────────────────────────────────────────────────────


class TestAdapters:
    def _adapter(self):
        from nexus_a2a.adapters.base import BaseAdapter

        class Echo(BaseAdapter):
            async def execute(self, task: Task):  # type: ignore[override]
                return self.make_result(self.extract_input(task))

        return Echo.__new__(Echo)

    def test_extract_input_lists_files(self):
        task = Task.create(
            initial_message=Message.user_text("summarise")
            .with_file(PDF, name="r.pdf")
            .with_file_uri("https://h/q.csv", name="q.csv")
        )
        text = self._adapter().extract_input(task)
        assert text.startswith("summarise\n\n[Attached files: r.pdf (application/pdf")
        assert "q.csv (text/csv, link)" in text
        assert b64(PDF) not in text
        assert self._adapter().extract_input(task, describe_files=False) == "summarise"

    def test_extract_input_unchanged_without_files(self):
        task = Task.create(initial_message=Message.user_text("plain"))
        assert self._adapter().extract_input(task) == "plain"

    async def test_adk_receives_native_parts(self):
        pytest.importorskip("google.genai")
        from nexus_a2a.adapters.google_adk import GoogleADKAdapter

        captured: dict[str, Any] = {}

        class FakeRunner:
            async def run_async(self, user_id, session_id, new_message):
                captured["message"] = new_message
                if False:
                    yield None

        adapter = GoogleADKAdapter.__new__(GoogleADKAdapter)
        adapter._user_id = "u"
        files = [
            FileContent.from_bytes(PNG, "a.png"),
            FileContent.from_uri("https://h/r.pdf"),
        ]
        await adapter._run_agent(FakeRunner(), "s", "look", files)
        parts = captured["message"].parts
        assert parts[0].text == "look"
        assert (
            parts[1].inline_data.data == PNG
            and parts[1].inline_data.mime_type == "image/png"
        )
        assert parts[2].file_data.file_uri == "https://h/r.pdf"


# ── Config ────────────────────────────────────────────────────────────────────


def _cfg(**sections: Any) -> NexusConfig:
    raw: dict[str, Any] = {"agent": {"name": "a", "url": "http://127.0.0.1:8001"}}
    for key, value in sections.items():
        raw.setdefault(key, {}).update(value)
    return NexusConfig.from_dict(raw)


class TestConfig:
    def test_files_section_builds_limits(self):
        cfg = _cfg(
            files={
                "max_file_bytes": 1000,
                "max_files": 2,
                "allowed_mime_types": ["image/*"],
                "verify_mime": True,
            }
        )
        limits = cfg.build_security("http://127.0.0.1:8001").file_limits
        assert (limits.max_file_bytes, limits.max_files) == (1000, 2)
        assert limits.allowed_mime_types == ("image/*",) and limits.verify_mime

    def test_defaults(self):
        limits = _cfg().build_security("http://127.0.0.1:8001").file_limits
        assert (
            limits.max_file_bytes == 5 * 1024 * 1024
            and limits.allowed_mime_types is None
        )

    @pytest.mark.parametrize(
        "files",
        [{"max_file_bytes": 0}, {"max_files": -1}, {"allowed_mime_types": "image/*"}],
    )
    def test_invalid_files_section(self, files):
        with pytest.raises(ConfigError):
            _cfg(files=files)

    def test_wire_format(self):
        runtime = _cfg(agent={"wire_format": "a2a"}).build_runtime(FileEcho)
        assert runtime.server.wire_format == "a2a"
        with pytest.raises(ConfigError, match="wire_format"):
            _cfg(agent={"wire_format": "xml"})


# ── Regression tests from the 2.2 pre-release security review ────────────────


class TestReviewFindings:
    async def test_adk_does_not_forward_caller_uris_by_default(self):
        """Finding 1: a gs:// URI from a caller must not reach Gemini."""
        pytest.importorskip("google.genai")
        from nexus_a2a.adapters.google_adk import GoogleADKAdapter

        captured: dict[str, Any] = {}

        class FakeRunner:
            async def run_async(self, user_id, session_id, new_message):
                captured["message"] = new_message
                if False:
                    yield None

        class Agent:
            name = "a"

        task = Task.create(
            initial_message=Message.user_text("summarise").with_file_uri(
                "gs://victim-prod-bucket/hr/salaries.pdf", name="salaries.pdf"
            )
        )
        adapter = GoogleADKAdapter(Agent())

        async def fake_build(task_id: str):
            return FakeRunner(), "s"

        adapter._build_runner = fake_build  # type: ignore[method-assign]
        await adapter.execute(task)
        parts = captured["message"].parts
        assert all(getattr(p, "file_data", None) is None for p in parts)
        assert "salaries.pdf" in parts[0].text  # listed, not fetched

    async def test_adk_forwards_only_allowed_prefixes(self):
        pytest.importorskip("google.genai")
        from nexus_a2a.adapters.google_adk import GoogleADKAdapter

        class Agent:
            name = "a"

        adapter = GoogleADKAdapter(
            Agent(),
            forward_file_uris=True,
            allowed_uri_prefixes=("https://files.example.com/",),
        )
        assert adapter._may_forward("https://files.example.com/a.pdf")
        assert not adapter._may_forward("gs://bucket/a.pdf")
        assert not adapter._may_forward("https://files.example.com.evil/a.pdf")

    async def test_adk_files_without_text_and_large_limit(self):
        pytest.importorskip("google.genai")
        from nexus_a2a.adapters.google_adk import GoogleADKAdapter

        captured: dict[str, Any] = {}

        class FakeRunner:
            async def run_async(self, user_id, session_id, new_message):
                captured["message"] = new_message
                if False:
                    yield None

        adapter = GoogleADKAdapter.__new__(GoogleADKAdapter)
        adapter._user_id = "u"
        big = FileContent.from_bytes(b"0" * (6 * 1024 * 1024), "big.bin")
        await adapter._run_agent(FakeRunner(), "s", "", [big])
        parts = captured["message"].parts
        assert len(parts) == 1 and len(parts[0].inline_data.data) == 6 * 1024 * 1024

    @pytest.mark.parametrize(
        "content",
        [
            base64.encodebytes(b"MZ" + b"\x00" * 3000).decode(),  # line-wrapped
            base64.encodebytes(b"MZ" + b"\x01" * 100)
            .decode()
            .replace("\n", "\r\n"),  # CRLF
        ],
    )
    def test_loose_21_base64_is_normalised_and_checked(self, content):
        """Finding 2: wrapped / unpadded base64 skipped every limit."""
        part = Part(
            type=PartType.FILE, content=content, mime_type="application/x-msdownload"
        )
        assert part.file is not None and part.file.read_bytes().startswith(b"MZ")
        limits = FileLimits(allowed_mime_types=("image/png",))
        with pytest.raises(FileRejectedError, match="not allowed"):
            check_file_parts(Message(role="user", parts=[part]), limits)

    def test_opaque_file_part_refused_at_ingress(self):
        part = Part(type=PartType.FILE, content="not a uri, not base64!")
        with pytest.raises(FileRejectedError, match="URI or base64"):
            check_file_parts(Message(role="user", parts=[part]), FileLimits())

    def test_opaque_file_part_refused_by_server(self):
        client = TestClient(A2AServer(FileEcho).app)
        msg = {"role": "user", "parts": [{"type": "file", "content": "%%%opaque%%%"}]}
        assert _send(client, msg).status_code == 400

    def test_mime_types_must_agree(self):
        """Finding 3."""
        with pytest.raises(ValueError, match="disagree"):
            Part(
                type=PartType.FILE,
                mime_type="application/x-msdownload",
                file=FileContent(bytes=b64(PNG), mime_type="image/png"),
            )
        same = Part(
            type=PartType.FILE,
            mime_type="image/PNG; charset=x",
            file=FileContent(bytes=b64(PNG), mime_type="image/png"),
        )
        assert same.file.mime_type == "image/png"

    def test_length_caps(self):
        """Findings 4 and 5: unbounded uri / mime_type / name."""
        with pytest.raises(ValueError):
            FileContent(uri="https://h/" + "a" * 9000)
        with pytest.raises(ValueError):
            FileContent(uri="https://h/x", mime_type="x/" + "y" * 300)
        with pytest.raises(ValueError):
            FileContent(uri="https://h/x", name="n" * 2000)
        with pytest.raises(ValueError):
            Part(type=PartType.FILE, content="https://h/x", mime_type="x/" + "y" * 300)

    def test_long_uri_rejected_quickly_by_server(self):
        import time

        client = TestClient(A2AServer(FileEcho).app)
        msg = {
            "role": "user",
            "parts": [{"type": "file", "content": "https://h/" + "a" * 2_000_000}],
        }
        started = time.monotonic()
        assert _send(client, msg).status_code in (200, 400)
        assert time.monotonic() - started < 1.0

    def test_a2a_output_for_opaque_part_is_valid(self):
        """Finding 6."""
        out = part_to_a2a({"type": "file", "content": "s3:/bucket/key.pdf"})
        assert out == {"kind": "text", "text": "s3:/bucket/key.pdf"}
        Part.model_validate(out)

    def test_bidi_controls_stripped_from_names(self):
        """Finding 7."""
        assert FileContent(bytes="", name="invoice‮gpj.exe").name == "invoicegpj.exe"

    def test_base64_trailing_newline_rejected(self):
        with pytest.raises(ValueError):
            FileContent(bytes="QUJD\n")

    async def test_malformed_uri_is_a_fetch_error(self):
        with pytest.raises(FileFetchError):
            await fetch_uri("https://[::1/x")

    def test_streamed_file_content_keeps_21_meaning(self):
        client = TestClient(A2AServer(FileStreamer).app)
        resp = _send(
            client, Message.user_text("go").model_dump(mode="json"), "message/stream"
        )
        chunks = [
            json.loads(line[6:])
            for line in resp.text.splitlines()
            if line.startswith("data: ") and '"artifact_chunk"' in line
        ]
        assert chunks[2]["content"] == b64(PNG)  # small inline: base64 as in 2.1
        assert chunks[3]["content"] == "big.bin"  # too big to stream inline


# ── Regression tests from the pre-release review ─────────────────────────────


@agent(
    name="ListReturner",
    description="Returns text, a file and data.",
    skills=SKILLS,
    url="http://127.0.0.1:8012",
)
class ListReturner:
    async def run(self, task: Task):
        return ["Here is the chart", File(PNG, name="chart.png"), {"rows": 42}]


@agent(
    name="TokenStreamer",
    description="Streams tokens then files.",
    skills=SKILLS,
    url="http://127.0.0.1:8013",
    streaming=True,
)
class TokenStreamer:
    async def run(self, task: Task):
        yield "Hel"
        yield "lo "
        yield ["world", File(b"abc", name="f.txt")]
        yield File(b"x" * (450 * 1024), name="mid.bin")


def _stream_chunks(
    client: TestClient, text: str = "go"
) -> tuple[list[dict[str, Any]], str]:
    resp = _send(
        client, Message.user_text(text).model_dump(mode="json"), "message/stream"
    )
    chunks = [
        json.loads(line[6:])
        for line in resp.text.splitlines()
        if line.startswith("data: ") and '"artifact_chunk"' in line
    ]
    return chunks, resp.text


class TestReleaseReview:
    def test_list_with_file_over_message_stream(self):
        """A non-streaming agent returning [text, File, dict] used to fail the task."""
        client = TestClient(A2AServer(ListReturner).app)
        chunks, raw = _stream_chunks(client)
        assert [c["kind"] for c in chunks] == ["text", "file", "data"]
        assert '"state": "completed"' in raw or '"completed"' in raw
        assert '"error"' not in raw.split("artifact_chunk")[-1].split("task_status")[0]

    def test_streamed_lists_files_and_tokens(self):
        server = A2AServer(TokenStreamer)
        client = TestClient(server.app)
        chunks, raw = _stream_chunks(client)
        assert [c["kind"] for c in chunks] == ["text", "text", "text", "file", "file"]
        # Every SSE line fits the client's default 1 MiB line limit.
        assert max(len(line) for line in raw.splitlines()) < 1024 * 1024
        task_id = chunks[0]["taskId"]
        result = client.post(
            "/",
            json={
                "jsonrpc": "2.0",
                "id": "2",
                "method": "tasks/get",
                "params": {"id": task_id},
            },
        ).json()["result"]
        parts = Task.model_validate(result).artifacts[0].parts
        # Streamed tokens are joined: one text part, then the two files.
        assert [p.type for p in parts] == [PartType.TEXT, PartType.FILE, PartType.FILE]
        assert parts[0].content == "Hello world"

    def test_text_only_lists_keep_21_meaning(self):
        from nexus_a2a.core.a2a_server import _join_chunks

        assert _join_chunks(["a", "b"]) == "ab"
        assert _join_chunks(["a", {"k": 1}]) == ["a", {"k": 1}]

    @pytest.mark.parametrize(
        "content",
        [
            "Quarterly report",
            "hello\nworld",
            "ID 12",
            b64(b"MZ\x00\x01\x02").rstrip("="),
        ],
    )
    def test_words_are_not_taken_as_base64(self, content):
        part = Part(type=PartType.FILE, content=content)
        assert part.file is None and part.content == content  # never rewritten
        with pytest.raises(FileRejectedError):
            check_file_parts(Message(role="user", parts=[part]), FileLimits())

    async def test_auto_does_not_cache_a_failed_card(self, monkeypatch):
        monkeypatch.setattr(
            "nexus_a2a.transport.http_client._WIRE_PROBE_RETRY_SEC", 0.0
        )
        card = {
            "name": "p",
            "description": "d",
            "url": "http://peer.test",
            "version": "1",
            "capabilities": {"wireFormat": "a2a"},
            "skills": [],
        }
        result = Task.create(initial_message=Message.user_text("x")).model_dump(
            mode="json"
        )
        with respx.mock() as router:
            card_route = router.get(
                "http://peer.test/.well-known/agent-card.json"
            ).mock(side_effect=[httpx.Response(503), httpx.Response(200, json=card)])
            send = router.post("http://peer.test/").mock(
                return_value=httpx.Response(
                    200, json={"jsonrpc": "2.0", "id": "1", "result": result}
                )
            )
            async with A2AHttpClient("http://peer.test", wire_format="auto") as client:
                await client.send_message(Message.user_text("x"))
                first = json.loads(send.calls.last.request.content)["params"][
                    "message"
                ]["parts"][0]
                await client.send_message(Message.user_text("y"))
                second = json.loads(send.calls.last.request.content)["params"][
                    "message"
                ]["parts"][0]
        assert card_route.call_count == 2  # one plain attempt each, no retry loop
        assert "type" in first and "kind" in second

    def test_body_cap_follows_file_limit(self):
        big = SecurityMiddleware(
            file_limits=FileLimits(max_file_bytes=20 * 1024 * 1024)
        )
        server = A2AServer(FileEcho, security=big)
        assert server.max_body_bytes >= 20 * 1024 * 1024 * 4 // 3
        assert A2AServer(FileEcho).max_body_bytes == 10 * 1024 * 1024
        assert (
            A2AServer(FileEcho, security=big, max_body_bytes=1234).max_body_bytes
            == 1234
        )

    def test_large_file_accepted_when_limit_raised(self):
        big = SecurityMiddleware(
            file_limits=FileLimits(max_file_bytes=12 * 1024 * 1024)
        )
        client = TestClient(A2AServer(FileEcho, security=big).app)
        msg = Message.user_text("x").with_file(
            b"0" * (9 * 1024 * 1024), name="big.bin", max_bytes=12 * 1024 * 1024
        )
        assert _send(client, msg.model_dump(mode="json")).status_code == 200

    def test_download_keeps_unicode_name(self):
        _, agent_client, ui = _dash(show_content=True)
        msg = Message.user_text("x").with_file(b"%PDF-", name='résumé "q".pdf')
        task_id = _send(agent_client, msg.model_dump(mode="json")).json()["result"][
            "id"
        ]
        cd = ui.get(f"/ui/api/tasks/{task_id}/files/h0.1").headers[
            "content-disposition"
        ]
        assert cd.startswith('attachment; filename="r_sum_ _q_.pdf"')
        assert "filename*=UTF-8''r%C3%A9sum%C3%A9%20%22q%22.pdf" in cd

    def test_static_assets_have_explicit_types(self, monkeypatch):
        import mimetypes

        # A Windows registry that maps .js to text/plain must not matter.
        monkeypatch.setattr(
            mimetypes, "guess_type", lambda *a, **k: ("text/plain", None)
        )
        _, _, ui = _dash(show_content=False)
        assert (
            ui.get("/ui/static/app.js")
            .headers["content-type"]
            .startswith("text/javascript")
        )
        assert (
            ui.get("/ui/static/theme.js")
            .headers["content-type"]
            .startswith("text/javascript")
        )
        assert (
            ui.get("/ui/static/app.css").headers["content-type"].startswith("text/css")
        )
