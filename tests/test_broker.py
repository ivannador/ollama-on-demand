import asyncio
import json
import os
import sys

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "broker"))
import broker as b  # noqa: E402

GPU = "http://gpu.test:11434"
CPU = "http://cpu.test:11434"


def settings(**overrides) -> b.Settings:
    values = dict(
        gpu_url=GPU,
        gpu_model="big:latest",
        wol_mac="02:00:00:00:00:01",
        cpu_url=CPU,
        cpu_model="small:latest",
        startup_timeout=0.3,
        poll_interval=0.05,
    )
    values.update(overrides)
    return b.Settings(**values)


class Chunks(httpx.AsyncByteStream):
    """A streamed body, like a real upstream response (a json= body counts as already read)."""

    def __init__(self, data: bytes):
        self.data = data

    async def __aiter__(self):
        yield self.data


def streamed(payload: dict) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "application/json"}, stream=Chunks(json.dumps(payload).encode()))


class FakeOllamas:
    """A GPU server (Ollama or llama-server) and a CPU Ollama behind an httpx MockTransport."""

    def __init__(self, gpu_up=True, gpu_vram=True, gpu_backend="ollama", gpu_loading=False):
        self.gpu_up = gpu_up
        self.gpu_vram = gpu_vram
        self.gpu_backend = gpu_backend
        self.gpu_loading = gpu_loading

    def llama_server(self, request: httpx.Request, body: dict) -> httpx.Response:
        if self.gpu_loading:
            return httpx.Response(503, json={"error": {"code": 503, "message": "Loading model"}})
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/models":
            return streamed({"object": "list", "data": [{"id": "big"}]})
        if not request.url.path.startswith("/v1/"):
            return httpx.Response(404, json={"error": {"code": 404, "message": "File Not Found"}})
        return streamed({"served_by": "gpu", "model": body.get("model")})

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")

        if request.url.host == "gpu.test":
            if not self.gpu_up:
                raise httpx.ConnectError("host down", request=request)
            if self.gpu_backend == "llama-server":
                return self.llama_server(request, body)
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "big:latest"}]})
            if request.url.path == "/api/ps":
                vram = 5_000_000_000 if self.gpu_vram else 0
                return httpx.Response(200, json={"models": [{"name": "big:latest", "size_vram": vram}]})
            return streamed({"served_by": "gpu", "model": body.get("model")})

        if request.url.host == "cpu.test":
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "small:latest"}]})
            return streamed({"served_by": "cpu", "model": body.get("model")})

        raise AssertionError(f"unexpected host {request.url.host}")


def client(fake: FakeOllamas, wol_calls: list | None = None, client_ip="127.0.0.1", **overrides) -> TestClient:
    calls = wol_calls if wol_calls is not None else []
    app = b.create_app(
        settings(**overrides),
        transport=httpx.MockTransport(fake.handler),
        wol=lambda *args: calls.append(args),
    )
    return TestClient(app, client=(client_ip, 50000))


CHAT = {"model": "big:latest", "messages": [{"role": "user", "content": "hi"}], "stream": False}


def test_magic_packet():
    packet = b.magic_packet("aa:bb:cc:dd:ee:ff")
    assert len(packet) == 102
    assert packet[:6] == b"\xff" * 6
    assert packet[6:] == bytes.fromhex("aabbccddeeff") * 16

    with pytest.raises(ValueError):
        b.magic_packet("aa:bb:cc")


@pytest.mark.parametrize(
    "path, mode, rest",
    [
        ("/api/chat", "default", "/api/chat"),
        ("/gpu/api/chat", "gpu", "/api/chat"),
        ("/nowake/api/tags", "nowake", "/api/tags"),
        ("/gpu", "gpu", "/"),
        ("/gpuish/api/chat", "default", "/gpuish/api/chat"),
    ],
)
def test_split_mode(path, mode, rest):
    got_mode, got_rest = b.split_mode(path)
    assert (got_mode.name, got_rest) == (mode, rest)


def test_gpu_up_serves_on_gpu_without_waking():
    wol_calls = []
    with client(FakeOllamas(gpu_up=True), wol_calls) as c:
        response = c.post("/api/chat", json=CHAT)
    assert response.json() == {"served_by": "gpu", "model": "big:latest"}
    assert wol_calls == []


def test_default_route_wakes_then_falls_back_to_cpu_with_model_remap():
    wol_calls = []
    with client(FakeOllamas(gpu_up=False), wol_calls) as c:
        response = c.post("/api/chat", json=CHAT)
    assert response.json() == {"served_by": "cpu", "model": "small:latest"}
    assert wol_calls == [("02:00:00:00:00:01", "255.255.255.255", 9)]


def test_nowake_never_sends_wol():
    wol_calls = []
    with client(FakeOllamas(gpu_up=False), wol_calls) as c:
        response = c.post("/nowake/api/chat", json=CHAT)
    assert response.status_code == 503
    assert wol_calls == []


def test_gpu_route_wakes_but_never_falls_back():
    wol_calls = []
    with client(FakeOllamas(gpu_up=False), wol_calls) as c:
        response = c.post("/gpu/api/chat", json=CHAT)
    assert response.status_code == 503
    assert len(wol_calls) == 1


def test_gpu_host_without_vram_counts_as_unavailable():
    # Ollama answers, but the model never lands in VRAM (e.g. CUDA broken after a wake).
    wol_calls = []
    with client(FakeOllamas(gpu_up=True, gpu_vram=False), wol_calls) as c:
        response = c.post("/api/chat", json=CHAT)
    assert response.json()["served_by"] == "cpu"
    assert wol_calls == []


def test_no_cpu_configured_means_no_fallback():
    with client(FakeOllamas(gpu_up=False), cpu_url=None, cpu_model=None) as c:
        response = c.post("/api/chat", json=CHAT)
    assert response.status_code == 503


def test_model_management_is_not_proxied():
    with client(FakeOllamas()) as c:
        for path in ("/api/pull", "/api/delete", "/gpu/api/create"):
            assert c.post(path, json={}).status_code == 403


def test_clients_outside_allowed_networks_are_rejected():
    with client(FakeOllamas(), client_ip="192.168.1.50") as c:
        assert c.post("/api/chat", json=CHAT).status_code == 403


LLAMA_CHAT = {"model": "big", "messages": [{"role": "user", "content": "hi"}]}


def test_llama_server_serves_openai_api_on_gpu():
    wol_calls = []
    fake = FakeOllamas(gpu_backend="llama-server")
    with client(fake, wol_calls, gpu_backend="llama-server", gpu_model="big") as c:
        response = c.post("/gpu/v1/chat/completions", json=LLAMA_CHAT)
        models = c.get("/v1/models").json()
        health = c.get("/health").json()
    assert response.json() == {"served_by": "gpu", "model": "big"}
    assert models["data"] == [{"id": "big"}]
    assert health["gpu"] == {"backend": "llama-server", "reachable": True, "ready": True, "vram_bytes": None, "models": ["big"]}
    assert wol_calls == []


def test_llama_server_still_loading_is_not_ready():
    wol_calls = []
    fake = FakeOllamas(gpu_backend="llama-server", gpu_loading=True)
    with client(fake, wol_calls, gpu_backend="llama-server", gpu_model="big") as c:
        gpu_only = c.post("/gpu/v1/chat/completions", json=LLAMA_CHAT)
        with_fallback = c.post("/v1/chat/completions", json=LLAMA_CHAT)
    assert gpu_only.status_code == 503
    assert with_fallback.json() == {"served_by": "cpu", "model": "small:latest"}
    assert len(wol_calls) == 1


class DisconnectingRequest:
    """Reports a client disconnect after the given number of checks."""

    def __init__(self, connected_checks: int):
        self.connected_checks = connected_checks

    async def is_disconnected(self) -> bool:
        self.connected_checks -= 1
        return self.connected_checks < 0


def test_client_disconnect_cancels_the_upstream_request():
    cancelled = []

    async def generating():
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    async def run():
        with pytest.raises(b.ClientDisconnected):
            await b.unless_disconnected(DisconnectingRequest(2), generating(), interval=0.01)
        await asyncio.sleep(0.01)

    asyncio.run(run())
    assert cancelled == [True]


def test_finished_upstream_request_is_returned():
    async def answered():
        return "response"

    assert asyncio.run(b.unless_disconnected(DisconnectingRequest(5), answered(), interval=0.01)) == "response"


def test_health_does_not_wake():
    wol_calls = []
    with client(FakeOllamas(gpu_up=False), wol_calls) as c:
        health = c.get("/health").json()
    assert health["gpu"]["reachable"] is False
    assert health["route"] == "cpu"
    assert wol_calls == []


def test_settings_from_env():
    with pytest.raises(RuntimeError, match="OOD_GPU_URL"):
        b.Settings.from_env({})

    parsed = b.Settings.from_env({
        "OOD_GPU_URL": "http://192.168.1.20:11434/",
        "OOD_GPU_MODEL": "big:latest",
        "OOD_WOL_MAC": "02:00:00:00:00:01",
        "OOD_ALLOWED_NETWORKS": "127.0.0.0/8, 172.18.0.0/16",
    })
    assert parsed.gpu_url == "http://192.168.1.20:11434"
    assert parsed.gpu_backend == "ollama"
    assert parsed.cpu_url is None
    assert [str(n) for n in parsed.allowed_networks] == ["127.0.0.0/8", "172.18.0.0/16"]

    with pytest.raises(RuntimeError, match="OOD_GPU_BACKEND"):
        b.Settings.from_env({
            "OOD_GPU_URL": "http://192.168.1.20:8080",
            "OOD_GPU_MODEL": "big",
            "OOD_WOL_MAC": "02:00:00:00:00:01",
            "OOD_GPU_BACKEND": "vllm",
        })
