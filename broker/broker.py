"""
A proxy for Ollama or llama.cpp's llama-server that wakes the GPU host with Wake-on-LAN,
waits until the model is ready there, and falls back to a CPU Ollama instance when allowed.

Run: uvicorn broker:create_app --factory --host 0.0.0.0 --port 11435
Configuration comes from OOD_* environment variables (see config.example.env).
"""
import asyncio
import ipaddress
import json
import logging
import os
import re
import socket
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask


log = logging.getLogger("uvicorn.error")

INFERENCE_PATHS = {
    "/api/chat",
    "/api/generate",
    "/api/embed",
    "/api/embeddings",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
}

# Read-only metadata. Model management (pull, create, delete, ...) is not proxied.
METADATA_PATHS = {
    "/",
    "/api/tags",
    "/api/show",
    "/api/ps",
    "/api/version",
    "/v1/models",
}

GPU_BACKENDS = ("ollama", "llama-server")

HOP_BY_HOP_HEADERS = {
    "host",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
}


@dataclass(frozen=True)
class RouteMode:
    name: str
    wake: bool
    cpu_fallback: bool


# The path prefix selects how inference requests are routed.
ROUTE_MODES = {
    # Short jobs: wake the GPU, CPU is an acceptable fallback.
    "": RouteMode("default", wake=True, cpu_fallback=True),
    # Interactive use with prompts too large for the CPU: wake, never fall back.
    "/gpu": RouteMode("gpu", wake=True, cpu_fallback=False),
    # Background jobs: use the GPU only if it is already up.
    "/nowake": RouteMode("nowake", wake=False, cpu_fallback=False),
}


@dataclass(frozen=True)
class Settings:
    gpu_url: str
    gpu_model: str
    wol_mac: str
    gpu_backend: str = "ollama"
    wol_broadcast: str = "255.255.255.255"
    wol_port: int = 9
    cpu_url: str | None = None
    cpu_model: str | None = None
    startup_timeout: float = 120
    poll_interval: float = 3
    cooldown: float = 30
    probe_timeout: float = 20
    verified_cache: float = 30
    failed_cache: float = 10
    allowed_networks: tuple = (ipaddress.ip_network("127.0.0.0/8"),)

    @classmethod
    def from_env(cls, env=None) -> "Settings":
        env = os.environ if env is None else env
        required = ("OOD_GPU_URL", "OOD_GPU_MODEL", "OOD_WOL_MAC")
        missing = [key for key in required if not env.get(key)]
        if missing:
            raise RuntimeError(f"missing settings: {', '.join(missing)}")

        backend = env.get("OOD_GPU_BACKEND", "ollama")
        if backend not in GPU_BACKENDS:
            raise RuntimeError(f"OOD_GPU_BACKEND must be one of: {', '.join(GPU_BACKENDS)}")

        networks = env.get("OOD_ALLOWED_NETWORKS", "127.0.0.0/8")

        return cls(
            gpu_url=env["OOD_GPU_URL"].rstrip("/"),
            gpu_model=env["OOD_GPU_MODEL"],
            wol_mac=env["OOD_WOL_MAC"],
            gpu_backend=backend,
            wol_broadcast=env.get("OOD_WOL_BROADCAST", "255.255.255.255"),
            wol_port=int(env.get("OOD_WOL_PORT", "9")),
            cpu_url=(env.get("OOD_CPU_URL") or "").rstrip("/") or None,
            cpu_model=env.get("OOD_CPU_MODEL") or None,
            startup_timeout=float(env.get("OOD_STARTUP_TIMEOUT", "120")),
            allowed_networks=tuple(
                ipaddress.ip_network(n.strip()) for n in networks.split(",") if n.strip()
            ),
        )


def magic_packet(mac: str) -> bytes:
    """Wake-on-LAN payload: 6 x 0xFF, then the MAC address 16 times."""
    digits = re.sub(r"[^0-9a-fA-F]", "", mac)
    if len(digits) != 12:
        raise ValueError(f"invalid MAC address: {mac!r}")
    return b"\xff" * 6 + bytes.fromhex(digits) * 16


def send_wol(mac: str, broadcast: str, port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.sendto(magic_packet(mac), (broadcast, port))


def split_mode(path: str) -> tuple[RouteMode, str]:
    """Strip a routing prefix such as /gpu from the request path."""
    for prefix, mode in ROUTE_MODES.items():
        if prefix and (path == prefix or path.startswith(prefix + "/")):
            return mode, path[len(prefix):] or "/"

    return ROUTE_MODES[""], path


def client_allowed(client, networks) -> bool:
    if not client:
        return False

    try:
        address = ipaddress.ip_address(client[0])
    except ValueError:
        return False

    return any(address in network for network in networks)


def error_response(status_code: int, message: str) -> JSONResponse:
    """Ollama clients read the error text from the "error" field."""
    return JSONResponse({"error": message}, status_code=status_code)


class ClientDisconnected(Exception):
    pass


async def unless_disconnected(request: Request, coro, interval: float = 1):
    """
    Await coro, cancelling it if the client disconnects first. Ollama sends no headers
    for a non-streamed request until generation ends, so without this a client timeout
    would leave the GPU generating.
    """
    task = asyncio.ensure_future(coro)
    try:
        while not task.done():
            if await request.is_disconnected():
                raise ClientDisconnected
            await asyncio.wait({task}, timeout=interval)
        return task.result()
    finally:
        task.cancel()


class AllowedClientsOnly:
    """Reject clients outside the allowed networks; the broker usually listens on all interfaces."""

    def __init__(self, app, networks):
        self.app = app
        self.networks = networks

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and not client_allowed(scope.get("client"), self.networks):
            await error_response(403, "forbidden")(scope, receive, send)
            return

        await self.app(scope, receive, send)


class Broker:
    """GPU readiness, wake-up and upstream selection."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient, wol=send_wol):
        self.settings = settings
        self.client = client
        self.wol = wol
        self.wake_lock = asyncio.Lock()
        self.probe_lock = asyncio.Lock()
        self.unavailable_until = 0.0
        self.verified_until = 0.0
        self.probe_retry_after = 0.0

    async def probe(self, url: str) -> tuple[bool, list[str]]:
        """Whether an Ollama API is reachable, and its model names."""
        try:
            response = await self.client.get(f"{url}/api/tags", timeout=httpx.Timeout(3, connect=2))
            response.raise_for_status()
            return True, [m["name"] for m in response.json().get("models", [])]
        except Exception:
            return False, []

    async def gpu_probe(self) -> tuple[bool, list[str]]:
        """Whether the GPU host's API is reachable, and its model names."""
        if self.settings.gpu_backend == "ollama":
            return await self.probe(self.settings.gpu_url)

        try:
            response = await self.client.get(f"{self.settings.gpu_url}/v1/models", timeout=httpx.Timeout(3, connect=2))
            response.raise_for_status()
            return True, [m["id"] for m in response.json().get("data", [])]
        except Exception:
            return False, []

    async def llama_server_ready(self) -> bool:
        """llama-server answers /health with 200 only once its model is loaded."""
        try:
            response = await self.client.get(f"{self.settings.gpu_url}/health", timeout=httpx.Timeout(3, connect=2))
            return response.status_code == 200
        except Exception:
            return False

    async def gpu_model_vram(self) -> int | None:
        """VRAM held by the GPU model; 0 if not loaded, None if the API failed."""
        try:
            response = await self.client.get(
                f"{self.settings.gpu_url}/api/ps",
                timeout=httpx.Timeout(3, connect=2),
            )
            response.raise_for_status()

            for item in response.json().get("models", []):
                if self.settings.gpu_model in (item.get("name"), item.get("model")):
                    return int(item.get("size_vram", 0) or 0)

            return 0
        except Exception:
            return None

    def _cool_down(self) -> None:
        now = time.monotonic()
        self.probe_retry_after = now + self.settings.failed_cache
        self.unavailable_until = now + self.settings.cooldown

    async def gpu_ready(self) -> bool:
        """Whether the GPU host can serve inference now; results are cached briefly."""
        if time.monotonic() < self.verified_until:
            return True
        if time.monotonic() < self.probe_retry_after:
            return False

        async with self.probe_lock:
            if time.monotonic() < self.verified_until:
                return True
            if time.monotonic() < self.probe_retry_after:
                return False

            if self.settings.gpu_backend == "llama-server":
                ready = await self.llama_server_ready()
            else:
                ready = await self.ollama_gpu_ready()

            if ready:
                self.verified_until = time.monotonic() + self.settings.verified_cache
            return ready

    async def ollama_gpu_ready(self) -> bool:
        """
        Verify GPU inference, not just a reachable API: Ollama can silently run on
        the CPU after a wake. A model holding VRAM is enough; otherwise run a
        one-token request and check its VRAM allocation.
        """
        reachable, models = await self.probe(self.settings.gpu_url)
        if not reachable:
            return False

        if self.settings.gpu_model not in models:
            log.warning("GPU host is missing model %s", self.settings.gpu_model)
            self.probe_retry_after = time.monotonic() + self.settings.failed_cache
            return False

        if await self.gpu_model_vram():
            return True

        try:
            response = await self.client.post(
                f"{self.settings.gpu_url}/api/chat",
                json={
                    "model": self.settings.gpu_model,
                    "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
                    "stream": False,
                    "think": False,
                    "keep_alive": "5m",
                    "options": {"num_predict": 1},
                },
                timeout=httpx.Timeout(self.settings.probe_timeout, connect=3, write=5, pool=5),
            )
            response.raise_for_status()
        except Exception as exc:
            log.warning("GPU probe inference failed: %r", exc)
            self._cool_down()
            return False

        if await self.gpu_model_vram():
            return True

        log.warning("GPU probe ran without VRAM allocation; CUDA likely unavailable")
        self._cool_down()
        return False

    async def wake_gpu(self) -> bool:
        """Send one WOL packet and wait for verified GPU inference; a failure starts a cooldown."""
        async with self.wake_lock:
            if await self.gpu_ready():
                return True
            if time.monotonic() < self.unavailable_until:
                return False

            log.info("GPU not ready, sending WOL")
            started = time.monotonic()

            try:
                self.wol(self.settings.wol_mac, self.settings.wol_broadcast, self.settings.wol_port)
            except OSError as exc:
                log.warning("WOL send failed: %r", exc)

            while time.monotonic() - started < self.settings.startup_timeout:
                await asyncio.sleep(self.settings.poll_interval)
                if await self.gpu_ready():
                    log.info("GPU ready %.0fs after WOL", time.monotonic() - started)
                    return True

            self.unavailable_until = time.monotonic() + self.settings.cooldown
            log.warning("GPU not ready %ss after WOL", self.settings.startup_timeout)
            return False

    async def select_inference(self, mode: RouteMode) -> tuple[str, str] | None:
        """(upstream URL, 'gpu' | 'cpu'), or None if the mode allows neither."""
        if await self.gpu_ready() or (mode.wake and await self.wake_gpu()):
            self.unavailable_until = 0.0
            return self.settings.gpu_url, "gpu"

        if mode.cpu_fallback and self.settings.cpu_url:
            return self.settings.cpu_url, "cpu"

        return None

    async def select_metadata(self) -> tuple[str, str]:
        """An available API, without waking anything."""
        gpu_ok, _ = await self.gpu_probe()
        if gpu_ok or not self.settings.cpu_url:
            return self.settings.gpu_url, "gpu"
        return self.settings.cpu_url, "cpu"

    def remap(self, body: bytes, route: str) -> bytes:
        """Requests for the GPU model use the CPU model on the CPU route."""
        if route != "cpu" or not body or not self.settings.cpu_model:
            return body

        try:
            payload = json.loads(body)
        except ValueError:
            return body

        if isinstance(payload, dict) and payload.get("model") == self.settings.gpu_model:
            payload["model"] = self.settings.cpu_model
            return json.dumps(payload, separators=(",", ":")).encode()

        return body


def create_app(settings: Settings | None = None, transport=None, wol=send_wol) -> FastAPI:
    settings = settings or Settings.from_env()
    magic_packet(settings.wol_mac)  # fail at startup on a bad MAC

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5, read=None, write=30, pool=5),
            trust_env=False,
            transport=transport,
        ) as client:
            app.state.broker = Broker(settings, client, wol)
            yield

    app = FastAPI(title="ollama-on-demand", lifespan=lifespan)
    app.add_middleware(AllowedClientsOnly, networks=settings.allowed_networks)

    @app.get("/health")
    async def health(request: Request):
        """Reachability and readiness; never wakes the GPU host or starts inference."""
        broker: Broker = request.app.state.broker
        gpu_ok, gpu_models = await broker.gpu_probe()
        cpu_ok, cpu_models = await broker.probe(settings.cpu_url) if settings.cpu_url else (False, [])
        vram = None

        if not gpu_ok:
            ready = False
        elif settings.gpu_backend == "llama-server":
            ready = await broker.llama_server_ready()
        else:
            vram = await broker.gpu_model_vram()
            ready = bool(vram)

        if ready:
            broker.verified_until = time.monotonic() + settings.verified_cache
        ready = ready or time.monotonic() < broker.verified_until

        return {
            "route": "gpu" if ready else "cpu" if cpu_ok else "unavailable",
            "gpu": {
                "backend": settings.gpu_backend,
                "reachable": gpu_ok,
                "ready": ready,
                "vram_bytes": vram,
                "models": gpu_models,
            },
            "cpu": {"reachable": cpu_ok, "models": cpu_models} if settings.cpu_url else None,
            "gpu_cooldown": max(0, round(broker.unavailable_until - time.monotonic())),
        }

    @app.post("/wake")
    async def wake(request: Request):
        """Wake the GPU host and wait until inference is verified."""
        broker: Broker = request.app.state.broker
        started = time.monotonic()
        ready = await broker.gpu_ready() or await broker.wake_gpu()
        return {"gpu": ready, "seconds": round(time.monotonic() - started)}

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
    async def proxy(path: str, request: Request):
        try:
            return await forward(path, request)
        except ClientDisconnected:
            log.info("/%s: client disconnected, upstream request cancelled", path)
            return error_response(499, "client disconnected")

    async def forward(path: str, request: Request):
        broker: Broker = request.app.state.broker
        mode, path = split_mode("/" + path)
        is_inference = path in INFERENCE_PATHS

        if not is_inference and path not in METADATA_PATHS:
            return error_response(403, f"{path} is not proxied")

        raw_body = await request.body()

        if is_inference:
            selected = await broker.select_inference(mode)
            if selected is None:
                log.warning("%s mode=%s: GPU unavailable", path, mode.name)
                return error_response(503, "GPU unavailable")
            upstream, route = selected
            log.info("%s mode=%s -> %s", path, mode.name, route)
        else:
            upstream, route = await broker.select_metadata()

        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP_HEADERS}
        query = "?" + request.url.query if request.url.query else ""

        async def send_to(url: str, body: bytes):
            upstream_request = broker.client.build_request(request.method, url, headers=headers, content=body)
            return await unless_disconnected(request, broker.client.send(upstream_request, stream=True))

        try:
            response = await send_to(upstream + path + query, broker.remap(raw_body, route))
        except httpx.TransportError as exc:
            # If the GPU disappears after verification, retry on the CPU when allowed.
            cpu_allowed = settings.cpu_url and (not is_inference or mode.cpu_fallback)
            if route != "gpu" or not cpu_allowed:
                return error_response(502, f"{route} upstream error: {exc}")

            log.warning("%s: GPU upstream error, retrying on CPU: %r", path, exc)
            try:
                response = await send_to(settings.cpu_url + path + query, broker.remap(raw_body, "cpu"))
            except httpx.TransportError as cpu_exc:
                return error_response(502, f"GPU and CPU upstream errors: {exc}; {cpu_exc}")

        response_headers = {k: v for k, v in response.headers.items() if k.lower() not in HOP_BY_HOP_HEADERS}

        async def stream_body():
            try:
                async for chunk in response.aiter_raw():
                    yield chunk
            finally:
                await response.aclose()

        return StreamingResponse(
            stream_body(),
            status_code=response.status_code,
            headers=response_headers,
            background=BackgroundTask(response.aclose),
        )

    return app
