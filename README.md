# ollama-on-demand

Use the GPU in a machine that sleeps, including the PC you work on, as the Ollama or llama.cpp backend for an always-on assistant.

- **Broker** (on an always-on box): a proxy for Ollama or llama.cpp's `llama-server` that wakes the GPU host with Wake-on-LAN when a request needs it, waits until the model is ready there, and falls back to a CPU Ollama when allowed.
- **Idle shutdown** (on the GPU host): a systemd timer that powers the machine off once neither the inference server nor a person has used it for 20 minutes.

## Why

- **Agents make background traffic.** Heartbeats, context compaction and memory jobs would keep a GPU box awake around the clock. Per-route wake rules let chat wake the GPU while background jobs never do.
- **Reachable is not ready.** After a wake, Ollama can come up on the CPU without saying so, and `llama-server` answers while its model is still loading. The broker routes to the GPU only once the model is ready there.
- **The GPU host may be your workstation.** It must never power off under you. The idle check counts logins, SSH sessions that run something, port forwards in use, RDP, terminal servers, other GPU work, load, package installs and shutdown inhibitors, but not an idle SSH tunnel or a remote desktop session left idle after the client disconnected.

## How the broker routes

The path prefix picks the policy and is stripped before forwarding:

| Prefix | Wakes the GPU host | If the GPU is unavailable | Typical client |
| --- | --- | --- | --- |
| (none) | yes | CPU Ollama, model remapped; 503 if none configured | scheduled jobs with short prompts |
| `/gpu` | yes | 503 | interactive chat with a large prompt |
| `/nowake` | no | 503 | background jobs |

So an Ollama client uses `http://broker:11435`, `http://broker:11435/gpu` or `http://broker:11435/nowake` as its base URL, and an OpenAI-compatible client the same with `/v1` appended.

- **Readiness:** an Ollama GPU host is ready when the configured model holds VRAM (`/api/ps`), or after a one-token request makes it load there. A `llama-server` GPU host is ready when its `/health` returns 200, which it does once the model is loaded; GPU offload is up to its own flags. Results are cached for 30 s.
- **Wake-up:** one Wake-on-LAN packet, then polling for up to `OOD_STARTUP_TIMEOUT` seconds. Concurrent requests share one wake. A failed wake starts a 30 s cooldown.
- **Proxied:** inference (`/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`) and read-only metadata (`/`, `/api/tags`, `/api/show`, `/api/ps`, `/api/version`, `/v1/models`). Model management (pull, create, delete, copy, push) gets 403. A `llama-server` GPU host serves only the `/v1` paths; Ollama serves both, so a CPU fallback works for either.
- **Cancellation:** if the client disconnects, the upstream request is cancelled, so a client timeout doesn't leave the GPU generating.
- **Extra endpoints:** `GET /health` reports state without waking anything; `POST /wake` wakes the host and waits.

On a GTX 1070 workstation, packet to verified GPU inference took 58 s, of which 46 s was the PC booting.

## Requirements

- **Broker host:** Python 3.10+, on the same LAN as the GPU host (Wake-on-LAN is a broadcast).
- **GPU host:** Linux with systemd, Ollama or `llama-server`, Python 3, and Wake-on-LAN enabled in the firmware and on the NIC (`ethtool <nic>` shows `Wake-on: g`).

## Install the broker

```sh
sudo git clone <this repo> /opt/ollama-on-demand
cd /opt/ollama-on-demand/broker
sudo python3 -m venv .venv && sudo .venv/bin/pip install -r requirements.txt
sudo cp config.example.env /etc/ollama-on-demand.env      # then edit it
sudo useradd --system --no-create-home ollama-on-demand
sudo cp ollama-on-demand.service /etc/systemd/system/
sudo systemctl enable --now ollama-on-demand
curl -s localhost:11435/health
```

Settings (`/etc/ollama-on-demand.env`):

| Variable | Required | Meaning |
| --- | --- | --- |
| `OOD_GPU_URL` | yes | GPU host's server, e.g. `http://192.168.1.20:11434` |
| `OOD_GPU_MODEL` | yes | Model clients request; Ollama's readiness check loads it |
| `OOD_GPU_BACKEND` | no | `ollama` (default) or `llama-server` |
| `OOD_WOL_MAC` | yes | GPU host NIC's MAC address |
| `OOD_WOL_BROADCAST` | no | Broadcast address, default `255.255.255.255` |
| `OOD_CPU_URL`, `OOD_CPU_MODEL` | no | CPU fallback; requests for `OOD_GPU_MODEL` are sent as `OOD_CPU_MODEL` |
| `OOD_STARTUP_TIMEOUT` | no | Seconds to wait after Wake-on-LAN, default 120 |
| `OOD_ALLOWED_NETWORKS` | no | Client CIDRs, default `127.0.0.0/8`; add your Docker network if containers call it |

## Install idle shutdown on the GPU host

```sh
cd gpu-host && sudo ./install.sh          # also prints a dry run and the Wake-on-LAN setting
journalctl -u idle-shutdown               # one line per check: busy reasons or idle minutes
```

Settings live in `/etc/default/idle-shutdown`; see [`idle-shutdown.default`](gpu-host/idle-shutdown.default). With `llama-server`, set `LLAMA_SERVER_URL`: its model stays loaded, so a request since the last check counts as activity instead. To keep the machine on, `touch ~/.keep-awake` (and remove it later), or run a job under `systemd-inhibit --what=shutdown <command>`.

[`ollama-firewall.nft`](gpu-host/ollama-firewall.nft) optionally limits the GPU host's inference server to loopback and the broker. Run a containerized server with host networking; Docker-published ports bypass the input chain.

## Security

The broker has no authentication. Keep `OOD_ALLOWED_NETWORKS` tight, don't expose it beyond your LAN, and firewall the GPU host's Ollama to the broker.

## Development

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest
```

The tests run the broker against fake GPU (Ollama or `llama-server`) and CPU Ollama servers and the idle check against fake `ss` output and process tables, so they need neither hardware nor root.

## License

MIT
