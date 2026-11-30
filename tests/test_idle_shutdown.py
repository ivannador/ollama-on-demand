import importlib.util
import os
from importlib.machinery import SourceFileLoader

# The script has no .py extension, so load it through an explicit loader.
SCRIPT = os.path.join(os.path.dirname(__file__), "..", "gpu-host", "idle-shutdown")
_loader = SourceFileLoader("idle_shutdown", SCRIPT)
idle = importlib.util.module_from_spec(importlib.util.spec_from_loader("idle_shutdown", _loader))
_loader.exec_module(idle)

# pid -> (ppid, comm)
TABLE = {
    1: (0, "systemd"),
    # A tunnel (`ssh -N -L ...`): privileged + user sshd, nothing below them.
    100: (1, "sshd"),
    101: (100, "sshd"),
    # An interactive session: sshd -> bash -> vim.
    200: (1, "sshd"),
    201: (200, "sshd"),
    202: (201, "bash"),
    203: (202, "vim"),
    # A terminal server with two shells open.
    300: (1, "tmux: server"),
    301: (300, "bash"),
    302: (300, "zsh"),
}


def ss_line(local, peer, *pids, name="sshd"):
    users = ",".join(f'("{name}",pid={pid},fd=4)' for pid in pids)
    return f"0 0 {local} {peer} users:({users})"


def activity(*lines):
    return idle.remote_activity("\n".join(lines), TABLE, ("22",), ("3389",))


def test_idle_ssh_tunnel_does_not_count():
    assert activity(ss_line("192.168.1.20:22", "192.168.1.5:50000", 101, 100)) == []


def test_ssh_session_with_a_shell_counts():
    assert activity(ss_line("192.168.1.20:22", "192.168.1.5:50001", 201, 200)) == ["ssh"]


def test_rdp_connection_counts():
    assert activity(ss_line("192.168.1.20:3389", "192.168.1.5:50002", 999, name="gnome-remote-de")) == ["rdp"]


def test_forwarded_port_in_use_counts():
    # The tunnel's sshd holding a connection to a local service = a forward in use.
    assert activity(ss_line("127.0.0.1:41000", "127.0.0.1:5900", 101)) == ["ssh-forward:5900"]


def test_ipv6_local_address():
    assert activity(ss_line("[::ffff:192.168.1.20]:22", "[::ffff:192.168.1.5]:50003", 201)) == ["ssh"]


def test_terminal_sessions():
    assert idle.terminal_sessions(TABLE, ("tmux: server",)) == 2
    assert idle.terminal_sessions(TABLE, ()) == 0


def test_descendants():
    assert sorted(idle.descendants(200, TABLE)) == ["bash", "sshd", "vim"]
    assert idle.descendants(101, TABLE) == []


def test_session_in_use():
    remote_desktop = {"Class": "user", "State": "active", "Remote": "yes", "Type": "wayland", "IdleHint": "yes"}
    # Disconnected and idle: GNOME keeps the session, but nobody is using it.
    assert not idle.session_in_use(remote_desktop, rdp_connected=False)
    assert idle.session_in_use(remote_desktop, rdp_connected=True)
    assert idle.session_in_use({**remote_desktop, "IdleHint": "no"}, rdp_connected=False)
    # Local desktop and SSH sessions count even when idle.
    assert idle.session_in_use({**remote_desktop, "Remote": "no"}, rdp_connected=False)
    assert idle.session_in_use({**remote_desktop, "Type": "tty"}, rdp_connected=False)
    # The login screen isn't a user.
    assert not idle.session_in_use({**remote_desktop, "Class": "greeter", "Remote": "no"}, rdp_connected=False)


def test_llama_server_activity():
    used = [{"id": 0, "id_task": 421, "is_processing": False}, {"id": 1, "is_processing": False}]
    # First check: nothing to compare against yet.
    assert idle.llama_server_activity(used, None) == (False, "421")
    assert idle.llama_server_activity(used, "421") == (False, "421")
    # A request since the last check, or one still running.
    assert idle.llama_server_activity(used, "380") == (True, "421")
    assert idle.llama_server_activity([{"id": 0, "id_task": 421, "is_processing": True}], "421") == (True, "421")
    # Fresh server, no requests yet.
    assert idle.llama_server_activity([{"id": 0, "is_processing": False}], None) == (False, "-1")


def test_other_gpu_processes(tmp_path, monkeypatch):
    monkeypatch.setattr(idle, "run", lambda *args: "/usr/bin/llama-server\n/opt/game/game.exe\n")
    assert idle.other_gpu_processes(("llama-server",), str(tmp_path)) == ["game.exe"]
    # Driver not loaded.
    monkeypatch.setattr(idle, "run", lambda *args: "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n")
    assert idle.other_gpu_processes(("llama-server",), str(tmp_path / "nvidia")) == []


def test_config_from_env():
    config = idle.Config.from_env({"IDLE_MINUTES": "30", "TERMINAL_SERVERS": "rex, tmux: server", "OLLAMA_URL": ""})
    assert config.idle_minutes == 30
    assert config.terminal_servers == ("rex", "tmux: server")
    assert config.ollama_url == ""
    assert config.ssh_ports == ("22",)


def test_process_table_reads_proc(tmp_path):
    for pid, ppid, comm in ((1, 0, "systemd"), (42, 1, "my (odd) name")):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(f"{pid} ({comm}) S {ppid} 1 1 0 -1\n")
    assert idle.process_table(str(tmp_path)) == {1: (0, "systemd"), 42: (1, "my (odd) name")}
