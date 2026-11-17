#!/usr/bin/env bash
# Install the idle shutdown timer on the GPU host: sudo ./install.sh
set -euo pipefail
cd "$(dirname "$0")"

install -m 0755 idle-shutdown /usr/local/sbin/idle-shutdown
[ -e /etc/default/idle-shutdown ] || install -m 0644 idle-shutdown.default /etc/default/idle-shutdown
install -m 0644 idle-shutdown.service idle-shutdown.timer /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now idle-shutdown.timer

echo "--- dry run"
set -a; . /etc/default/idle-shutdown; set +a
/usr/local/sbin/idle-shutdown --dry-run

echo "--- Wake-on-LAN (needs 'Wake-on: g')"
for nic in $(ls /sys/class/net | grep -vE '^(lo|docker|veth|br-|virbr|tailscale)'); do
  printf '%s: ' "$nic"; ethtool "$nic" 2>/dev/null | grep -E '^\s+Wake-on:' | tr -d '\t' || echo "no ethtool info"
done
