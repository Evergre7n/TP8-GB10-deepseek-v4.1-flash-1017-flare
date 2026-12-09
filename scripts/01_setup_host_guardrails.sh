#!/usr/bin/env bash
# Step 1: Install 2200 MHz GPU clock cap, 1024 MiB UMA floor + CPU deep-idle disabler,
#         ConnectX-7 mlx5 IRQ pinning (CPU 16), and ulimit/sysctl tuning across all 8 GB10 hosts.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/cluster.env"

for node in "${NODES[@]}"; do
  echo "=== [${node}] Installing GB10 hardware guardrails ==="
  scp "${REPO_ROOT}/scripts/host/pin_mlx5_irqs.sh"       "${REPO_ROOT}/scripts/host/uma_sentinel_keeper.sh"       "${REPO_ROOT}/systemd/gb10-clock-cap.service"       "${REPO_ROOT}/systemd/gb10-mlx5-irq-pin.service"       "${REPO_ROOT}/systemd/gb10-uma-sentinel.service"       "${FLARE_USER}@${node}:/tmp/"

  ssh "${FLARE_USER}@${node}" "sudo bash -s" <<'EOF'
set -euo pipefail
install -m 0755 /tmp/pin_mlx5_irqs.sh /usr/local/bin/pin_mlx5_irqs.sh
install -m 0755 /tmp/uma_sentinel_keeper.sh /usr/local/bin/uma_sentinel_keeper.sh
install -m 0644 /tmp/gb10-clock-cap.service /etc/systemd/system/gb10-clock-cap.service
install -m 0644 /tmp/gb10-mlx5-irq-pin.service /etc/systemd/system/gb10-mlx5-irq-pin.service
install -m 0644 /tmp/gb10-uma-sentinel.service /etc/systemd/system/gb10-uma-sentinel.service

cat >/etc/security/limits.d/99-flare-rdma.conf <<'LIM'
* soft memlock unlimited
* hard memlock unlimited
* soft nofile 1048576
* hard nofile 1048576
LIM

systemctl daemon-reload
systemctl enable --now gb10-clock-cap.service gb10-mlx5-irq-pin.service gb10-uma-sentinel.service
systemctl is-active gb10-clock-cap.service gb10-mlx5-irq-pin.service gb10-uma-sentinel.service
EOF
done
echo "All 8 GB10 hosts armed: 2200 MHz cap + UMA 1024 MiB sentinel + CPU deep-idle off + mlx5 IRQs -> CPU 16."
