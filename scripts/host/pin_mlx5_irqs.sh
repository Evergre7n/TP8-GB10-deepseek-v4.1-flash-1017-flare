#!/usr/bin/env bash
set -euo pipefail
TARGET_CPU="${1:-16}"

if systemctl is-active --quiet irqbalance 2>/dev/null; then
  systemctl stop irqbalance || true
  systemctl disable irqbalance || true
fi

count=0
for irq in $(grep -E "mlx5" /proc/interrupts | awk -F: '{print $1}' | tr -d ' '); do
  if [ -w "/proc/irq/${irq}/smp_affinity_list" ]; then
    echo "${TARGET_CPU}" > "/proc/irq/${irq}/smp_affinity_list"
    count=$((count + 1))
  fi
done
echo "Pinned ${count} mlx5 IRQs to CPU ${TARGET_CPU}"
