#!/usr/bin/env bash
set -euo pipefail
FLOOR_MIB="${UMA_FLOOR_MIB:-1024}"

# Disable deep CPU idle states across all 20 cores on GB10 so RDMA & CUDA event polling never stall
for f in /sys/devices/system/cpu/cpu*/cpuidle/state*/disable; do
  if [ -f "$f" ] && [[ "$f" != *"state0/disable" ]]; then
    echo 1 > "$f" 2>/dev/null || true
  fi
done

echo "GB10 UMA sentinel active (hard floor = ${FLOOR_MIB} MiB)"
while true; do
  avail_kib=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  avail_mib=$((avail_kib / 1024))
  if [ "${avail_mib}" -lt "${FLOOR_MIB}" ]; then
    echo "[WARN] MemAvailable=${avail_mib} MiB < ${FLOOR_MIB} MiB floor; killing flare worker to prevent UMA lockup" >&2
    pkill -9 -f "flare-.* run " || pkill -9 -f "flare run " || true
    sleep 5
  fi
  sleep 1
done
