#!/usr/bin/env bash
# Step 5: Drop page caches across all 8 GB10 UMA hosts, then export & sign the TP8 Core on Rank 0.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/cluster.env"

echo "=== Stopping any running Orbit service & dropping Linux page caches on 8 UMA hosts ==="
"${FLARE_BIN}/flare" orbit stop --cluster "${ORBIT_CLUSTER}" "${ORBIT_SERVICE}" 2>/dev/null || true
for node in "${NODES[@]}"; do
  ssh "${FLARE_USER}@${node}" "sync && echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null && awk '/MemAvailable/ {print "${node}: " \$2/1024 " MiB available"}' /proc/meminfo"
done

echo "=== Exporting TP8 BF16-MLA Core (135 CUDA Graphs, 0-ULP 320-padded MoE, 32KiB TwoShot RoCE) ==="
export PATH="${FLARE_BIN}:${FLARE_SRC}/hyperflare-recipes/.venv/bin:${PATH}"
export B12X_MHC_PDL=1
export B12X_ROCE_PIPE_THRESHOLD=32768

"${FLARE_SRC}/hyperflare-recipes/.venv/bin/ignition" export "${EXPORT_MODEL_DIR}"   --ranks 8   --gpus 0   --core-cache "${FLARE_CORES}"   --mla-compute-mode bf16   --max-concurrency 32   --mtp-draft-tokens 5   --mtp-only   --speculative-token-capacity 256   --speculative-graph-budget 80   --prefill-chunk-size 16384   --image-concurrency 4   --expert-scale-compression native   --draft-head-quantization nvfp4   --markov-head-quantization fp8   --vocabulary-parallel-sampling   --row-shard-prefill   --row-shard-attention

LATEST_CORE=$(ls -1dt "${FLARE_CORES}/models/$(basename "${EXPORT_MODEL_DIR}")"/gb10-tp8-*/model.safetensors | head -n 1)
echo "[OK] Exported TP8 Core: ${LATEST_CORE}"
