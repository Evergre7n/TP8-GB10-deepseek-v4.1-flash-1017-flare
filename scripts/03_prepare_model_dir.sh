#!/usr/bin/env bash
# Step 3: Assemble zero-copy hardlink export model directory across all 8 GB10 hosts.
#         Target 40-layer backbone shards (00001..00043) and Engram shards (00047..00048) are
#         100% untouched hardlinks to MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/cluster.env"

for node in "${NODES[@]}"; do
  echo "=== [${node}] Assembling ${EXPORT_MODEL_DIR} ==="
  ssh "${FLARE_USER}@${node}" "bash -s" <<EOF
set -euo pipefail
test -f "${BASE_MODEL_DIR}/config.json" || { echo "Missing BASE_MODEL_DIR=${BASE_MODEL_DIR} on ${node}" >&2; exit 1; }
rm -rf "${EXPORT_MODEL_DIR}"
cp -al "${BASE_MODEL_DIR}" "${EXPORT_MODEL_DIR}"

if [ -n "${CUSTOM_MTP_DIR}" ]; then
  for s in model-00044-of-00048.safetensors model-00045-of-00048.safetensors model-00046-of-00048.safetensors; do
    rm -f "${EXPORT_MODEL_DIR}/\${s}"
    ln "${CUSTOM_MTP_DIR}/\${s}" "${EXPORT_MODEL_DIR}/\${s}"
  done
  echo "  Overlayed custom MTP shards from ${CUSTOM_MTP_DIR}"
fi
ls -lh "${EXPORT_MODEL_DIR}/config.json" "${EXPORT_MODEL_DIR}/model-00001-of-00048.safetensors" "${EXPORT_MODEL_DIR}/model-00048-of-00048.safetensors"
EOF
done
