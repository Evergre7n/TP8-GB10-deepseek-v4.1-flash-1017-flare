#!/usr/bin/env bash
# Step 4: Generate publisher signing key + API key on Rank 0, distribute public key to all 8 nodes,
#         and pair the 8-node Orbit cluster.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/cluster.env"

if [ ! -f "${API_KEY_FILE}" ]; then
  openssl rand -hex 24 > "${API_KEY_FILE}"
  chmod 600 "${API_KEY_FILE}"
  echo "Generated API key at ${API_KEY_FILE}"
fi

echo "=== Generating / checking Flare local signing key (${PUBLISHER_NAMESPACE}) ==="
"${FLARE_BIN}/flare" trust keygen --namespace "${PUBLISHER_NAMESPACE}" 2>/dev/null || true
PUB_JSON=$(ls -1 "${HOME}/.cache/flare/publishers/"*.json | head -n 1)
PUB_FP=$(basename "${PUB_JSON}" .json)
echo "Publisher fingerprint: ${PUB_FP}"

for node in "${NODES[@]}"; do
  ssh "${FLARE_USER}@${node}" "mkdir -p ~/.cache/flare/publishers"
  scp "${PUB_JSON}" "${FLARE_USER}@${node}:~/.cache/flare/publishers/${PUB_FP}.json"
done

echo "=== Pairing 8-node Orbit cluster (${ORBIT_CLUSTER}) ==="
ENDPOINTS=()
for node in "${NODES[@]}"; do
  ENDPOINTS+=("${node}:29900")
done
"${FLARE_BIN}/flare" orbit pair --cluster "${ORBIT_CLUSTER}" "${ENDPOINTS[@]}" || true
"${FLARE_BIN}/flare" orbit status --cluster "${ORBIT_CLUSTER}"
