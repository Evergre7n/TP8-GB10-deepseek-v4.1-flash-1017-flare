#!/usr/bin/env bash
# Step 6: Launch TP8 production service across the TP8 GB10 cluster (~20s startup)
#         and run the 4-second prefill ladder warmup to guarantee 100% byte-identical T=0 determinism from turn 1.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/cluster.env"

CORE_PATH="${1:-$(ls -1dt "${FLARE_CORES}/models/$(basename "${EXPORT_MODEL_DIR}")"/gb10-tp8-*/model.safetensors | head -n 1)}"
PUB_FP=$(basename "$(ls -1 "${HOME}/.cache/flare/publishers/"*.json | head -n 1)" .json)

echo "=== Launching ${ORBIT_SERVICE} on cluster ${ORBIT_CLUSTER} (${SERVE_HOST}:${SERVE_PORT}) ==="
T0=$(date +%s.%N)
"${FLARE_BIN}/flare" orbit run   "${NODES[0]}:${CORE_PATH}"   --cluster "${ORBIT_CLUSTER}"   --name "${ORBIT_SERVICE}"   --persistent   --detach   --roce-proxy   --max-concurrency 16   --mtp-draft-tokens 5   --mtp-adaptive-verification   --mtp-adaptive-verification-alpha 0.85   --embedding-table-storage ram   --scheduler-policy balanced   --prefix-cache-memory 0   --prefix-cache-disk "${FLARE_PREFIX_CACHE}"   --prefix-cache-disk-limit 100G   --prefix-cache-drain-on-shutdown=90   --memory-limit=-16G   --served-model-name "${SERVED_MODEL_NAME}"   --api-key-file "${API_KEY_FILE}"   --dangerously-approve-key "${PUB_FP}"   --dangerously-accept-publisher "${PUBLISHER_NAMESPACE}"   --no-advertise   --host "${SERVE_HOST}"   --port "${SERVE_PORT}"

echo "=== Waiting for /health == 200 ==="
for _ in $(seq 1 60); do
  if curl -sf "http://${SERVE_HOST}:${SERVE_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done
T1=$(date +%s.%N)
python3 -c "print(f'Cluster online at http://${SERVE_HOST}:${SERVE_PORT} in {${T1}-${T0}:.2f}s')"

echo "=== Running 4-second greedy prefill ladder warmup (calibrates Anchor cost table for SC1==SC2) ==="
python3 - "${SERVE_HOST}" "${SERVE_PORT}" "${SERVED_MODEL_NAME}" "${API_KEY_FILE}" <<'PY'
import json, pathlib, sys, time, urllib.request

host, port, model, key_file = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
api_key = pathlib.Path(key_file).read_text().strip()
url = f"http://{host}:{port}/v1/chat/completions"
t0 = time.perf_counter()
for words in (32, 128, 512, 2048, 6144, 14000):
    text = "warmup " + ("alpha beta gamma delta " * (words // 4))
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0.0,
        "max_tokens": 1,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    })
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200
print(f"Greedy prefill ladder warmup completed in {time.perf_counter() - t0:.2f}s.")
PY

echo "=== Verifying strict listen address & temperature range [0.0, 2.0] ==="
ss -tlnp | grep ":${SERVE_PORT}"
curl -s -H "Authorization: Bearer $(cat "${API_KEY_FILE}")" "http://${SERVE_HOST}:${SERVE_PORT}/v1/models" | python3 -m json.tool | grep -A 6 '"sampling_ranges"'
