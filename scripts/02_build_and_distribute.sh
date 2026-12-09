#!/usr/bin/env bash
# Step 2: Checkout exact verified commits on Rank 0, apply the 3 TP8/GB10 patches + PyTorch 2.14.1 refcount fix,
#         compile self-contained `flare` binary, and distribute to all 8 GB10 nodes.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/cluster.env"

mkdir -p "${FLARE_SRC}" "${FLARE_BIN}" "${FLARE_CORES}" "${FLARE_PREFIX_CACHE}"

checkout_and_patch() {
  local url="$1" dir="$2" commit="$3" patch="$4"
  if [ ! -d "${dir}/.git" ]; then
    git clone "${url}" "${dir}"
  fi
  git -C "${dir}" fetch --all --tags
  git -C "${dir}" checkout -f "${commit}"
  git -C "${dir}" clean -fd
  git -C "${dir}" apply --check "${patch}"
  git -C "${dir}" apply "${patch}"
  echo "[OK] Patched $(basename "${dir}") @ ${commit:0:8}"
}

checkout_and_patch "https://github.com/NVIDIA/hyperflare-inference.git"   "${FLARE_SRC}/hyperflare-inference" "${HYPERFLARE_INFERENCE_COMMIT}"   "${REPO_ROOT}/patches/01-hyperflare-inference-7b9d84df.patch"

checkout_and_patch "https://github.com/local-inference-lab/hyperflare-recipes.git"   "${FLARE_SRC}/hyperflare-recipes" "${HYPERFLARE_RECIPES_COMMIT}"   "${REPO_ROOT}/patches/02-hyperflare-recipes-3cb90ec9.patch"

checkout_and_patch "https://github.com/local-inference-lab/flashinfer.git"   "${FLARE_SRC}/flashinfer" "${FLASHINFER_COMMIT}"   "${REPO_ROOT}/patches/03-flashinfer-1a4ac8ba.patch"

echo "=== Building self-contained Rust flare binary (release) ==="
cd "${FLARE_SRC}/hyperflare-inference"
cargo build --release -p flare-cli --bin flare
install -m 0755 target/release/flare "${FLARE_BIN}/flare"
BIN_SHA=$(sha256sum "${FLARE_BIN}/flare" | cut -c1-16)
echo "[OK] Built ${FLARE_BIN}/flare (sha256[:16]=${BIN_SHA})"

echo "=== Building uv Python export environment (hyperflare-recipes + local editable ignition & flashinfer) ==="
cd "${FLARE_SRC}/hyperflare-recipes"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python   --extra-index-url https://download.pytorch.org/whl/cu132   -e "${FLARE_SRC}/flashinfer"   -e "${FLARE_SRC}/hyperflare-inference/heliopause"   -e "${FLARE_SRC}/hyperflare-inference[prepare]"   -e ".[test,api-test]"

.venv/bin/python "${REPO_ROOT}/patches/apply_pytorch214_memory_snapshot_fix.py"

echo "=== Distributing flare binary & flare-agent.service to all 8 nodes ==="
for node in "${NODES[@]}"; do
  ssh "${FLARE_USER}@${node}" "mkdir -p ~/.local/lib/flare-agent ~/.config/systemd/user '${FLARE_BIN}' '${FLARE_CORES}' '${FLARE_PREFIX_CACHE}'"
  scp "${FLARE_BIN}/flare" "${FLARE_USER}@${node}:~/.local/lib/flare-agent/flare"
  scp "${FLARE_BIN}/flare" "${FLARE_USER}@${node}:${FLARE_BIN}/flare"
  scp "${REPO_ROOT}/systemd/flare-agent.service" "${FLARE_USER}@${node}:~/.config/systemd/user/flare-agent.service"
  ssh "${FLARE_USER}@${node}" "chmod +x ~/.local/lib/flare-agent/flare '${FLARE_BIN}/flare' && loginctl enable-linger ${FLARE_USER} 2>/dev/null || true && systemctl --user daemon-reload && systemctl --user enable --now flare-agent.service"
done
echo "All 8 flare-agent services online with identical flare binary (${BIN_SHA})."
