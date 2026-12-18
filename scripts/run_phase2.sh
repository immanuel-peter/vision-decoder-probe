#!/usr/bin/env bash
set -euo pipefail

PARENT="${1:?usage: scripts/run_phase2.sh <parent_slug> [e2_batch_size] [occ25_batch_size]}"
E2_BS="${2:-4}"
OCC_BS="${3:-8}"
DATA_ROOT="${DATA_ROOT:-/data/vdp/data}"
CACHE_ROOT="${CACHE_ROOT:-/data/vdp/cache}"

export HF_HOME="${HF_HOME:-/data/hf-cache}"

RES=$(uv run python -c "from vdp.adapters import get_adapter; print(get_adapter('${PARENT}').spec.default_resolution)")
TWO_CTX_DIR="/data/vdp/results_raw/${PARENT}/correspondence"
if [ ! -d "${TWO_CTX_DIR}" ] && [ "${PARENT}" = "qwen3_8" ]; then
  TWO_CTX_DIR="/data/vdp/results_raw/correspondence"
fi

echo "=== Phase 2 (E2 + E3): parent=${PARENT} res=${RES} e2_bs=${E2_BS} occ_bs=${OCC_BS} ==="

if [ ! -f "results/${PARENT}_e2/summary.json" ]; then
  echo "--- E2: Shared-Context Cross-View Correspondence ---"
  uv run python -m vdp.context \
    --parent "${PARENT}" \
    --datasets navi scannet spair \
    --data-root "${DATA_ROOT}/correspondence" \
    --two-ctx-dir "${TWO_CTX_DIR}" \
    --out-dir "results/${PARENT}_e2" \
    --depths 8 \
    --batch-size "${E2_BS}"
fi

if [ ! -f "${CACHE_ROOT}/occlusion_25/${PARENT}_${RES}_pool4/manifest.json" ]; then
  echo "--- E3 prep: Extract Occlusion 25% (2000 imgs, pool4) ---"
  uv run python -m vdp.extract \
    --parent "${PARENT}" \
    --images "${DATA_ROOT}/perturbations/occlusion_25" \
    --out "${CACHE_ROOT}/occlusion_25" \
    --depths 8 \
    --pool 4 \
    --batch-size "${OCC_BS}" \
    --include-projected
fi

if [ ! -f "results/${PARENT}_e3/summary.json" ]; then
  echo "--- E3: First-Token & Summed Multi-Token Logit Readout ---"
  uv run python -m vdp.readout \
    --parent "${PARENT}" \
    --clean-images "${DATA_ROOT}/imagenet100/validation" \
    --occ25-images "${DATA_ROOT}/perturbations/occlusion_25" \
    --occ50-images "${DATA_ROOT}/perturbations/occlusion_l4" \
    --clean-cache "${CACHE_ROOT}/imagenet100/${PARENT}_${RES}_pool4" \
    --occ25-cache "${CACHE_ROOT}/occlusion_25/${PARENT}_${RES}_pool4" \
    --occ50-cache "${CACHE_ROOT}/occlusion_l4/${PARENT}_${RES}_pool4" \
    --labels "${DATA_ROOT}/imagenet100/validation_labels.json" \
    --out-dir "results/${PARENT}_e3"
fi

echo "=== DONE Phase 2: ${PARENT} ==="
