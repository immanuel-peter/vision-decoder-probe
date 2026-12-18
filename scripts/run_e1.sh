#!/usr/bin/env bash
set -euo pipefail

PARENT="${1:?usage: scripts/run_e1.sh <parent_slug> [batch_size]}"
BS="${2:-8}"
DATA_ROOT="${DATA_ROOT:-/data/vdp/data}"
CACHE_ROOT="${CACHE_ROOT:-/data/vdp/cache}"
RAW_ROOT="${RAW_ROOT:-/data/vdp/results_raw/${PARENT}}"
OUT_DIR="results/${PARENT}_e1"

export HF_HOME="${HF_HOME:-/data/hf-cache}"

RES=$(uv run python -c "from vdp.adapters import get_adapter; print(get_adapter('${PARENT}').spec.default_resolution)")
echo "=== E1 Sweep: parent=${PARENT} resolution=${RES} batch_size=${BS} ==="
mkdir -p "${RAW_ROOT}/correspondence"

if [ ! -f "${CACHE_ROOT}/diode/${PARENT}_${RES}_full/manifest.json" ]; then
  echo "--- [1/5] Extract DIODE val ---"
  uv run python -m vdp.extract --parent "${PARENT}" --images "${DATA_ROOT}/diode/val" --out "${CACHE_ROOT}/diode" --depths 8 --batch-size "${BS}" --include-projected
fi

if [ ! -f "${CACHE_ROOT}/kitti/${PARENT}_${RES}_full/manifest.json" ]; then
  echo "--- [2/5] Extract KITTI val ---"
  uv run python -m vdp.extract --parent "${PARENT}" --images "${DATA_ROOT}/kitti/val" --out "${CACHE_ROOT}/kitti" --depths 8 --batch-size "${BS}" --include-projected
fi

if [ ! -f "${CACHE_ROOT}/occlusion_l4/${PARENT}_${RES}_pool4/manifest.json" ]; then
  echo "--- [3/5] Extract Occlusion l4 ---"
  uv run python -m vdp.extract --parent "${PARENT}" --images "${DATA_ROOT}/perturbations/occlusion_l4" --out "${CACHE_ROOT}/occlusion_l4" --depths 8 --pool 4 --batch-size "${BS}" --include-projected
fi

if [ ! -f "${CACHE_ROOT}/imagenet100/${PARENT}_${RES}_pool4/manifest.json" ]; then
  echo "--- [4/5] Extract ImageNet-100 val ---"
  uv run python -m vdp.extract --parent "${PARENT}" --images "${DATA_ROOT}/imagenet100/validation" --out "${CACHE_ROOT}/imagenet100" --depths 8 --pool 4 --batch-size "${BS}" --include-projected
fi

if [ ! -f "${RAW_ROOT}/correspondence/${PARENT}_correspondence_spair.json" ]; then
  echo "--- [5/5] Cross-view Correspondence (NAVI, ScanNet, SPair-71k) ---"
  uv run python -m vdp.correspondence_run \
    --parent "${PARENT}" \
    --datasets navi scannet spair \
    --data-root "${DATA_ROOT}/correspondence" \
    --out-dir "${RAW_ROOT}/correspondence" \
    --depths 8 \
    --batch-size "${BS}"
fi

echo "--- Probes: Recognition 100% ---"
if [ ! -f "${RAW_ROOT}/recognition_100.json" ]; then
  uv run python -m vtb.probe_run \
    --run "${CACHE_ROOT}/imagenet100/${PARENT}_${RES}_pool4" \
    --labels "${DATA_ROOT}/imagenet100/validation_labels.json" \
    --readout attention --match-capacity --standardize-channels \
    --label-fraction 1.0 --seeds 3 --epochs 20 --save-predictions --device cuda \
    --out "${RAW_ROOT}/recognition_100.json"
fi

echo "--- Probes: Recognition 1% ---"
if [ ! -f "${RAW_ROOT}/recognition_1.json" ]; then
  uv run python -m vtb.probe_run \
    --run "${CACHE_ROOT}/imagenet100/${PARENT}_${RES}_pool4" \
    --labels "${DATA_ROOT}/imagenet100/validation_labels.json" \
    --readout attention --match-capacity --standardize-channels \
    --label-fraction 0.01 --seeds 3 --epochs 20 --save-predictions --device cuda \
    --out "${RAW_ROOT}/recognition_1.json"
fi

echo "--- Probes: Occlusion 50% ---"
if [ ! -f "${RAW_ROOT}/occlusion_l4.json" ]; then
  uv run python -m vdp.perturbation_run \
    --clean-run "${CACHE_ROOT}/imagenet100/${PARENT}_${RES}_pool4" \
    --perturbed-runs "occlusion_l4=${CACHE_ROOT}/occlusion_l4/${PARENT}_${RES}_pool4" \
    --labels "${DATA_ROOT}/imagenet100/validation_labels.json" \
    --transform-manifest "${DATA_ROOT}/perturbations/transforms.manifest.json" \
    --readout attention --standardize-channels \
    --seeds 3 --epochs 20 --device cuda \
    --out "${RAW_ROOT}/occlusion_l4.json"
fi

echo "--- Probes: DIODE depth ---"
if [ ! -f "${RAW_ROOT}/diode_depth.json" ]; then
  uv run python -m vdp.geometry_run \
    --run "${CACHE_ROOT}/diode/${PARENT}_${RES}_full" \
    --targets "${DATA_ROOT}/diode/val_targets.npz" \
    --task depth --head multiscale --match-capacity \
    --seeds 3 --epochs 10 --batch-size 8 --device cuda \
    --out "${RAW_ROOT}/diode_depth.json"
fi

echo "--- Probes: DIODE normal ---"
if [ ! -f "${RAW_ROOT}/diode_normal.json" ]; then
  uv run python -m vdp.geometry_run \
    --run "${CACHE_ROOT}/diode/${PARENT}_${RES}_full" \
    --targets "${DATA_ROOT}/diode/val_targets.npz" \
    --task normal --head multiscale --match-capacity \
    --seeds 3 --epochs 10 --batch-size 8 --device cuda \
    --out "${RAW_ROOT}/diode_normal.json"
fi

echo "--- Probes: KITTI depth ---"
if [ ! -f "${RAW_ROOT}/kitti_depth.json" ]; then
  uv run python -m vdp.geometry_run \
    --run "${CACHE_ROOT}/kitti/${PARENT}_${RES}_full" \
    --targets "${DATA_ROOT}/kitti/val_targets.npz" \
    --task depth --head multiscale --match-capacity \
    --seeds 3 --epochs 10 --batch-size 8 --device cuda \
    --out "${RAW_ROOT}/kitti_depth.json"
fi

echo "--- Summarize E1 -> ${OUT_DIR} ---"
uv run python scripts/summarize_e1.py \
  --parent "${PARENT}" \
  --raw-dir "${RAW_ROOT}" \
  --cache-dir "${CACHE_ROOT}" \
  --out-dir "${OUT_DIR}"

echo "=== DONE E1: ${PARENT} ==="
