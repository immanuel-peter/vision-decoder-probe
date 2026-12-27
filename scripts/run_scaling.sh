#!/usr/bin/env bash
set -euo pipefail

PARENT="${1:?usage: scripts/run_scaling.sh <parent_slug> [batch_size]}"
BS="${2:-8}"
DATA_ROOT="${DATA_ROOT:-/data/vdp/data}"
CACHE_ROOT="${CACHE_ROOT:-/data/vdp/cache}"
RAW_ROOT="${RAW_ROOT:-/data/vdp/results_raw/${PARENT}_scaling}"
DEVICE="${DEVICE:-cuda}"

export HF_HOME="${HF_HOME:-/data/hf-cache}"

RES=$(uv run python -c "from vdp.adapters import get_adapter; print(get_adapter('${PARENT}').spec.default_resolution)")
mkdir -p "${RAW_ROOT}/correspondence"

for DATASET in diode kitti; do
  if [ ! -f "${CACHE_ROOT}/${DATASET}/${PARENT}_${RES}_full/manifest.json" ]; then
    echo "--- Extract ${DATASET} ---"
    uv run python -m vdp.extract --parent "${PARENT}" --images "${DATA_ROOT}/${DATASET}/val" --out "${CACHE_ROOT}/${DATASET}" --depths 8 --batch-size "${BS}" --include-projected --device "${DEVICE}"
  fi
done

if [ ! -f "${RAW_ROOT}/correspondence/${PARENT}_correspondence_spair_standardized.json" ]; then
  echo "--- Correspondence, raw and standardized ---"
  uv run python -m vdp.correspondence_run \
    --parent "${PARENT}" \
    --datasets navi scannet spair \
    --data-root "${DATA_ROOT}/correspondence" \
    --out-dir "${RAW_ROOT}/correspondence" \
    --depths 8 \
    --batch-size "${BS}" \
    --device "${DEVICE}" \
    --standardize-channels
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(( $(nproc) / 4 ))}"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES}"
else
  GPUS=($(nvidia-smi --query-gpu=index --format=csv,noheader))
fi
PIDS=()
probe() {
  local out="$1" dataset="$2" task="$3"
  shift 3
  if [ -f "${RAW_ROOT}/${out}.json" ]; then return; fi
  CUDA_VISIBLE_DEVICES="${GPUS[$(( ${#PIDS[@]} % ${#GPUS[@]} ))]}" uv run python -m vdp.geometry_run \
    --run "${CACHE_ROOT}/${dataset}/${PARENT}_${RES}_full" \
    --targets "${DATA_ROOT}/${dataset}/val_targets.npz" \
    --task "${task}" --head multiscale --match-capacity \
    --seeds 3 --epochs 10 --batch-size 8 --device cuda \
    --out "${RAW_ROOT}/${out}.json" "$@" > "${RAW_ROOT}/${out}.log" 2>&1 &
  PIDS+=($!)
}

echo "--- Geometry probes, logs in ${RAW_ROOT} ---"
probe diode_depth diode depth
probe diode_depth_standardized diode depth --standardize-channels
probe diode_normal_standardized diode normal --standardize-channels
probe kitti_depth_standardized kitti depth --standardize-channels
for PID in ${PIDS[@]+"${PIDS[@]}"}; do wait "${PID}"; done

uv run python scripts/compare_scaling.py --parent "${PARENT}" --raw-dir "${RAW_ROOT}"
