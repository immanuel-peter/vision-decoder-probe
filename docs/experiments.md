# Experiments

All four experiments read a single BF16 prefill pass with zero generated tokens. Image tokens sit after a fixed parent prefix and before any user text, so E1/E2 image-token states are prompt-free (checked by causal-invariance parity, see below).

Before extraction, every parent passes the `output_hidden_states` check in `vdp.parity` and `scripts/check_projected_parity.py` (against `vtb`). Four parents fail the causal-invariance check in BF16: Nemotron 3 Omni, Nemotron 3.5 Bolt, Nemotron 3.5 Super, and Qwen4. Follow-up runs point to rounding, not a leak from later tokens:

- **Nemotron 3 Omni:** the largest leak over its first 13 layers is about 10 in BF16, 1e-5 in float32, and exactly 0 in float64.
- **Nemotron 3.5 Bolt:** the gap at the last layer, relative to the norm of the image tokens, falls from 0.19 in BF16 to 6e-6 in float32.
- **Nemotron 3.5 Super:** the same gap is 0.63 in BF16, 0.45 in float32, and 2e-5 in float32 without the fused GPU kernels.
- **Qwen4:** the same gap is 0.43 in BF16, 0.20 in float32, and 9e-4 in float32 with expert choices held fixed. Rounding flips nearly tied expert choices, which magnifies the gap.

## E1 · Residual-Stream Probes

- **What:** Capture image-token hidden states after 8 even relative decoder depths (`llm@0.125` … `llm@1.0`) plus `projected`, mapped to a square raster grid.
- **Axes:**
  - Recognition: ImageNet-100 (1% & 100%), `pool4`, attention readout, 512-d matched PCA + channel standardization.
  - Geometry: DIODE depth (`d1`) & normals (`mean_deg`), KITTI depth (`d1`), unpooled multiscale head, 512-d matched PCA.
  - Cross-view: NAVI (`recall@2cm`), ScanNet (`recall@10px`), SPair-71k (`PCK@0.1`), training-free Probe3D.
  - Occlusion: ImageNet-100 50% kept, fixed clean readout.
- **Metric:** `Δ(k) = score[llm@k] − score[projected]` across 3 seeds with 10,000-resample 95% paired bootstrap CIs.
- **Channel-scaling control:** The recognition probes standardize channels; the published geometry probes and cross-view matching do not. `scripts/run_scaling.sh <slug>` reruns the six spatial tests with standardized channels (geometry: training split statistics; matching: statistics over every view in the dataset) and writes `results/<slug>_scaling/summary.json`. Set `DEVICE=auto` to split a model too large for one GPU across all visible GPUs. All 48 last-layer drops (8 parents, 6 tests) stay clearly below the projector, but many drops in the first half of the decoder shrink or reverse. The intervals don't cover probe-training noise: in Bolt's DIODE depth rerun, switching between two nearly tied learning rates moved scores by up to 0.016.
- **Run:** `vdp.extract` → `vtb.probe_run`, `vdp.geometry_run`, `vdp.correspondence_run`, `vdp.perturbation_run` → `scripts/summarize_e1.py`.

## E2 · Shared-Context Cross-View

- **What:** Run two views of the same scene (NAVI, ScanNet, SPair-71k) in **one shared context** (`[prefix, imgA, imgB]`) vs. **two separate contexts**, probing correspondence at all 8 decoder depths.
- **Control:** Swapped image order (`[prefix, imgB, imgA]`) to measure causal order asymmetry.
- **Metric:** `gain(k) = corr[1 ctx] − corr[2 ctx]` with 95% paired bootstrap CIs.
- **Run:** `uv run python -m vdp.context --parent <slug> --datasets navi scannet spair ...`

## E3 · First-Token & Summed Logit Readout

- **What:** Prefill ImageNet-100 test images (0%, 25%, 50% occlusion) followed by the fixed stem `"This is a photo of a"` and score next-token logits over the 100 class names without sampling.
- **Control:** Multi-token class names use exact summed log-probabilities over the full name (reusing the `[prefix + image + stem]` KV cache).
- **Metric:** `gap = acc[summed log-prob] − acc[probe]` (vs. both `projected` and `llm@1.0`) with 95% paired bootstrap CIs.
- **Run:** `uv run python -m vdp.readout --parent <slug> ...`

## E4 · KV-Cache Visual-Token Pruning

- **What:** Drop visual tokens from prefill on the E3 clean test set and stem at keep rates `75%`, `50%`, `25%`, and `10%` (preserving original 2D RoPE / M-RoPE positions for kept tokens).
- **Rules:** `random` (3 seeds), `uniform` (2D strided grid), and `edges_first` (outer border rings dropped first).
- **Metrics:**
  - `KL(p_full || p_pruned)` over the full vocabulary at the final stem token.
  - Top-1 next-token agreement and 100-class accuracy retention.
  - Tower spectral redundancy at `projected` (`normalized_effective_rank = erank / N`, pairwise cosine, PCA-95 dim fraction).
- **Run:** `uv run python -m vdp.prune --parent <slug> ...`
