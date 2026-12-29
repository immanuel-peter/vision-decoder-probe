# Past the Projector: Experiments

This is the technical reference for **Past the Projector** (repo `vision-decoder-probe`): measurement protocols, validity checks, controls, dataset layout, and reproduction commands. Interpretation and headline findings belong in the forthcoming blog post and preprint.

| Artifact | Location or status |
|---|---|
| Code | [`vision-decoder-probe`](https://github.com/immanuel-peter/vision-decoder-probe) |
| Results dataset | [`immanuelpeter/vdp-results`](https://huggingface.co/datasets/immanuelpeter/vdp-results/tree/v1.0.0) (tag `v1.0.0`) |
| Blog post | [Past the Projector](https://ipeter.dev/blog/past-the-projector) |
| Preprint | Forthcoming |

## Contents

- [Scope](#scope)
- [Common setup](#common-setup)
- [Coverage](#coverage)
- [Validity checks](#validity-checks)
- [E1: Residual-stream probes](#e1-residual-stream-probes)
- [E2: Shared-context cross-view correspondence](#e2-shared-context-cross-view-correspondence)
- [E3: First-token and summed-log-probability readout](#e3-first-token-and-summed-log-probability-readout)
- [E4: Visual-token pruning](#e4-visual-token-pruning)
- [Supplementary: Prefix ablation](#supplementary-prefix-ablation)
- [Results dataset layout](#results-dataset-layout)
- [Caveats for reuse](#caveats-for-reuse)
- [Reproduction](#reproduction)
- [Glossary](#glossary)

## Scope

Past the Projector asks what happens to vision-tower information after a vision-language model's projector places image features into the language-model decoder. Four experiments examine that question from different directions:

| Experiment | Question |
|---|---|
| **E1 · Residual-stream probes** | Does the decoder preserve, sharpen, or discard tower features across depth? |
| **E2 · Shared-context correspondence** | Does placing two views in one causal context improve cross-view matching? |
| **E3 · Readout** | How much probe-available information is extracted by zero-shot next-token readout? |
| **E4 · Pruning** | How much visual-token removal can the decoder tolerate, and how does that relate to tower redundancy? |

All four experiments use a single BF16 prefill pass with zero generated tokens. Unless an experiment explicitly adds a readout stem, image tokens follow a fixed parent-specific prefix and precede any user text. E1 and E2 therefore measure image-token states without a task prompt, subject to the causal-invariance caveat in [Validity checks](#validity-checks).

The eight parents are identified throughout by the slugs in the [README roster](../README.md#roster). Summaries record each parent's Hugging Face `model_id` and weight `revision`.

## Common setup

### Reference points

Each parent is measured at nine reference points:

- **`projected`**: vision-tower features after the projector, before the decoder. This is the baseline for E1 comparisons.
- **`llm@k`**: image-token residual-stream states at eight evenly spaced relative decoder depths, from approximately `llm@0.125` through `llm@1.0`.

For each parent, Python’s `round(num_layers * i / 8)` gives the one-based layer for each `i` from 1 to 8. Depth labels use `layer / num_layers`. `llm@1.0` is the last block’s output before final normalization. Each `summary.json` records `num_layers` and `layer_indices`. Captured image tokens are mapped back to their square raster grid before spatial probes or correspondence scoring.

### Comparisons and intervals

E1 reports

```text
Δ(k) = score[llm@k] − score[projected].
```

Most metrics are higher-is-better, so a positive Δ is an improvement over `projected`. DIODE surface-normal error (`mean_deg`) is lower-is-better; for that axis, a negative Δ is an improvement. Each summary's `higher_is_better` field removes any ambiguity.

95% confidence intervals use 10,000 bootstrap resamples (seed 0). Probe comparisons average scores across seeds per item before paired resampling over images or correspondence pairs. E4 averages random pruning runs first and uses paired resampling only for accuracy changes. Intervals cover evaluation resampling only (see [Caveats for reuse](#caveats-for-reuse)).

Probes measure extractable information, not information the parent necessarily uses (see [Caveats for reuse](#caveats-for-reuse)).

## Coverage

All eight parents completed E1, E2, E3, and the E1 channel-scaling control. E4 covers only the five slugs implemented in `vdp.prune`; `qwen4_35b_a3b`, `nemotron35_bolt`, and `nemotron35_super` have no E4 implementation in this release.

| Parent slug | E1 | E2 | E3 | E4 | E1 scaling control |
|---|:---:|:---:|:---:|:---:|:---:|
| `qwen3_8` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `qwen4_35b_a3b` | ✓ | ✓ | ✓ | — | ✓ |
| `inkling2_mini` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `muse_glimmer` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `gemma4_31b` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `nemotron3_omni` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `nemotron35_bolt` | ✓ | ✓ | ✓ | — | ✓ |
| `nemotron35_super` | ✓ | ✓ | ✓ | — | ✓ |

The supplementary prefix ablation was run for `qwen3_8` only.

## Validity checks

Extraction is gated by three checks.

1. **Hidden-state parity** (absolute maximum difference ≤ `1e-2`). `vdp.parity` verifies that the residual-stream hook captures the same image-token states as the model's stock `output_hidden_states` path.
2. **Projected-feature parity** (absolute maximum difference ≤ `5e-2`). `scripts/check_projected_parity.py` verifies that this repository's `projected` features match the corresponding `vision-tower-bench` (`vtb`) adapter for the same parent and preprocessing.
3. **Causal invariance** (CLI absolute maximum difference ≤ `1e-5`). The parity suite changes only text appended after the image and verifies that earlier image-token states do not change. In an exactly causal decoder they should be invariant.

All parents pass the first two gates. Four parents fail the causal-invariance gate in BF16. Follow-up runs at higher precision, without fused kernels, or with MoE expert choices held fixed attribute the failures primarily to numerical effects rather than information leaking backward from later tokens:

| Parent slug | BF16 observation | Higher-precision follow-up |
|---|---|---|
| `nemotron3_omni` | Largest discrepancy over the first 13 layers is approximately 10 in absolute hidden-state units | Approximately `1e-5` in float32 and exactly 0 in float64 |
| `nemotron35_bolt` | Final-layer discrepancy is 0.19 relative to the image-token norm | `6e-6` in float32 |
| `nemotron35_super` | Final-layer relative discrepancy is 0.63 | 0.45 in float32; `2e-5` in float32 without fused GPU kernels |
| `qwen4_35b_a3b` | Final-layer relative discrepancy is 0.43 | 0.20 in float32; `9e-4` in float32 with expert choices held fixed |

For `qwen4_35b_a3b`, BF16 rounding can flip nearly tied expert-routing choices, which magnifies an initially small numerical difference. Results for these four parents are BF16 measurements and should be reused with this qualification.

## E1: Residual-stream probes

Image-token states are captured at `projected` and the eight `llm@k` depths. Four probe families are evaluated:

| Axis | Data | Metric | Readout |
|---|---|---|---|
| Recognition | ImageNet-100, probes trained with 1% or 100% of the labelled training pool | Top-1 test accuracy | Features pooled to a 4×4 grid (`pool4`); attention readout; 512-dimensional matched-capacity PCA; channel standardization |
| Geometry | DIODE depth and surface normals; KITTI depth | DIODE `d1` and mean normal angle (`mean_deg`); KITTI `d1` | Unpooled multiscale head; 512-dimensional matched-capacity PCA |
| Cross-view correspondence | NAVI, ScanNet, and SPair-71k view pairs | NAVI `recall@2cm`; ScanNet `recall@10px`; SPair-71k `PCK@0.1` | Training-free Probe3D matching |
| Occlusion robustness | ImageNet-100 with a 50%-kept occluded variant | Top-1 accuracy | Readout fitted on clean features and evaluated under occlusion |

The extraction sweep covers 13,000 ImageNet-100 images, 2,000 occluded images, 771 DIODE images, and 1,000 KITTI images. Correspondence uses 555 NAVI pairs, 1,500 ScanNet pairs, and 3,600 SPair-71k pairs. Exact per-parent extraction settings and cache statistics are recorded in each E1 summary.

### Channel-scaling control

The primary recognition probes standardize feature channels. The primary geometry and correspondence measurements do not. Because channel scale alone can affect probe and matching geometry, a separate control reruns all six spatial tests with standardized channels:

- Geometry uses channel statistics from the training split.
- Correspondence uses channel statistics over all views in the relevant dataset.

The control is stored separately from the primary E1 result and does not overwrite it. Under channel standardization, all 48 final-layer spatial scores — eight parents × six tests — remain worse than `projected` under each metric's direction of improvement. Many drops in the first half of the decoder, however, shrink or reverse. The primary and standardized series must therefore not be mixed when describing depth trends.

**Outputs:** `results/<slug>_e1/` and `results/<slug>_scaling/` (layout and schema in [Results dataset layout](#results-dataset-layout)).

## E2: Shared-context cross-view correspondence

Each NAVI, ScanNet, and SPair-71k pair from E1 is evaluated in two configurations:

- **Two contexts:** each view is encoded separately as `[prefix, image]`.
- **One context:** both views are encoded together as `[prefix, image A, image B]`.

Correspondence is scored from image-token states at all eight decoder depths using the same training-free Probe3D procedure as E1. The primary comparison is

```text
gain(k) = correspondence[one context at llm@k] − correspondence[two contexts at llm@k].
```

Because the shared sequence is causal, image B can attend to image A but image A cannot attend to image B. The experiment therefore also runs the swapped order, `[prefix, image B, image A]`. Summaries report `gain_ab`, `gain_ba`, their paired bootstrap intervals, and `swap_diff_ab_minus_ba` as an order-asymmetry measurement.

**Outputs:** `results/<slug>_e2/` (layout and schema in [Results dataset layout](#results-dataset-layout)).

## E3: First-token and summed-log-probability readout

ImageNet-100 test images are prefilled with the fixed stem

```text
This is a photo of a
```

No token is sampled. At the position following the stem, class scores are computed in two ways:

- **First-token readout:** compare the next-token log-probability of each class name's leading token; classes sharing a leading token are not resolved separately.
- **Summed-log-probability readout:** for a class name tokenized into multiple tokens, sum its exact token log-probabilities without length normalization, reusing the `[prefix + image + stem]` KV cache.

The same procedure is run for clean images and for 25% and 50% occlusion, with 300 test images per condition. Readout is compared against probes retrained on clean features for this cohort at `projected` and `llm@1.0`, not the released E1 probes:

```text
gap = readout accuracy − probe accuracy.
```

Summaries include first-token and summed-log-probability gaps against both probe reference points, with 95% paired bootstrap intervals.

**Outputs:** `results/<slug>_e3/summary.json` (schema in [Results dataset layout](#results-dataset-layout)).

## E4: Visual-token pruning

E4 uses the 300-image clean ImageNet-100 cohort and the same `"This is a photo of a"` stem as E3. A run retains 100%, 75%, 50%, 25%, or 10% of the visual tokens and forwards only the retained tokens through the decoder. Original 2D RoPE or M-RoPE positions are preserved for retained tokens.

Three deterministic or seeded selection rules are compared:

| Rule | Selection |
|---|---|
| `random` | Uniformly sampled retained tokens, averaged over three seeds |
| `uniform` | A regular two-dimensional strided subgrid |
| `edges_first` | Outer spatial rings are removed first, retaining the centre longest |

At the final stem position, summaries report:

- `KL(p_full || p_pruned)` over the full vocabulary;
- top-1 next-token agreement with the unpruned run;
- 100-class first-token accuracy change;
- 95% paired bootstrap intervals.

Each summary also records a `keep=1.0` parity check and tower-redundancy statistics computed at `projected`: effective rank, normalized effective rank (`effective_rank / num_visual_tokens`), mean pairwise cosine similarity, and the fraction of dimensions required for 95% PCA variance.

Token counts and raster dimensions vary by parent and are recorded as `grid_hw` and `num_visual_tokens` in each summary.

**Outputs:** `results/<slug>_e4/summary.json` (schema in [Results dataset layout](#results-dataset-layout)).

## Supplementary: Prefix ablation

A Qwen3.8-only control tests whether the fixed pre-image prefix changes the E1-style measurements. It compares three prefixes:

- an empty prefix;
- the default user-turn prefix;
- a system-plus-user prefix.

Recognition on a 2,000-image ImageNet-100 subset and NAVI correspondence are evaluated at four depths — layers 16, 32, 48, and 64 — rather than the main eight-depth schedule.

**Output:** `results/qwen3_8_prefix_ablation/summary.json` (prefix definitions and token IDs, per-layer recognition and NAVI scores, and paired differences from the default prefix).

## Results dataset layout

The Hugging Face dataset contains JSON results only. It does not contain evaluation images, model weights, residual-stream caches, or activations.

The principal files are:

```text
results/
  <slug>_e1/
    summary.json
    recognition_1.json
    recognition_100.json
    geometry_diode_depth.json
    geometry_diode_normal.json
    geometry_kitti_depth.json
    correspondence_navi.json
    correspondence_scannet.json
    correspondence_spair.json
    occlusion_l4.json
  <slug>_e2/
    summary.json
    e2_navi.json
    e2_scannet.json
    e2_spair.json
  <slug>_e3/
    summary.json
  <slug>_e4/                         # five parents only
    summary.json
  <slug>_scaling/
    summary.json
    *_standardized.json
  qwen3_8_prefix_ablation/
    summary.json
```

### Reading `summary.json`

Although fields vary by experiment, summaries share a common pattern:

| Field or field family | Meaning |
|---|---|
| `experiment`, `parent` | Experiment identifier and parent slug |
| `model_id`, `revision` | Hugging Face model and weight revision used for extraction |
| `num_layers`, `layer_indices` | Decoder depth and absolute layers behind the relative-depth labels |
| `axes` | E1 and scaling results grouped by probe axis; each series contains one point per reference depth |
| `datasets` | E2 results grouped by correspondence dataset and decoder layer |
| `conditions` | E3 results grouped by occlusion condition |
| `curves` | E4 results grouped by pruning rule and keep rate |
| `score`, `delta_vs_projected` | Metric value and, for E1, its difference from `projected` |
| `ci95_lower`, `ci95_upper`, or `*_ci95` | Paired bootstrap interval for the associated estimate |
| `higher_is_better` | Metric direction where it is not obvious from the metric name |

Use the pinned `v1.0.0` revision when comparing files with this document or the forthcoming preprint. The dataset's default branch may receive later corrections or additions.

## Caveats for reuse

- **Presence is not use.** E1 and E2 probes show that information can be extracted from a representation. They do not show that the parent relies on that information in ordinary inference.
- **BF16 causal parity.** Four parents fail strict causal invariance in BF16 for numerical reasons described above.
- **Channel scaling matters.** Early-depth spatial trends depend on channel standardization; do not mix the primary and standardized series (see E1).
- **Intervals are incomplete uncertainty estimates.** Bootstrap intervals do not capture every probe-training choice. In one diagnostic rerun, choosing between two nearly tied learning rates for Bolt's DIODE depth probe changed scores by up to 0.016.
- **E4 coverage is partial.** Absent parents (see [Coverage](#coverage)) are unmeasured, not implicit zero or failure results.
- **E4 is not generation evaluation.** Pruning results describe next-token distributions after a modified prefill on one classification stem. They do not directly measure caption quality, visual question answering, latency, or memory savings in a serving system.
- **Fixed prompts and cohorts.** E3 and E4 use one English stem and a 300-image ImageNet-100 cohort. Readout gaps can depend on class-name tokenization, prompt wording, and cohort composition.
- **Hardware and kernels can matter.** BF16 results may vary with GPU kernels, model-parallel layout, and MoE routing near ties. Summaries record model revisions but not every serving-stack detail.
- **External assets are not redistributed.** Reproduction requires separate access to the evaluation datasets and parent model weights, plus the `vision-tower-bench` data preparation and probe conventions used by the adapters.

## Reproduction

### Install

```bash
uv sync --group dev
uv run pytest -q
```

### Download the released results

```bash
hf download immanuelpeter/vdp-results \
  --type dataset \
  --revision v1.0.0 \
  --include 'results/*' \
  --local-dir .
```

This populates the local `results/` layout described above. Figures can then be rendered locally:

```bash
uv run --with matplotlib python scripts/figures.py --all
```

Use `--list` to see figure names or `--fig <name>` to render one figure.

### Run the parity gates

A GPU and the relevant parent weights are required:

```bash
uv run python -m vdp.parity --parent <slug> --depths 8
uv run python scripts/check_projected_parity.py --parent <slug>
```

### Rerun the experiments

The phase scripts use `/data/vdp/data` and `/data/vdp/cache` by default. Override both locations for a local data layout:

```bash
export DATA_ROOT=/path/to/data
export CACHE_ROOT=/path/to/cache
```

Phase scripts for E1–E3 and the E1 channel-scaling control:

```bash
scripts/run_e1.sh <slug> [batch_size]                                    # E1 extraction, probes, summary
scripts/run_phase2.sh <slug> [e2_batch_size] [occlusion_batch_size]      # E2 and E3
scripts/run_scaling.sh <slug> [batch_size]                               # scaling control; DEVICE=auto splits across GPUs
```

E4 has no phase wrapper. Its entry point is:

```bash
uv run python -m vdp.prune \
  --parent <slug> \
  --images "$DATA_ROOT/imagenet100/validation" \
  --occ50-cache "$CACHE_ROOT/occlusion_l4/<slug>_<resolution>_pool4" \
  --labels "$DATA_ROOT/imagenet100/validation_labels.json" \
  --out-dir "results/<slug>_e4"
```

The prefix ablation is Qwen3.8-specific:

```bash
uv run python scripts/prefix_ablation.py --data-root "$DATA_ROOT"
```

Exact command-line options for each module are available through `--help`, for example `uv run python -m vdp.context --help`.

## Glossary

| Term | Meaning |
|---|---|
| **`projected`** | Tower features immediately after the projector and before decoder processing; the E1 baseline. |
| **`llm@k`** | Image-token states after a relative decoder depth `k`, where `k=1.0` is the final measured layer. |
| **`pool4`** | Spatial pooling of the image-token raster to a 4×4 grid before recognition probing. |
| **Probe3D** | The training-free correspondence procedure inherited from `vision-tower-bench` for matching points or regions across views. |
| **`d1`** | A threshold-accuracy depth metric; higher is better. |
| **`mean_deg`** | Mean angular error for predicted surface normals, in degrees; lower is better. |
| **`recall@2cm`, `recall@10px`** | Fractions of correspondences recovered within 2 cm or 10 pixels, respectively; higher is better. |
| **`PCK@0.1`** | Percentage of correct keypoints within 10% of the reference scale; higher is better. |
| **KL divergence** | A measure of how much the pruned next-token distribution differs from the unpruned distribution; lower means less change. |
