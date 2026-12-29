# Past the Projector

Code repository (`vision-decoder-probe`) for **Past the Projector**. It follows [`vision-tower-bench`](https://github.com/immanuel-peter/vision-tower-bench) (`vtb`) probes into the VLM decoder residual stream during a single prefill forward pass (zero generated tokens).

## Install

```bash
uv sync --group dev
```

## What it measures

| Experiment | Question | Data |
|---|---|---|
| **E1 · Residual probes** | Does the decoder keep, sharpen, or discard Tower features across 8 relative depths? | ImageNet-100, DIODE, KITTI, NAVI, ScanNet, SPair-71k |
| **E2 · Shared context** | Does packing two views into one causal context improve cross-view correspondence? | NAVI, ScanNet, SPair-71k |
| **E3 · First-token readout** | How much of what a linear probe finds does zero-shot next-token readout extract? | ImageNet-100 (0%, 25%, 50% occlusion) |
| **E4 · KV-cache pruning** | How much visual-token pruning does each parent tolerate vs. Tower redundancy? | ImageNet-100 (random, uniform, edges-first) |

See [docs/experiments.md](docs/experiments.md) for protocols, controls, dataset layout, and reproduction entry points.

## Roster

| Parent | Slug | Role | Source |
|---|---|---|---|
| Qwen3.8-27B | `qwen3_8` | core (dense, 1 GPU) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Qwen4-35B-A3B | `qwen4_35b_a3b` | core (MoE, Projector-rescue) | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Inkling 2 Mini | `inkling2_mini` | core (PE-Lang L, looped MoE) | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| Muse Glimmer | `muse_glimmer` | core (strong few-label & occlusion) | [meta-models/Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) |
| Gemma 4 31B | `gemma4_31b` | core (1-GPU baseline) | [google/gemma-4-31b-it](https://huggingface.co/google/gemma-4-31b-it) |
| Nemotron 3 Nano Omni | `nemotron3_omni` | same-Tower control (31B) | [nvidia/NVIDIA-Nemotron-3-Nano-Omni-30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-Omni-30B-A3B) |
| Nemotron 3.5 Bolt | `nemotron35_bolt` | same-Tower control (74B) | [nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16) |
| Nemotron 3.5 Super VL | `nemotron35_super` | same-Tower control (120B) | [nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) |

## Results & Figures

Measurements live in the Hugging Face Dataset [`immanuelpeter/vdp-results`](https://huggingface.co/datasets/immanuelpeter/vdp-results).

```bash
hf download immanuelpeter/vdp-results --type dataset --revision v1.0.0 --include 'results/*' --local-dir .
uv run --with matplotlib python scripts/figures.py
```

## Layout

```bash
vdp/       # parent adapters, hooks, E1-E4 runners, parity gatekeeper, vtb cache sink
scripts/   # phase runners, E1 summarizer, prefix ablation, blog figures
tests/     # hooks, token-map, parity, causal invariance, and pruning tests
docs/      # experiment protocols and reproducibility record
```

## Tests

```bash
uv run pytest -q
uv run python -m vdp.parity --parent qwen3_8 --depths 8   # GPU parity gatekeeper
```

## Adding a parent

1. Add `vdp/adapters/<slug>.py` implementing `ParentAdapter` (`vdp/adapters/base.py`) with `vtb`'s exact preprocessing and raster `ImageSpan`.
2. Decorate with `@register_adapter("<slug>")` and import in `vdp/adapters/__init__.py`.
3. Record the fixed pre-image prefix in `PreparedBatch.prefix_token_ids`.
4. Pass `uv run python -m vdp.parity --parent <slug> --depths 8` and `scripts/check_projected_parity.py --parent <slug>`.
5. Run E1–E4 and upload `results/` to the results dataset.

## License

MIT covers code here, not model weights.
