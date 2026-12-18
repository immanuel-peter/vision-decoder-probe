# vision-decoder-probe (`vdp`)

Follows [`vision-tower-bench`](https://github.com/immanuel-peter/vision-tower-bench) (`vtb`) probes into the VLM decoder residual stream during a single prefill forward pass (zero generated tokens).

## Setup

```bash
uv sync --group dev
uv run pytest
```

## Phase 0 — Parity & Extraction (`Qwen/Qwen3.8-27B`)

Run the parity and causal-invariance gatekeeper on a GPU machine (BF16 weights, ~54 GB VRAM):

```bash
uv run python -m vdp.parity --parent qwen3_8 --depths 8
```

Extract decoder residual-stream features into `vtb`-compatible safetensors shards:

```bash
uv run python -m vdp.extract \
  --parent qwen3_8 \
  --images /path/to/images \
  --out cache \
  --depths 8 \
  --pool 4
```

Then probe directly with `vtb`:

```bash
uv run python -m vtb.probe_run --run cache/qwen3_8_448_pool4 --labels /path/to/labels.json --match-capacity --standardize-channels
```

## Adding a New Parent (5 Steps)

1. Create `vdp/adapters/<slug>.py` defining a `ParentSpec` and a class implementing `ParentAdapter` (`vdp/adapters/base.py`).
2. Decorate the class with `@register_adapter("<slug>")` and import the module in `vdp/adapters/__init__.py`.
3. Reuse the exact image preprocessing from `vtb` and return raster-ordered `ImageSpan` indices (stripping row separators and thumbnails).
4. Record the fixed pre-image prefix (`prefix_token_ids`) in `PreparedBatch`.
5. Pass `uv run python -m vdp.parity --parent <slug>` before extracting any benchmark features.
