import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from vtb import cache, probe_run
from vtb.adapters.common import default_device
from vtb.bootstrap import bootstrap_mean, paired_bootstrap

from vdp.adapters import ParentAdapter, get_adapter, list_adapters
from vdp.readout import _class_token_lists

RULES = ("random", "uniform", "edges_first")
DEFAULT_KEEP_RATES = (0.75, 0.50, 0.25, 0.10)


@dataclass(frozen=True)
class TokenPruner:
    """Selects kept raster patch indices in [0, H*W) under a named pruning rule."""

    grid_hw: tuple[int, int]

    @property
    def num_tokens(self) -> int:
        return self.grid_hw[0] * self.grid_hw[1]

    def keep_count(self, keep_rate: float) -> int:
        if not 0.0 < keep_rate <= 1.0:
            raise ValueError(f"keep_rate must be in (0, 1], got {keep_rate}")
        return max(1, min(self.num_tokens, round(self.num_tokens * keep_rate)))

    def select(self, rule: str, keep_rate: float, *, seed: int = 0) -> torch.Tensor:
        if rule not in RULES:
            raise ValueError(f"unknown pruning rule {rule!r}, expected one of {RULES}")
        k = self.keep_count(keep_rate)
        n = self.num_tokens
        if k == n:
            return torch.arange(n, dtype=torch.long)
        if rule == "random":
            return self._random(k, seed=seed)
        if rule == "uniform":
            return self._uniform(k)
        return self._edges_first(k)

    def _random(self, k: int, *, seed: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed(seed)
        return torch.randperm(self.num_tokens, generator=gen)[:k].sort().values

    def _uniform(self, k: int) -> torch.Tensor:
        h, w = self.grid_hw
        kh = max(1, min(h, round(math.sqrt(k * h / w))))
        kw = max(1, min(w, math.ceil(k / kh)))
        while kh * kw < k:
            if kh < h and (kh <= kw or kw == w):
                kh += 1
            else:
                kw += 1
        rows = torch.linspace(0, h - 1, kh).round().long()
        cols = torch.linspace(0, w - 1, kw).round().long()
        grid = (rows[:, None] * w + cols[None, :]).reshape(-1)
        if len(grid) == k:
            return grid.sort().values
        pick = torch.linspace(0, len(grid) - 1, k).round().long()
        return grid[pick].sort().values

    def _edges_first(self, k: int) -> torch.Tensor:
        h, w = self.grid_hw
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        scored = []
        for r in range(h):
            for c in range(w):
                dy, dx = abs(r - cy), abs(c - cx)
                cheb = max(dy, dx)
                euclid_sq = dy * dy + dx * dx
                scored.append((round(cheb, 6), round(euclid_sq, 6), r * w + c))
        scored.sort()
        kept = sorted(item[2] for item in scored[:k])
        return torch.tensor(kept, dtype=torch.long)


def compute_redundancy_metrics(projected: torch.Tensor) -> dict[str, float]:
    """Measure per-image patch redundancy on (N_imgs, N_vis, D) projected tokens."""
    if projected.ndim != 3:
        raise ValueError(f"expected (images, tokens, dim), got {tuple(projected.shape)}")
    num_imgs, n_vis, _ = projected.shape
    cos_vals: list[float] = []
    erank_vals: list[float] = []
    pca95_vals: list[float] = []

    for i in range(num_imgs):
        x = projected[i].float()
        normed = F.normalize(x, dim=-1)
        sim = normed @ normed.T
        off_diag = (sim.sum() - sim.diagonal().sum()) / (n_vis * (n_vis - 1))
        cos_vals.append(float(off_diag.item()))

        centered = x - x.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(centered)
        s_pos = s[s > 1e-12]
        p = s_pos / s_pos.sum()
        entropy = -(p * p.log()).sum()
        erank_vals.append(float(entropy.exp().item()))

        var = s.square()
        cum = var.cumsum(dim=0) / var.sum().clamp_min(1e-12)
        n95 = int((cum < 0.95).sum().item()) + 1
        pca95_vals.append(min(n_vis, n95) / n_vis)

    cos_t = torch.tensor(cos_vals)
    erank_t = torch.tensor(erank_vals)
    pca95_t = torch.tensor(pca95_vals)
    return {
        "num_images": num_imgs,
        "num_visual_tokens": n_vis,
        "mean_pairwise_cosine": round(float(cos_t.mean().item()), 6),
        "std_pairwise_cosine": round(float(cos_t.std(unbiased=False).item()), 6),
        "effective_rank": round(float(erank_t.mean().item()), 4),
        "normalized_effective_rank": round(float((erank_t / n_vis).mean().item()), 6),
        "pca95_dim_fraction": round(float(pca95_t.mean().item()), 6),
    }


def _keep_sequence_indices(seq_len: int, patch_indices: torch.Tensor, keep_patch_idx: torch.Tensor) -> torch.Tensor:
    keep_mask = torch.ones(seq_len, dtype=torch.bool)
    keep_mask[patch_indices] = False
    keep_mask[patch_indices[keep_patch_idx]] = True
    return torch.nonzero(keep_mask, as_tuple=False).flatten()


@torch.inference_mode()
def _prepare_full_lm_state(
    adapter: ParentAdapter,
    images: list[Image.Image],
    image_ids: list[str],
    stem: str,
) -> dict[str, Any]:
    """Run vision tower once for a batch and prepare full pre-pruning LM tensors."""
    batch = adapter.prepare_inputs(images, image_ids, text_suffix=stem)
    dev = next(adapter.model.parameters()).device
    slug = adapter.spec.slug
    input_ids = batch.model_inputs["input_ids"].to(dev)
    attention_mask = batch.model_inputs["attention_mask"].to(dev)
    bsz, seq_len = input_ids.shape
    patch_indices = batch.spans[0][0].patch_indices.to(dev)
    grid_hw = batch.spans[0][0].grid_hw

    projected = adapter.extract_projected(batch).to(device=dev, dtype=adapter.dtype)
    state: dict[str, Any] = {
        "slug": slug,
        "device": dev,
        "bsz": bsz,
        "seq_len": seq_len,
        "patch_indices": patch_indices,
        "grid_hw": grid_hw,
        "projected_cpu": projected.cpu(),
    }

    if slug == "qwen3_8":
        lm = adapter.model.model.language_model
        inputs_embeds = lm.get_input_embeddings()(input_ids).clone()
        inputs_embeds[:, patch_indices, :] = projected.to(inputs_embeds.dtype)
        pos_ids = adapter.model.model.compute_3d_position_ids(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            image_grid_thw=batch.model_inputs["image_grid_thw"].to(dev),
            attention_mask=attention_mask,
            mm_token_type_ids=batch.model_inputs["mm_token_type_ids"].to(dev),
        )
        state["inputs_embeds"] = inputs_embeds
        state["position_ids"] = pos_ids
    elif slug == "inkling2_mini":
        lm = adapter.model.model.language_model
        inputs_embeds = lm.get_input_embeddings()(input_ids).clone()
        inputs_embeds[:, patch_indices, :] = projected.to(inputs_embeds.dtype)
        state["inputs_embeds"] = inputs_embeds
        state["position_ids"] = torch.arange(seq_len, device=dev).unsqueeze(0).expand(bsz, -1)
    elif slug == "muse_glimmer":
        lm = adapter.model.model.language_model
        llm_ids = input_ids.clone()
        llm_ids[:, patch_indices] = 0
        inputs_embeds = lm.get_input_embeddings()(llm_ids).clone()
        inputs_embeds[:, patch_indices, :] = projected.to(inputs_embeds.dtype)
        state["inputs_embeds"] = inputs_embeds
        state["position_ids"] = torch.arange(seq_len, device=dev).unsqueeze(0).expand(bsz, -1)
    elif slug == "gemma4_31b":
        gmodel = adapter.model.model
        lm = gmodel.language_model
        llm_ids = input_ids.clone()
        llm_ids[:, patch_indices] = adapter.model.config.text_config.pad_token_id
        inputs_embeds = lm.get_input_embeddings()(llm_ids).clone()
        inputs_embeds[:, patch_indices, :] = projected.to(inputs_embeds.dtype)
        per_layer_inputs = (
            lm.get_per_layer_inputs(llm_ids, None)
            if adapter.model.config.text_config.hidden_size_per_layer_input
            else None
        )
        state["inputs_embeds"] = inputs_embeds
        state["per_layer_inputs"] = per_layer_inputs
        state["mm_token_type_ids"] = batch.model_inputs["mm_token_type_ids"].to(dev)
        state["position_ids"] = torch.arange(seq_len, device=dev).unsqueeze(0).expand(bsz, -1)
    elif slug == "nemotron3_omni":
        lm = adapter.model.language_model
        inputs_embeds = lm.get_input_embeddings()(input_ids).clone()
        inputs_embeds[:, patch_indices, :] = projected.to(inputs_embeds.dtype)
        state["inputs_embeds"] = inputs_embeds
        state["position_ids"] = torch.arange(seq_len, device=dev).unsqueeze(0).expand(bsz, -1)
    else:
        raise ValueError(f"unsupported parent slug {slug!r} for pruning")

    return state


@torch.inference_mode()
def _forward_pruned_last_logits(
    adapter: ParentAdapter,
    state: dict[str, Any],
    keep_patch_idx: torch.Tensor,
) -> torch.Tensor:
    """Run decoder prefill on pruned visual tokens and return float32 last-token logits (B, V)."""
    slug = state["slug"]
    dev = state["device"]
    bsz = state["bsz"]
    keep_seq = _keep_sequence_indices(state["seq_len"], state["patch_indices"], keep_patch_idx.to(dev))
    pruned_embeds = state["inputs_embeds"][:, keep_seq, :].contiguous()
    pruned_len = keep_seq.numel()
    attn = torch.ones((bsz, pruned_len), dtype=torch.long, device=dev)

    if slug == "qwen3_8":
        pruned_pos = state["position_ids"][:, :, keep_seq].contiguous()
        out = adapter.model.model.language_model(
            input_ids=None,
            inputs_embeds=pruned_embeds,
            position_ids=pruned_pos,
            attention_mask=attn,
            use_cache=False,
            return_dict=True,
        )
        logits = adapter.model.lm_head(out.last_hidden_state[:, -1, :]).float()
        return logits.cpu()

    if slug == "inkling2_mini":
        pruned_pos = state["position_ids"][:, keep_seq].contiguous()
        out = adapter.model.model.language_model(
            input_ids=None,
            inputs_embeds=pruned_embeds,
            position_ids=pruned_pos,
            attention_mask=attn,
            use_cache=False,
            return_dict=True,
        )
        logits = adapter.model.lm_head(out.last_hidden_state[:, -1, :]).float()
        logits = adapter.model.logit_softcap(logits)
        return logits.cpu()

    if slug == "muse_glimmer":
        pruned_pos = state["position_ids"][:, keep_seq].contiguous()
        out = adapter.model.model.language_model(
            input_ids=None,
            inputs_embeds=pruned_embeds,
            position_ids=pruned_pos,
            attention_mask=attn,
            use_cache=False,
            return_dict=True,
        )
        logits = adapter.model.lm_head(out.last_hidden_state[:, -1, :])
        cfg = adapter.model.config.text_config
        logits = logits * cfg.output_multiplier
        logits = torch.tanh(logits / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
        return logits.float().cpu()

    if slug == "gemma4_31b":
        from transformers.models.gemma4.modeling_gemma4 import (
            create_masks_for_vision_model,
            get_block_sequence_ids_for_mask,
        )

        gmodel = adapter.model.model
        pruned_pos = state["position_ids"][:, keep_seq].contiguous()
        pruned_mm = state["mm_token_type_ids"][:, keep_seq].contiguous()
        pruned_ple = (
            state["per_layer_inputs"][:, keep_seq, :, :].contiguous()
            if state["per_layer_inputs"] is not None
            else None
        )
        block_ids = get_block_sequence_ids_for_mask(pruned_mm, dev)
        causal_mask_mapping = create_masks_for_vision_model(
            config=adapter.model.config.text_config,
            inputs_embeds=pruned_embeds,
            attention_mask=attn,
            cache=None,
            position_ids=pruned_pos,
            block_sequence_ids=block_ids,
        )
        out = gmodel.language_model(
            input_ids=None,
            inputs_embeds=pruned_embeds,
            per_layer_inputs=pruned_ple,
            position_ids=pruned_pos,
            attention_mask=causal_mask_mapping,
            use_cache=False,
            return_dict=True,
        )
        logits = adapter.model.lm_head(out.last_hidden_state[:, -1, :])
        softcap = adapter.model.config.text_config.final_logit_softcapping
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        return logits.float().cpu()

    if slug == "nemotron3_omni":
        pruned_pos = state["position_ids"][:, keep_seq].contiguous()
        out = adapter.model.language_model(
            inputs_embeds=pruned_embeds,
            position_ids=pruned_pos,
            attention_mask=attn,
            use_cache=False,
            return_dict=True,
        )
        return out.logits[:, -1, :].float().cpu()

    raise ValueError(f"unsupported parent slug {slug!r}")


def _kl_divergence(log_p_full: torch.Tensor, log_p_pruned: torch.Tensor) -> torch.Tensor:
    p_full = log_p_full.exp()
    kl = (p_full * (log_p_full - log_p_pruned)).sum(dim=-1)
    return kl.clamp_min(0.0)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="E4: Visual-token pruning in prefill KV cache.")
    ap.add_argument("--parent", required=True, choices=list_adapters())
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--occ50-cache", type=Path, required=True, help="used to recover exact 2000-image cohort order")
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--stem", default="This is a photo of a")
    ap.add_argument("--keep-rates", type=float, nargs="+", default=list(DEFAULT_KEEP_RATES))
    ap.add_argument("--random-seeds", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=None)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = args.device or default_device()

    labels_payload = json.loads(args.labels.read_text())
    label_map = labels_payload["labels"]
    class_names = labels_payload["class_names"]

    # Exact 300-image test split shared with E3 and Occlusion
    slices = cache.slices(args.occ50_cache)
    llm_slice = max((s for s in slices if s[0] == "llm"), key=lambda s: s[1])
    _, cohort_ids, _ = cache.load(args.occ50_cache, *llm_slice)
    cohort_labels = torch.tensor([label_map[i] for i in cohort_ids])
    split = probe_run.split_indices(len(cohort_ids))
    test_ids = [cohort_ids[i] for i in split.test.tolist()]
    test_labels = cohort_labels[split.test]

    adapter = get_adapter(args.parent)(device=device)
    adapter.load()
    class_tokens = _class_token_lists(adapter.tokenizer, class_names)
    first_tok_ids = torch.tensor([toks[0] for toks in class_tokens], dtype=torch.long)

    # Load all 300 test images once
    test_images: list[Image.Image] = []
    for img_id in test_ids:
        matches = list(args.images.glob(f"{img_id}.*"))
        if not matches:
            raise FileNotFoundError(f"missing image {img_id} under {args.images}")
        with Image.open(matches[0]) as raw:
            test_images.append(raw.convert("RGB"))

    # Verify keep_rate=1.0 parity against stock adapter.forward_prefill on test_images[0]
    probe_state = _prepare_full_lm_state(adapter, [test_images[0]], [test_ids[0]], args.stem)
    pruner = TokenPruner(probe_state["grid_hw"])
    full_keep = pruner.select("uniform", 1.0)
    pruned_full_logits = _forward_pruned_last_logits(adapter, probe_state, full_keep)
    stock_batch = adapter.prepare_inputs([test_images[0]], [test_ids[0]], text_suffix=args.stem)
    stock_logits = adapter.forward_prefill(stock_batch).logits[0, -1, :].float().cpu()
    parity_diff = float((pruned_full_logits[0] - stock_logits).abs().max().item())
    parity_kl = float(
        _kl_divergence(
            F.log_softmax(stock_logits, dim=-1),
            F.log_softmax(pruned_full_logits[0], dim=-1),
        ).item()
    )
    print(
        f"E4 keep=1.0 parity check ({args.parent}, grid={pruner.grid_hw}, N={pruner.num_tokens}): "
        f"max_logit_diff={parity_diff:.3e}  kl={parity_kl:.3e}",
        flush=True,
    )
    if parity_kl > 1e-3:
        raise AssertionError(f"keep=1.0 parity failed: kl={parity_kl:.6g}, max_logit_diff={parity_diff:.6g}")

    # Precompute keep indices per (rule, keep_rate, seed)
    keep_rates = sorted(args.keep_rates, reverse=True)
    plan: list[tuple[str, float, list[torch.Tensor]]] = []
    for rule in RULES:
        for rate in keep_rates:
            if rule == "random":
                idx_list = [pruner.select("random", rate, seed=s) for s in range(args.random_seeds)]
            else:
                idx_list = [pruner.select(rule, rate)]
            plan.append((rule, rate, idx_list))

    # Accumulators
    projected_chunks: list[torch.Tensor] = []
    full_top1_ids: list[torch.Tensor] = []
    full_100_correct: list[torch.Tensor] = []
    kl_store: dict[tuple[str, float], list[list[torch.Tensor]]] = {
        (rule, rate): [[] for _ in range(len(idx_list))] for rule, rate, idx_list in plan
    }
    agree_store: dict[tuple[str, float], list[list[torch.Tensor]]] = {
        (rule, rate): [[] for _ in range(len(idx_list))] for rule, rate, idx_list in plan
    }
    acc100_store: dict[tuple[str, float], list[list[torch.Tensor]]] = {
        (rule, rate): [[] for _ in range(len(idx_list))] for rule, rate, idx_list in plan
    }

    started = time.perf_counter()
    for offset in range(0, len(test_images), args.batch_size):
        end = min(len(test_images), offset + args.batch_size)
        chunk_imgs = test_images[offset:end]
        chunk_ids = test_ids[offset:end]
        chunk_labels = test_labels[offset:end]
        actual = len(chunk_imgs)

        if actual < args.batch_size:
            pad = args.batch_size - actual
            padded_imgs = chunk_imgs + [chunk_imgs[-1]] * pad
            padded_ids = chunk_ids + [f"__pad_{i}" for i in range(pad)]
        else:
            padded_imgs = chunk_imgs
            padded_ids = chunk_ids

        state = _prepare_full_lm_state(adapter, padded_imgs, padded_ids, args.stem)
        projected_chunks.append(state["projected_cpu"][:actual])

        full_logits = _forward_pruned_last_logits(adapter, state, full_keep)[:actual]
        log_p_full = F.log_softmax(full_logits, dim=-1)
        top1_full = log_p_full.argmax(dim=-1)
        pred100_full = log_p_full[:, first_tok_ids].argmax(dim=-1)
        full_top1_ids.append(top1_full)
        full_100_correct.append((pred100_full == chunk_labels).float())

        for rule, rate, idx_list in plan:
            for seed_i, keep_idx in enumerate(idx_list):
                pruned_logits = _forward_pruned_last_logits(adapter, state, keep_idx)[:actual]
                log_p_pruned = F.log_softmax(pruned_logits, dim=-1)
                kl = _kl_divergence(log_p_full, log_p_pruned)
                agree = (log_p_pruned.argmax(dim=-1) == top1_full).float()
                pred100 = log_p_pruned[:, first_tok_ids].argmax(dim=-1)
                acc100 = (pred100 == chunk_labels).float()

                kl_store[(rule, rate)][seed_i].append(kl)
                agree_store[(rule, rate)][seed_i].append(agree)
                acc100_store[(rule, rate)][seed_i].append(acc100)

        elapsed = time.perf_counter() - started
        if end == len(test_images) or (end // args.batch_size) % 5 == 0:
            print(f"E4 {args.parent} {end}/{len(test_images)} imgs  {end / elapsed:.2f} img/s  {elapsed:.1f}s", flush=True)

    total_seconds = time.perf_counter() - started
    all_projected = torch.cat(projected_chunks, dim=0)
    redundancy = compute_redundancy_metrics(all_projected)
    base_acc100 = torch.cat(full_100_correct, dim=0)

    curves: dict[str, list[dict[str, Any]]] = {}
    for rule in RULES:
        rows: list[dict[str, Any]] = [
            {
                "keep_rate": 1.0,
                "kept_tokens": pruner.num_tokens,
                "kl_mean": 0.0,
                "kl_ci95": [0.0, 0.0],
                "top1_agreement": 1.0,
                "top1_agreement_ci95": [1.0, 1.0],
                "first_token_100class_acc": round(float(base_acc100.mean().item()), 6),
                "first_token_100class_delta": 0.0,
                "first_token_100class_delta_ci95": [0.0, 0.0],
            }
        ]
        for rate in keep_rates:
            kl_seeds = torch.stack([torch.cat(chunks, dim=0) for chunks in kl_store[(rule, rate)]])
            ag_seeds = torch.stack([torch.cat(chunks, dim=0) for chunks in agree_store[(rule, rate)]])
            a100_seeds = torch.stack([torch.cat(chunks, dim=0) for chunks in acc100_store[(rule, rate)]])

            kl_img = kl_seeds.mean(dim=0)
            ag_img = ag_seeds.mean(dim=0)
            a100_img = a100_seeds.mean(dim=0)

            kl_boot = bootstrap_mean(kl_img, resamples=args.resamples, confidence=0.95, seed=0, batch_size=256)
            ag_boot = bootstrap_mean(ag_img, resamples=args.resamples, confidence=0.95, seed=0, batch_size=256)
            a100_boot = paired_bootstrap(a100_img, base_acc100, resamples=args.resamples, confidence=0.95, seed=0)

            entry = {
                "keep_rate": rate,
                "kept_tokens": pruner.keep_count(rate),
                "seeds": kl_seeds.shape[0],
                "kl_mean": round(float(kl_boot["point_estimate"]), 6),
                "kl_ci95": [round(float(kl_boot["lower"]), 6), round(float(kl_boot["upper"]), 6)],
                "top1_agreement": round(float(ag_boot["point_estimate"]), 6),
                "top1_agreement_ci95": [round(float(ag_boot["lower"]), 6), round(float(ag_boot["upper"]), 6)],
                "first_token_100class_acc": round(float(a100_img.mean().item()), 6),
                "first_token_100class_delta": round(float(a100_boot["point_estimate"]), 6),
                "first_token_100class_delta_ci95": [
                    round(float(a100_boot["lower"]), 6),
                    round(float(a100_boot["upper"]), 6),
                ],
            }
            rows.append(entry)
            print(
                f"  {rule:11s} keep={rate:.2f} ({entry['kept_tokens']:3d}/{pruner.num_tokens})  "
                f"KL={entry['kl_mean']:.4f} {entry['kl_ci95']}  "
                f"agree={entry['top1_agreement']:.4f}  acc100={entry['first_token_100class_acc']:.4f}",
                flush=True,
            )
        curves[rule] = rows

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "experiment": "E4",
        "parent": args.parent,
        "model_id": adapter.spec.model_id,
        "revision": adapter.spec.revision,
        "resolution": adapter.resolution,
        "grid_hw": list(pruner.grid_hw),
        "num_visual_tokens": pruner.num_tokens,
        "stem": args.stem,
        "test_images": len(test_ids),
        "batch_size": args.batch_size,
        "random_seeds": args.random_seeds,
        "keep_rates": [1.0, *keep_rates],
        "keep_1_0_parity_max_logit_diff": round(parity_diff, 6),
        "elapsed_seconds": round(total_seconds, 2),
        "tower_redundancy": redundancy,
        "curves": curves,
    }
    out_path = args.out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
