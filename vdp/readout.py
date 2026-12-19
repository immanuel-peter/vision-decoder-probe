import argparse
import collections
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from vtb import cache, probe_run
from vtb.adapters.common import default_device
from vtb.bootstrap import paired_bootstrap

from vdp.adapters import ParentAdapter, get_adapter, list_adapters
from vdp.perturbation_run import _align_tokens, correctness


def _class_token_lists(tokenizer, class_names: dict[str, str]) -> list[list[int]]:
    num_classes = len(class_names)
    token_lists: list[list[int]] = []
    for class_id in range(num_classes):
        primary = class_names[str(class_id)].split(",")[0].strip()
        ids = tokenizer.encode(" " + primary, add_special_tokens=False)
        if not ids:
            ids = tokenizer.encode(primary, add_special_tokens=False)
        if not ids:
            raise ValueError(f"empty tokenization for class {class_id}: {primary!r}")
        token_lists.append(ids)
    return token_lists


def _repeat_value(val: Any, batch_size: int) -> Any:
    if isinstance(val, torch.Tensor):
        if val.ndim > 0 and val.numel() > 0:
            return val.repeat_interleave(batch_size, dim=0).contiguous()
        return val.clone()
    if isinstance(val, list):
        return [_repeat_value(v, batch_size) for v in val]
    if isinstance(val, collections.defaultdict):
        out: collections.defaultdict[Any, Any] = collections.defaultdict(val.default_factory)
        for k, v in val.items():
            out[k] = _repeat_value(v, batch_size)
        return out
    if isinstance(val, dict):
        return {k: _repeat_value(v, batch_size) for k, v in val.items()}
    return copy.copy(val)


def _repeat_cache(cache_obj: Any, batch_size: int) -> Any:
    repeated = copy.copy(cache_obj)
    if hasattr(repeated, "layers") and isinstance(repeated.layers, list):
        new_layers = []
        for layer in repeated.layers:
            nl = copy.copy(layer)
            for attr, val in list(vars(nl).items()):
                if isinstance(val, (torch.Tensor, list, dict)):
                    setattr(nl, attr, _repeat_value(val, batch_size))
            new_layers.append(nl)
        repeated.layers = new_layers
    for attr in ("conv_states", "ssm_states", "key_cache", "value_cache"):
        container = getattr(repeated, attr, None)
        if isinstance(container, (list, dict)):
            setattr(repeated, attr, _repeat_value(container, batch_size))
    return repeated


@torch.inference_mode()
def _prefill_with_cache(adapter: ParentAdapter, batch: Any) -> tuple[torch.Tensor, Any]:
    target_device = next(adapter.model.parameters()).device
    if adapter.spec.slug == "nemotron3_omni":
        input_ids = batch.model_inputs["input_ids"].to(target_device)
        attention_mask = batch.model_inputs["attention_mask"].to(target_device)
        pixel_values = adapter._condition_pixels(
            batch.model_inputs["pixel_values"].to(device=target_device, dtype=adapter.dtype)
        )
        inputs_embeds = adapter.model.language_model.get_input_embeddings()(input_ids)
        bsz, seq_len, dim = inputs_embeds.shape
        vit_embeds = adapter.model.extract_feature(pixel_values).to(
            device=target_device, dtype=inputs_embeds.dtype
        )
        flat = inputs_embeds.reshape(bsz * seq_len, dim).clone()
        flat[input_ids.reshape(-1) == adapter.model.img_context_token_id] = vit_embeds.reshape(-1, dim)
        inputs_embeds = flat.reshape(bsz, seq_len, dim)
        out = adapter.model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )
    elif adapter.spec.slug in ("nemotron35_bolt", "nemotron35_super"):
        input_ids = batch.model_inputs["input_ids"].to(target_device)
        attention_mask = batch.model_inputs["attention_mask"].to(target_device)
        image_flags = batch.model_inputs["image_flags"].to(target_device)
        pixel_values = adapter._condition_pixels(
            batch.model_inputs["pixel_values"].to(device=target_device, dtype=torch.float32)
        )
        extra_kwargs: dict[str, Any] = {}
        lm_mod = sys.modules[adapter.model.language_model.model.__class__.__module__]
        hybrid_cache_cls = getattr(lm_mod, "NemotronHHybridDynamicCache", None)
        if hybrid_cache_cls is not None:
            extra_kwargs["past_key_values"] = hybrid_cache_cls(
                adapter.model.language_model.config,
                batch_size=input_ids.shape[0],
                dtype=adapter.dtype,
                device=target_device,
            )
        out = adapter.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_flags=image_flags,
            use_cache=True,
            return_dict=True,
            **extra_kwargs,
        )
    else:
        inputs = {
            k: (
                v.to(device=target_device, dtype=adapter.dtype)
                if k == "pixel_values"
                else v.to(device=target_device)
            )
            for k, v in batch.model_inputs.items()
        }
        out = adapter.model(**inputs, use_cache=True, return_dict=True)

    cache_obj = getattr(out, "cache", None)
    if cache_obj is None:
        cache_obj = getattr(out, "past_key_values", None)
    log_p_0 = F.log_softmax(out.logits[0, -1, :].float(), dim=-1).cpu()
    return log_p_0, cache_obj


@torch.inference_mode()
def _score_all_classes_cached(
    adapter: ParentAdapter,
    image: Image.Image,
    image_id: str,
    stem: str,
    class_tokens: list[list[int]],
) -> tuple[int, int, torch.Tensor]:
    batch = adapter.prepare_inputs([image], [image_id], text_suffix=stem)
    base_len = batch.model_inputs["input_ids"].shape[1]
    target_device = next(adapter.model.parameters()).device

    log_p_0, cache_obj = _prefill_with_cache(adapter, batch)
    first_tok_ids = torch.tensor([toks[0] for toks in class_tokens], dtype=torch.long)
    first_scores = log_p_0[first_tok_ids]
    first_pred = int(first_scores.argmax().item())

    scores = first_scores.clone()
    multi_ids = [cid for cid, toks in enumerate(class_tokens) if len(toks) > 1]
    if multi_ids and cache_obj is not None:
        max_len = max(len(class_tokens[cid]) for cid in multi_ids)
        k_count = len(multi_ids)
        batched_cache = _repeat_cache(cache_obj, k_count)
        is_legacy_hybrid_cache = hasattr(batched_cache, "has_previous_state")
        if is_legacy_hybrid_cache:
            batched_cache.has_previous_state = True
        cur_len = base_len
        rope_deltas = getattr(getattr(adapter.model, "model", None), "rope_deltas", None)
        for step in range(max_len - 1):
            step_toks = [
                class_tokens[cid][step] if step < len(class_tokens[cid]) - 1 else 0
                for cid in multi_ids
            ]
            tok_in = torch.tensor(step_toks, dtype=torch.long, device=target_device).unsqueeze(1)
            attn = torch.ones((k_count, cur_len + 1), dtype=torch.long, device=target_device)
            pos = torch.full((k_count, 1), cur_len, dtype=torch.long, device=target_device)
            if rope_deltas is not None:
                pos = pos + rope_deltas.to(device=target_device, dtype=pos.dtype)
            if is_legacy_hybrid_cache:
                cpos = torch.tensor([cur_len], dtype=torch.long, device=target_device)
                step_out = adapter.model.language_model(
                    input_ids=tok_in,
                    attention_mask=attn,
                    position_ids=pos,
                    cache_position=cpos,
                    past_key_values=batched_cache,
                    use_cache=True,
                    return_dict=True,
                )
            elif adapter.spec.slug == "nemotron35_super":
                step_out = adapter.model.language_model(
                    input_ids=tok_in,
                    attention_mask=attn,
                    position_ids=pos,
                    cache=batched_cache,
                    use_cache=True,
                    return_dict=True,
                )
            else:
                step_out = adapter.model(
                    input_ids=tok_in,
                    attention_mask=attn,
                    position_ids=pos,
                    cache=batched_cache,
                    use_cache=True,
                    return_dict=True,
                )
            step_lp = F.log_softmax(step_out.logits[:, -1, :].float(), dim=-1).cpu()
            for row_idx, cid in enumerate(multi_ids):
                if step < len(class_tokens[cid]) - 1:
                    scores[cid] += step_lp[row_idx, class_tokens[cid][step + 1]]
            cur_len += 1
        del batched_cache
    del cache_obj

    summed_pred = int(scores.argmax().item())
    return first_pred, summed_pred, scores


def _score_multi_token_class(
    adapter: ParentAdapter,
    image: Image.Image,
    image_id: str,
    stem: str,
    class_tokens: list[int],
    log_p_0: torch.Tensor,
) -> float:
    if len(class_tokens) == 1:
        return float(log_p_0[class_tokens[0]].item())

    base_batch = adapter.prepare_inputs([image], [image_id], text_suffix=stem)
    base_ids = base_batch.model_inputs["input_ids"]
    base_len = base_ids.shape[1]
    extra = torch.tensor([class_tokens[:-1]], dtype=torch.long)
    full_ids = torch.cat([base_ids, extra], dim=1)
    base_batch.model_inputs["input_ids"] = full_ids
    base_batch.model_inputs["attention_mask"] = torch.ones_like(full_ids)
    if "mm_token_type_ids" in base_batch.model_inputs:
        zeros = torch.zeros((1, extra.shape[1]), dtype=base_batch.model_inputs["mm_token_type_ids"].dtype)
        base_batch.model_inputs["mm_token_type_ids"] = torch.cat(
            [base_batch.model_inputs["mm_token_type_ids"], zeros], dim=1
        )

    out = adapter.forward_prefill(base_batch, output_hidden_states=False)
    logits = out.logits[0, base_len - 1 : base_len - 1 + len(class_tokens), :].float()
    log_probs = F.log_softmax(logits, dim=-1)
    total = 0.0
    for step, tok_id in enumerate(class_tokens):
        total += float(log_probs[step, tok_id].item())
    return total


def _score_condition_logits(
    adapter: ParentAdapter,
    image_dir: Path,
    test_ids: list[str],
    test_labels: torch.Tensor,
    class_tokens: list[list[int]],
    stem: str,
) -> dict:
    first_preds = []
    summed_preds = []
    started = time.perf_counter()

    for idx, img_id in enumerate(test_ids):
        candidates = list(image_dir.glob(f"{img_id}.*"))
        if not candidates:
            raise FileNotFoundError(f"missing image {img_id} under {image_dir}")
        with Image.open(candidates[0]) as raw:
            img = raw.convert("RGB")

        first_pred, summed_pred, _ = _score_all_classes_cached(adapter, img, img_id, stem, class_tokens)
        first_preds.append(first_pred)
        summed_preds.append(summed_pred)

        if (idx + 1) % 50 == 0 or idx + 1 == len(test_ids):
            elapsed = time.perf_counter() - started
            print(
                f"E3 {image_dir.name} {idx + 1}/{len(test_ids)}  "
                f"{(idx + 1) / elapsed:.2f} img/s  {elapsed:.1f}s",
                flush=True,
            )

    first_correct = (torch.tensor(first_preds) == test_labels).float()
    summed_correct = (torch.tensor(summed_preds) == test_labels).float()
    return {
        "first_token_correct": first_correct,
        "summed_logprob_correct": summed_correct,
        "first_token_accuracy": first_correct.mean().item(),
        "summed_logprob_accuracy": summed_correct.mean().item(),
        "scoring_mode": "kv_cached_batched",
        "seconds": round(time.perf_counter() - started, 2),
    }


def _train_and_eval_probes(
    clean_cache: Path,
    cond_caches: dict[str, Path],
    image_ids: list[str],
    labels: torch.Tensor,
    stages_layers: list[tuple[str, int]],
    *,
    device: str,
    seeds: int = 3,
    epochs: int = 20,
    width: int = 512,
    batch_size: int = 256,
) -> dict[str, dict[str, torch.Tensor]]:
    num_classes = int(labels.max().item()) + 1
    split = probe_run.split_indices(len(image_ids))
    results: dict[str, dict[str, torch.Tensor]] = {}

    for stage, layer in stages_layers:
        key = "projected" if stage == "projected" else f"llm@L{layer}"
        clean_all, clean_ids_all, _ = cache.load(clean_cache, stage, layer)
        clean_toks, _ = _align_tokens(clean_all, clean_ids_all, image_ids)
        reducer = probe_run.fit_reducer(clean_toks.float(), split, width, standardize_channels=True)
        clean_feat = reducer(clean_toks.float())

        best_rate, best_val = None, -1.0
        for rate in probe_run.LEARNING_RATES:
            _, val, _ = probe_run.train_once(
                clean_feat, labels, split, num_classes, "attention", rate, 0, device, epochs, batch_size
            )
            if val > best_val:
                best_rate, best_val = rate, val

        models = []
        clean_corr = []
        for seed in range(seeds):
            model, _, _ = probe_run.train_once(
                clean_feat, labels, split, num_classes, "attention", best_rate, seed, device, epochs, batch_size
            )
            models.append(model)
            clean_corr.append(correctness(model, clean_feat, labels, split.test, device))

        per_cond: dict[str, torch.Tensor] = {"occ_0": torch.stack(clean_corr).mean(dim=0)}
        for cond_name, cpath in cond_caches.items():
            ptoks, pids, _ = cache.load(cpath, stage, layer)
            ptoks, _ = _align_tokens(ptoks, pids, image_ids)
            pfeat = reducer(ptoks.float())
            per_cond[cond_name] = torch.stack(
                [correctness(m, pfeat, labels, split.test, device) for m in models]
            ).mean(dim=0)
        results[key] = per_cond
    return results


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="E3: First-token & summed multi-token logit readout vs probe.")
    ap.add_argument("--parent", required=True, choices=list_adapters())
    ap.add_argument("--clean-images", type=Path, required=True)
    ap.add_argument("--occ25-images", type=Path, required=True)
    ap.add_argument("--occ50-images", type=Path, required=True)
    ap.add_argument("--clean-cache", type=Path, required=True)
    ap.add_argument("--occ25-cache", type=Path, required=True)
    ap.add_argument("--occ50-cache", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--stem", default="This is a photo of a")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--device", default=None)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = args.device or default_device()

    labels_payload = json.loads(args.labels.read_text())
    label_map = labels_payload["labels"]
    class_names = labels_payload["class_names"]

    slices = cache.slices(args.occ50_cache)
    proj_slice = [s for s in slices if s[0] == "projected"][0]
    llm_final_slice = max((s for s in slices if s[0] == "llm"), key=lambda s: s[1])
    _, cohort_ids, _ = cache.load(args.occ50_cache, *llm_final_slice)
    cohort_labels = torch.tensor([label_map[i] for i in cohort_ids])
    split = probe_run.split_indices(len(cohort_ids))
    test_ids = [cohort_ids[i] for i in split.test.tolist()]
    test_labels = cohort_labels[split.test]

    print(f"=== E3 probe baselines ({args.parent}, {len(test_ids)} test imgs) ===", flush=True)
    probe_scores = _train_and_eval_probes(
        args.clean_cache,
        {"occ_25": args.occ25_cache, "occ_50": args.occ50_cache},
        cohort_ids,
        cohort_labels,
        [proj_slice, llm_final_slice],
        device=device,
    )
    lfinal_key = f"llm@L{llm_final_slice[1]}"

    adapter = get_adapter(args.parent)(device=device)
    adapter.load()
    class_tokens = _class_token_lists(adapter.tokenizer, class_names)

    cond_dirs = {
        "occ_0": args.clean_images,
        "occ_25": args.occ25_images,
        "occ_50": args.occ50_images,
    }
    cond_results = {}
    for cond_name, img_dir in cond_dirs.items():
        print(f"\n=== E3 logit readout: {args.parent} / {cond_name} ===", flush=True)
        scored = _score_condition_logits(adapter, img_dir, test_ids, test_labels, class_tokens, args.stem)
        probe_proj = probe_scores["projected"][cond_name]
        probe_lfinal = probe_scores[lfinal_key][cond_name]

        gap_first_lfinal = paired_bootstrap(scored["first_token_correct"], probe_lfinal, resamples=args.resamples)
        gap_sum_lfinal = paired_bootstrap(scored["summed_logprob_correct"], probe_lfinal, resamples=args.resamples)
        gap_first_proj = paired_bootstrap(scored["first_token_correct"], probe_proj, resamples=args.resamples)
        gap_sum_proj = paired_bootstrap(scored["summed_logprob_correct"], probe_proj, resamples=args.resamples)

        cond_results[cond_name] = {
            "test_images": len(test_ids),
            "first_token_accuracy": round(float(scored["first_token_accuracy"]), 6),
            "summed_logprob_accuracy": round(float(scored["summed_logprob_accuracy"]), 6),
            "probe_projected_accuracy": round(float(probe_proj.mean().item()), 6),
            "probe_lfinal_accuracy": round(float(probe_lfinal.mean().item()), 6),
            "gap_first_minus_probe_lfinal": round(float(gap_first_lfinal["point_estimate"]), 6),
            "gap_first_minus_probe_lfinal_ci95": [round(float(gap_first_lfinal["lower"]), 6), round(float(gap_first_lfinal["upper"]), 6)],
            "gap_summed_minus_probe_lfinal": round(float(gap_sum_lfinal["point_estimate"]), 6),
            "gap_summed_minus_probe_lfinal_ci95": [round(float(gap_sum_lfinal["lower"]), 6), round(float(gap_sum_lfinal["upper"]), 6)],
            "gap_first_minus_probe_projected": round(float(gap_first_proj["point_estimate"]), 6),
            "gap_first_minus_probe_projected_ci95": [round(float(gap_first_proj["lower"]), 6), round(float(gap_first_proj["upper"]), 6)],
            "gap_summed_minus_probe_projected": round(float(gap_sum_proj["point_estimate"]), 6),
            "gap_summed_minus_probe_projected_ci95": [round(float(gap_sum_proj["lower"]), 6), round(float(gap_sum_proj["upper"]), 6)],
            "scoring_mode": scored["scoring_mode"],
            "seconds": scored["seconds"],
        }
        print(
            f"{cond_name}: first={scored['first_token_accuracy']:.4f}  summed={scored['summed_logprob_accuracy']:.4f}  "
            f"probe_proj={probe_proj.mean().item():.4f}  probe_{lfinal_key}={probe_lfinal.mean().item():.4f}  "
            f"gap(summed-lfinal)={gap_sum_lfinal['point_estimate']:+.4f}",
            flush=True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "experiment": "E3",
        "parent": args.parent,
        "model_id": adapter.spec.model_id,
        "revision": adapter.spec.revision,
        "stem": args.stem,
        "lfinal_layer": llm_final_slice[1],
        "conditions": cond_results,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
