import argparse
import json
import time
from pathlib import Path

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

    # Prefill [prefix, img, stem, tok_0..tok_{m-2}] and sum exact log-probs for tok_0..tok_{m-1}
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
    extra_forwards = 0
    started = time.perf_counter()

    first_tok_ids = torch.tensor([toks[0] for toks in class_tokens], dtype=torch.long)

    for idx, img_id in enumerate(test_ids):
        candidates = list(image_dir.glob(f"{img_id}.*"))
        if not candidates:
            raise FileNotFoundError(f"missing image {img_id} under {image_dir}")
        with Image.open(candidates[0]) as raw:
            img = raw.convert("RGB")

        batch = adapter.prepare_inputs([img], [img_id], text_suffix=stem)
        out = adapter.forward_prefill(batch, output_hidden_states=False)
        log_p_0 = F.log_softmax(out.logits[0, -1, :].float(), dim=-1).cpu()
        upper_bounds = log_p_0[first_tok_ids]
        first_pred = int(upper_bounds.argmax().item())
        first_preds.append(first_pred)

        # Exact branch-and-bound over all 100 classes using upper bound UB(c) = log P(tok_0(c))
        order = torch.argsort(upper_bounds, descending=True).tolist()
        best_score = float("-inf")
        best_class = first_pred
        for cls_id in order:
            ub = float(upper_bounds[cls_id].item())
            if ub <= best_score:
                break
            toks = class_tokens[cls_id]
            if len(toks) == 1:
                score = ub
            else:
                score = _score_multi_token_class(adapter, img, img_id, stem, toks, log_p_0)
                extra_forwards += 1
            if score > best_score:
                best_score = score
                best_class = cls_id
        summed_preds.append(best_class)

        if (idx + 1) % 50 == 0 or idx + 1 == len(test_ids):
            elapsed = time.perf_counter() - started
            print(
                f"E3 {image_dir.name} {idx + 1}/{len(test_ids)}  "
                f"avg_extra_fwd={extra_forwards / (idx + 1):.2f}  {elapsed:.1f}s",
                flush=True,
            )

    first_correct = (torch.tensor(first_preds) == test_labels).float()
    summed_correct = (torch.tensor(summed_preds) == test_labels).float()
    return {
        "first_token_correct": first_correct,
        "summed_logprob_correct": summed_correct,
        "first_token_accuracy": first_correct.mean().item(),
        "summed_logprob_accuracy": summed_correct.mean().item(),
        "avg_extra_forwards_per_image": round(extra_forwards / len(test_ids), 3),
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

    # Determine the exact 2,000-image perturbation cohort order from occ50 cache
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
            "avg_extra_forwards_per_image": scored["avg_extra_forwards_per_image"],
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
