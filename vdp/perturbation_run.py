import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from vtb import cache, probe_run
from vtb.bootstrap import paired_bootstrap, paired_image_bootstrap


@torch.inference_mode()
def correctness(model, features, labels, index, device, batch_size: int = 512) -> torch.Tensor:
    model.eval()
    values = []
    for start in range(0, len(index), batch_size):
        chunk = index[start : start + batch_size]
        prediction = model(features[chunk].to(device)).argmax(dim=-1).cpu()
        values.append((prediction == labels[chunk]).float())
    return torch.cat(values)


def output_protocol(args, num_classes: int | None = None) -> dict:
    return {
        "training": "clean features only",
        "inference": "same frozen reducer and readout for every condition",
        "capacity_matched_width": args.width,
        "readout": args.readout,
        "classes": num_classes,
        "epochs": args.epochs,
        "seeds": args.seeds,
        "learning_rates": args.learning_rates,
        "learning_rate_search_seed": 0,
        "retraining_seeds": list(range(args.seeds)),
        "device": args.device,
        "torch_threads": torch.get_num_threads(),
        "batch_size": args.batch_size,
        "standardize_channels": args.standardize_channels,
        "pairing": "seed-mean correctness, paired over test images",
        "method": probe_run.reducer_method(standardize_channels=args.standardize_channels),
    }


def _condition_details(manifest: dict) -> dict[str, dict]:
    details = {"identity": {"factor": "identity", "level": 0, "value": 0}}
    names = {
        "scale": "scale",
        "occlusion": "occlusion",
        "motion_blur_radius_pixels": "motion_blur",
    }
    for source_name, factor in names.items():
        if source_name not in manifest["factors"]:
            continue
        for level, value in enumerate(manifest["factors"][source_name][1:], 1):
            details[f"{factor}_l{level}"] = {
                "factor": factor,
                "level": level,
                "value": value,
            }
    return details


def _align_tokens(
    tokens: torch.Tensor, image_ids: list[str], target_ids: list[str]
) -> tuple[torch.Tensor, list[str]]:
    if image_ids == target_ids:
        return tokens, image_ids
    index_by_id = {img_id: idx for idx, img_id in enumerate(image_ids)}
    missing = [img_id for img_id in target_ids if img_id not in index_by_id]
    if missing:
        raise ValueError(f"clean cache missing {len(missing)} image ids (first: {missing[0]!r})")
    order = torch.tensor([index_by_id[img_id] for img_id in target_ids], dtype=torch.long)
    return tokens.index_select(0, order), list(target_ids)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run fixed-readout perturbation scoring across projected and all llm depths."
    )
    ap.add_argument("--clean-run", type=Path, required=True)
    ap.add_argument("--perturbed-runs", nargs="+", required=True, metavar="COND=PATH")
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--transform-manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--readout", default="attention", choices=("attention", "mean"))
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--learning-rates",
        type=float,
        nargs="+",
        default=list(probe_run.LEARNING_RATES),
    )
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--standardize-channels", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    transform_manifest = json.loads(args.transform_manifest.read_text())
    details = _condition_details(transform_manifest)
    cond_paths: dict[str, Path] = {}
    for spec in args.perturbed_runs:
        cond, path_str = spec.split("=", 1)
        cond_paths[cond] = Path(path_str)
    conditions = list(cond_paths.keys())

    label_map = json.loads(args.labels.read_text())["labels"]
    num_classes = len(set(label_map.values()))

    selected = cache.slices(args.clean_run)
    cells = []
    clean_correct_by_cell: dict[tuple[str, int], torch.Tensor] = {}
    cond_correct_by_cell: dict[str, dict[tuple[str, int], torch.Tensor]] = {c: {} for c in conditions}

    for stage, layer in selected:
        started = time.perf_counter()
        first_cond = conditions[0]
        ref_tokens, ref_ids, _ = cache.load(cond_paths[first_cond], stage, layer)
        if len(ref_ids) != transform_manifest["images"] or len(set(ref_ids)) != len(ref_ids):
            raise ValueError(f"perturbed cache {cond_paths[first_cond]} does not match manifest count")

        clean_tokens_all, clean_ids_all, meta = cache.load(args.clean_run, stage, layer)
        clean_tokens, image_ids = _align_tokens(clean_tokens_all, clean_ids_all, ref_ids)
        del clean_tokens_all, ref_tokens

        labels = torch.tensor([label_map[image_id] for image_id in image_ids])
        split = probe_run.split_indices(len(image_ids))
        reducer = probe_run.fit_reducer(
            clean_tokens.float(),
            split,
            args.width,
            standardize_channels=args.standardize_channels,
        )
        clean = reducer(clean_tokens.float())

        search = {}
        best_rate, best_val = None, -1.0
        for rate in args.learning_rates:
            _, val, _ = probe_run.train_once(
                clean,
                labels,
                split,
                num_classes,
                args.readout,
                rate,
                0,
                args.device,
                args.epochs,
                args.batch_size,
            )
            search[f"{rate:g}"] = round(val, 4)
            if val > best_val:
                best_rate, best_val = rate, val

        models = []
        clean_correct_list = []
        for seed in range(args.seeds):
            model, _, _ = probe_run.train_once(
                clean,
                labels,
                split,
                num_classes,
                args.readout,
                best_rate,
                seed,
                args.device,
                args.epochs,
                args.batch_size,
            )
            models.append(model)
            clean_correct_list.append(correctness(model, clean, labels, split.test, args.device))
        clean_correct = torch.stack(clean_correct_list)
        clean_correct_by_cell[(stage, layer)] = clean_correct

        condition_results = [
            {
                **details["identity"],
                "condition": "identity",
                "accuracy": clean_correct.mean().item(),
                "accuracy_by_seed": clean_correct.mean(dim=1).tolist(),
                "clean_minus_condition": {
                    "point_estimate": 0.0,
                    "lower": 0.0,
                    "upper": 0.0,
                    "confidence": 0.95,
                    "resamples": args.resamples,
                    "bootstrap_seed": 0,
                    "difference": "first_minus_second",
                },
            }
        ]
        for condition in conditions:
            perturbed_tokens, perturbed_ids, _ = cache.load(cond_paths[condition], stage, layer)
            if perturbed_ids != image_ids:
                raise ValueError(f"image order differs for {cond_paths[condition]}")
            perturbed = reducer(perturbed_tokens.float())
            perturbed_correct = torch.stack(
                [correctness(model, perturbed, labels, split.test, args.device) for model in models]
            )
            cond_correct_by_cell[condition][(stage, layer)] = perturbed_correct
            interval = paired_bootstrap(
                clean_correct.mean(dim=0),
                perturbed_correct.mean(dim=0),
                resamples=args.resamples,
            )
            condition_results.append(
                {
                    **details[condition],
                    "condition": condition,
                    "accuracy": perturbed_correct.mean().item(),
                    "accuracy_by_seed": perturbed_correct.mean(dim=1).tolist(),
                    "clean_minus_condition": interval,
                }
            )

        cells.append(
            {
                "model_id": meta["model_id"],
                "stage": stage,
                "layer_index": layer,
                "relative_depth": float(meta["relative_depth"]),
                "capacity_matched": True,
                "readout": args.readout,
                "classes": num_classes,
                "learning_rate": best_rate,
                "learning_rate_search": search,
                "validation_accuracy": best_val,
                "train_images": len(split.train),
                "validation_images": len(split.val),
                "test_images": len(split.test),
                "seed_ids": list(range(args.seeds)),
                "learning_rate_search_seed": 0,
                "sample_ids_sha256": hashlib.sha256(json.dumps(image_ids).encode()).hexdigest(),
                "conditions": condition_results,
                "seconds": round(time.perf_counter() - started, 1),
            }
        )
        cond_str = "  ".join(
            f"{c['condition']}={c['accuracy']:.4f}" for c in condition_results
        )
        print(f"{stage:>9} L{layer:02d}  {cond_str}  lr={best_rate:g}", flush=True)

    proj_keys = [k for k in clean_correct_by_cell if k[0] == "projected"]
    deltas_vs_projected: dict[str, dict] = {}
    if len(proj_keys) == 1:
        proj_key = proj_keys[0]
        for cond_name in ["identity", *conditions]:
            table = clean_correct_by_cell if cond_name == "identity" else cond_correct_by_cell[cond_name]
            deltas_vs_projected[cond_name] = {}
            for cell in cells:
                if cell["stage"] == "llm":
                    k = (cell["stage"], cell["layer_index"])
                    boot = paired_image_bootstrap(
                        table[k], table[proj_key], resamples=args.resamples
                    )
                    deltas_vs_projected[cond_name][f"llm@L{cell['layer_index']}"] = {
                        "layer_index": cell["layer_index"],
                        "relative_depth": cell["relative_depth"],
                        "delta_llm_minus_projected": boot["point_estimate"],
                        "bootstrap_95ci": boot,
                    }

    output = {
        "images": transform_manifest["images"],
        "transform_manifest_sha256": hashlib.sha256(args.transform_manifest.read_bytes()).hexdigest(),
        "protocol": output_protocol(args, num_classes),
        "cells": cells,
        "deltas_vs_projected": deltas_vs_projected,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
