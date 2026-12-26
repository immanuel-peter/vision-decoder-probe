import argparse
import gc
import json
import time
from dataclasses import replace
from pathlib import Path

import torch
from vtb import cache, geometry, geometry_run, probe
from vtb.bootstrap import paired_metric_bootstrap
from vtb.probe_run import feature_provenance, fit_reducer, reducer_method, split_indices

from vdp.sink import DecoderBatch


def load_decoder_batch(run_dir: Path, stage: str, layer: int) -> DecoderBatch:
    tokens, image_ids, meta = cache.load(run_dir, stage, layer)
    pooled = meta.get("pooled_to", "none")
    return DecoderBatch(
        tokens=tokens,
        image_ids=image_ids,
        model_id=meta["model_id"],
        stage=stage,
        layer_index=layer,
        num_layers=int(meta["num_layers"]),
        resolution=int(meta["resolution"]),
        pooled_to=None if pooled == "none" else int(pooled),
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run vtb geometry probes across projected and llm stages.")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--task", default="depth", choices=geometry_run.TASKS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--head", default="multiscale", choices=("multiscale", "linear"))
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--match-capacity", action="store_true")
    ap.add_argument("--standardize-channels", action="store_true", help="standardize training channels before matched PCA")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument(
        "--learning-rates",
        type=float,
        nargs="+",
        default=list(geometry_run.LEARNING_RATES),
    )
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--scale-invariant", action="store_true")
    ap.add_argument("--max-depth", type=float, default=None)
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--device", default="cuda")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    method = reducer_method(standardize_channels=args.standardize_channels, matched=args.match_capacity)
    args.max_depth = geometry_run.depth_range(args.targets, args.max_depth)
    scenes = geometry_run.manifest(args.targets).get("scenes", {})
    headline, higher_is_better = geometry_run.SELECTION[args.task]
    print(f"geometry task={args.task} headline={headline} max_depth={args.max_depth:.1f}m", flush=True)

    chosen = cache.slices(args.run)
    cells = []
    per_image_scores: dict[tuple[str, int], torch.Tensor] = {}
    order, targets, valid, coverage = None, None, None, None

    for stage, layer in chosen:
        started = time.perf_counter()
        batch = load_decoder_batch(args.run, stage, layer)
        if batch.image_ids != order:
            order = batch.image_ids
            targets, valid = geometry_run.load_targets(args.targets, order, args.task)
            coverage = geometry_run.coverage_of(targets, valid)
        split = split_indices(len(order))

        if args.match_capacity:
            reducer = fit_reducer(batch.tokens.float(), split, args.width, standardize_channels=args.standardize_channels)
            batch = replace(batch, tokens=reducer(batch.tokens.float()))

        features = geometry.batch_dense_maps(batch).float()
        parameters = probe.parameter_count(geometry_run.build_head(features.shape[1], args.task, args))

        best_rate, selection = geometry_run.select_learning_rate(
            features, targets, valid, split, args.task, args
        )
        per_seed = []
        seed_image_values = []
        for seed in range(args.seeds):
            model = geometry_run.train_cell(features, targets, valid, split, args.task, args, best_rate, seed)
            metrics = geometry_run.score(model, features, targets, valid, split.test, args.task, args)
            per_seed.append(geometry_run.summarise(metrics, coverage, order, split.test, scenes))
            seed_image_values.append(metrics[headline].cpu())
            del model

        per_image_scores[(stage, layer)] = torch.stack(seed_image_values)
        result = (
            geometry_run.aggregate(per_seed)
            | selection
            | {
                "seeds": args.seeds,
                "seed_ids": list(range(args.seeds)),
                "learning_rate_search_seed": 0,
                "per_seed": per_seed,
                "max_depth": args.max_depth,
                "model_id": batch.model_id,
                "stage": stage,
                "layer_index": layer,
                "relative_depth": batch.relative_depth,
                "token_width": features.shape[1],
                "grid": features.shape[-1],
                "trainable_parameters": parameters,
                "seconds": round(time.perf_counter() - started, 1),
            }
        )
        cells.append(result)
        print(
            f"{stage:>9} L{layer:02d}  depth {result['relative_depth']:.3f}  "
            f"{headline} {result[headline]:.4f} +- {result[headline + '_std']:.4f}  "
            f"lr {result['learning_rate']:g}  {result['seconds']:.0f}s",
            flush=True,
        )
        del features, batch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    proj_keys = [k for k in per_image_scores if k[0] == "projected"]
    deltas_vs_projected = {}
    if len(proj_keys) == 1:
        proj_scores = per_image_scores[proj_keys[0]]
        for cell in cells:
            if cell["stage"] == "llm":
                key = f"llm@L{cell['layer_index']}"
                llm_scores = per_image_scores[(cell["stage"], cell["layer_index"])]
                raw_diff = (llm_scores.float().mean(dim=0) - proj_scores.float().mean(dim=0)).mean().item()
                boot = paired_metric_bootstrap(
                    llm_scores,
                    proj_scores,
                    higher_is_better=True,
                    resamples=args.resamples,
                )
                deltas_vs_projected[key] = {
                    "layer_index": cell["layer_index"],
                    "relative_depth": cell["relative_depth"],
                    "metric": headline,
                    "higher_is_better": higher_is_better,
                    "delta_llm_minus_projected": raw_diff,
                    "bootstrap_95ci": boot,
                }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": args.task,
        "headline_metric": headline,
        "higher_is_better": higher_is_better,
        "images": len(order) if order else 0,
        "train_images": len(split.train) if order else 0,
        "test_images": len(split.test) if order else 0,
        "feature_provenance": feature_provenance(args.run),
        "device": args.device,
        "batch_size": args.batch_size,
        "capacity_matched": args.match_capacity,
        "method": method,
        "width": args.width,
        "head": args.head,
        "epochs": args.epochs,
        "seeds": args.seeds,
        "learning_rates": args.learning_rates,
        "cells": cells,
        "deltas_vs_projected": deltas_vs_projected,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
