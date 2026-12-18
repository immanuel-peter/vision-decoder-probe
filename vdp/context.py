import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from vtb import correspondence_run as vtb_corr
from vtb.adapters.common import default_device
from vtb.bootstrap import paired_bootstrap
from vtb.correspondence_bootstrap import PRIMARY

from vdp.adapters import ParentAdapter, get_adapter, list_adapters
from vdp.correspondence_run import _dataset_root, _extract_view_bank, _unique_views
from vdp.hooks import ResidualTap, run_with_early_stop
from vdp.types import DepthSchedule


def _score_shared_context(
    adapter: ParentAdapter,
    dataset_name: str,
    dataset: Any,
    layer_indices: list[int],
    *,
    batch_size: int,
    swap: bool,
    score_args: argparse.Namespace,
) -> tuple[list[dict], float]:
    block_indices = [layer - 1 for layer in layer_indices]
    rows: list[dict] = []
    started = time.perf_counter()

    for offset in range(0, len(dataset), batch_size):
        end = min(len(dataset), offset + batch_size)
        instances = [dataset[i] for i in range(offset, end)]
        actual = len(instances)
        pairs = [
            [inst["images"][1], inst["images"][0]] if swap else [inst["images"][0], inst["images"][1]]
            for inst in instances
        ]
        ids = [inst["id"] for inst in instances]

        if actual < batch_size:
            pad = batch_size - actual
            padded_pairs = pairs + [pairs[-1]] * pad
            padded_ids = ids + [f"__pad_{i}" for i in range(pad)]
        else:
            padded_pairs = pairs
            padded_ids = ids

        batch = adapter.prepare_multi_image_inputs(padded_pairs, padded_ids)
        with ResidualTap(
            adapter.decoder_layers(),
            block_indices,
            transform=lambda h, b=batch: torch.stack(
                [b.extract_image_tokens(h, 0), b.extract_image_tokens(h, 1)], dim=1
            ),
            early_stop=True,
            to_cpu=True,
        ) as captured:
            run_with_early_stop(adapter.forward_prefill, batch)

        for row_idx, inst in enumerate(instances):
            pair_features: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
            for layer_idx in layer_indices:
                both = captured[layer_idx - 1][row_idx]
                tok_a, tok_b = (both[1], both[0]) if swap else (both[0], both[1])
                pair_features[("llm", layer_idx)] = (tok_a, tok_b)
            cells = vtb_corr.score_pair(dataset_name, inst, pair_features, score_args)
            row: dict[str, Any] = {"pair_id": inst["id"], "cells": cells}
            for key in ("angle", "class", "viewpoint"):
                if key in inst:
                    row[key] = inst[key]
            rows.append(row)

        if end == len(dataset) or (end // batch_size) % 25 == 0:
            elapsed = time.perf_counter() - started
            tag = "1ctx_ba" if swap else "1ctx_ab"
            print(f"{dataset_name} [{tag}] {end}/{len(dataset)} pairs  {end / elapsed:5.2f} pair/s", flush=True)

    return rows, time.perf_counter() - started


def _compute_two_ctx(
    adapter: ParentAdapter,
    dataset_name: str,
    dataset: Any,
    layer_indices: list[int],
    *,
    batch_size: int,
    score_args: argparse.Namespace,
) -> list[dict]:
    views, pair_keys = _unique_views(dataset_name, dataset)
    bank, _ = _extract_view_bank(
        adapter,
        views,
        layer_indices,
        batch_size=batch_size,
        include_projected=False,
    )
    rows = []
    for index in range(len(dataset)):
        instance = dataset[index]
        k0, k1 = pair_keys[index]
        pair_features = {
            ("llm", layer_idx): (bank[k0][("llm", layer_idx)], bank[k1][("llm", layer_idx)])
            for layer_idx in layer_indices
        }
        cells = vtb_corr.score_pair(dataset_name, instance, pair_features, score_args)
        rows.append({"pair_id": instance["id"], "cells": cells})
    return rows


def _paired_diff(
    rows_a: list[dict],
    rows_b: list[dict],
    cell_key: str,
    metric: str,
    resamples: int,
) -> dict:
    if len(rows_a) != len(rows_b):
        raise ValueError(f"row count mismatch: {len(rows_a)} vs {len(rows_b)}")
    paired = []
    for ra, rb in zip(rows_a, rows_b):
        if ra["pair_id"] != rb["pair_id"]:
            raise ValueError(f"pair_id mismatch: {ra['pair_id']} vs {rb['pair_id']}")
        va = ra["cells"][cell_key][metric]
        vb = rb["cells"][cell_key][metric]
        if math.isfinite(va) and math.isfinite(vb):
            paired.append((va, vb))
    result = paired_bootstrap(
        torch.tensor([a for a, _ in paired]),
        torch.tensor([b for _, b in paired]),
        resamples=resamples,
        confidence=0.95,
        seed=0,
    )
    return result | {"pairs": len(paired)}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="E2: Shared-context (1 ctx vs 2 ctx) cross-view correspondence.")
    ap.add_argument("--parent", required=True, choices=list_adapters())
    ap.add_argument("--datasets", nargs="+", choices=sorted(vtb_corr.DATASETS), default=["navi", "scannet", "spair"])
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--two-ctx-dir", type=Path, default=None, help="reuse E1 raw correspondence JSONs if present")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--depths", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--evaluation-side", type=int, default=64)
    ap.add_argument("--num-correspondences", type=int, default=1000)
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--device", default=None)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = args.device or default_device()
    adapter = get_adapter(args.parent)(device=device)
    schedule = DepthSchedule(adapter.spec.num_layers, args.depths)
    layer_indices = schedule.layer_indices()
    adapter.load(max_layer=max(layer_indices))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    score_args = argparse.Namespace(
        device=device,
        resolution=adapter.resolution,
        evaluation_side=args.evaluation_side,
        num_correspondences=args.num_correspondences,
    )

    dataset_summaries = {}
    for dataset_name in args.datasets:
        print(f"\n=== E2 shared-context: {args.parent} / {dataset_name} ===", flush=True)
        ds_root = _dataset_root(args.data_root, dataset_name)
        dataset = vtb_corr.DATASETS[dataset_name](ds_root, adapter.resolution)
        metric = PRIMARY[dataset_name]

        two_ctx_rows = None
        if args.two_ctx_dir is not None:
            candidate = args.two_ctx_dir / f"{args.parent}_correspondence_{dataset_name}.json"
            if candidate.is_file():
                two_ctx_rows = json.loads(candidate.read_text())["measurements"]
                print(f"reused {len(two_ctx_rows)} 2-ctx measurements from {candidate}", flush=True)
        if two_ctx_rows is None:
            two_ctx_rows = _compute_two_ctx(
                adapter, dataset_name, dataset, layer_indices, batch_size=args.batch_size * 2, score_args=score_args
            )

        ab_rows, ab_sec = _score_shared_context(
            adapter, dataset_name, dataset, layer_indices, batch_size=args.batch_size, swap=False, score_args=score_args
        )
        ba_rows, ba_sec = _score_shared_context(
            adapter, dataset_name, dataset, layer_indices, batch_size=args.batch_size, swap=True, score_args=score_args
        )

        sum_2ctx = {c["layer_index"]: c[metric] for c in vtb_corr.summarise(dataset_name, two_ctx_rows) if c["stage"] == "llm"}
        sum_ab = {c["layer_index"]: c[metric] for c in vtb_corr.summarise(dataset_name, ab_rows) if c["stage"] == "llm"}
        sum_ba = {c["layer_index"]: c[metric] for c in vtb_corr.summarise(dataset_name, ba_rows) if c["stage"] == "llm"}

        layers_out = []
        for layer_idx in layer_indices:
            key = f"llm:{layer_idx}"
            gain_ab = _paired_diff(ab_rows, two_ctx_rows, key, metric, args.resamples)
            gain_ba = _paired_diff(ba_rows, two_ctx_rows, key, metric, args.resamples)
            swap_diff = _paired_diff(ab_rows, ba_rows, key, metric, args.resamples)
            layers_out.append(
                {
                    "layer_index": layer_idx,
                    "relative_depth": round(layer_idx / adapter.spec.num_layers, 6),
                    "two_ctx": round(float(sum_2ctx[layer_idx]), 6),
                    "one_ctx_ab": round(float(sum_ab[layer_idx]), 6),
                    "one_ctx_ba": round(float(sum_ba[layer_idx]), 6),
                    "gain_ab": round(float(gain_ab["point_estimate"]), 6),
                    "gain_ab_ci95": [round(float(gain_ab["lower"]), 6), round(float(gain_ab["upper"]), 6)],
                    "gain_ba": round(float(gain_ba["point_estimate"]), 6),
                    "gain_ba_ci95": [round(float(gain_ba["lower"]), 6), round(float(gain_ba["upper"]), 6)],
                    "swap_diff_ab_minus_ba": round(float(swap_diff["point_estimate"]), 6),
                    "swap_diff_ci95": [round(float(swap_diff["lower"]), 6), round(float(swap_diff["upper"]), 6)],
                    "pairs": gain_ab["pairs"],
                }
            )
            print(
                f"L{layer_idx:02d}  2ctx={sum_2ctx[layer_idx]:.4f}  1ctx_ab={sum_ab[layer_idx]:.4f} "
                f"(+{gain_ab['point_estimate']:.4f})  1ctx_ba={sum_ba[layer_idx]:.4f} "
                f"(+{gain_ba['point_estimate']:.4f})",
                flush=True,
            )

        ds_payload = {
            "dataset": dataset_name,
            "metric": metric,
            "pairs": len(dataset),
            "ab_seconds": round(ab_sec, 2),
            "ba_seconds": round(ba_sec, 2),
            "layers": layers_out,
        }
        (args.out_dir / f"e2_{dataset_name}.json").write_text(json.dumps(ds_payload, indent=2) + "\n")
        dataset_summaries[dataset_name] = ds_payload

    summary = {
        "experiment": "E2",
        "parent": args.parent,
        "model_id": adapter.spec.model_id,
        "revision": adapter.spec.revision,
        "num_layers": adapter.spec.num_layers,
        "layer_indices": layer_indices,
        "resolution": adapter.resolution,
        "batch_size": args.batch_size,
        "datasets": dataset_summaries,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
