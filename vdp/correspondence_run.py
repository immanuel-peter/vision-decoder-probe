import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from vtb import correspondence_run as vtb_corr
from vtb.adapters.common import default_device
from vtb.bootstrap import paired_bootstrap
from vtb.correspondence_bootstrap import PRIMARY

from vdp.adapters import ParentAdapter, get_adapter, list_adapters
from vdp.hooks import ResidualTap, run_with_early_stop
from vdp.types import DepthSchedule


def _unique_views(dataset_name: str, dataset: Any) -> tuple[list[tuple[Any, Image.Image]], list[tuple[Any, Any]]]:
    """Deduplicate canonical single views so each image is encoded once."""
    view_images: dict[Any, Image.Image] = {}
    pair_keys: list[tuple[Any, Any]] = []

    if dataset_name == "spair":
        for row in dataset.rows:
            category = row["category"]
            _, first, second = row["filename"].split(":")[0].split("-")
            k0, k1 = (category, first), (category, second)
            pair_keys.append((k0, k1))
            for key, img_id in ((k0, first), (k1, second)):
                if key not in view_images:
                    with Image.open(dataset.root / "JPEGImages" / category / f"{img_id}.jpg") as raw:
                        view_images[key], _ = vtb_corr.canonical(raw, dataset.resolution)
    elif dataset_name == "scannet":
        for scene, first, second, _ in dataset.rows:
            k0, k1 = (scene, first), (scene, second)
            pair_keys.append((k0, k1))
            for key, frame_id in ((k0, first), (k1, second)):
                if key not in view_images:
                    depth = vtb_corr.read_depth(dataset.root / scene / "depth" / f"{frame_id}.png")
                    with Image.open(dataset.root / scene / "color" / f"{frame_id}.jpg") as raw:
                        aligned = vtb_corr.align_rgb_to_depth(
                            ImageOps.exif_transpose(raw).convert("RGB"), depth
                        )
                        view_images[key], _ = vtb_corr.canonical(aligned, dataset.resolution)
    elif dataset_name == "navi":
        for object_name, first, second, ann_0, ann_1 in dataset.rows:
            k0, k1 = (object_name, first), (object_name, second)
            pair_keys.append((k0, k1))
            for key, img_id, ann in ((k0, first, ann_0), (k1, second, ann_1)):
                if key not in view_images:
                    view_images[key] = dataset._view(object_name, img_id, ann)[0]
    else:
        raise ValueError(f"unsupported dataset {dataset_name!r}")

    ordered = list(view_images.items())
    return ordered, pair_keys


def _extract_view_bank(
    adapter: ParentAdapter,
    views: list[tuple[Any, Image.Image]],
    layer_indices: list[int],
    *,
    batch_size: int,
    include_projected: bool,
) -> tuple[dict[Any, dict[tuple[str, int], torch.Tensor]], float]:
    block_indices = [layer - 1 for layer in layer_indices]
    bank: dict[Any, dict[tuple[str, int], torch.Tensor]] = {}
    started = time.perf_counter()

    for offset in range(0, len(views), batch_size):
        chunk = views[offset : offset + batch_size]
        actual = len(chunk)
        keys = [k for k, _ in chunk]
        imgs = [img for _, img in chunk]
        ids = [str(k) for k in keys]

        if actual < batch_size:
            pad = batch_size - actual
            padded_imgs = imgs + [imgs[-1]] * pad
            padded_ids = ids + [f"__pad_{i}" for i in range(pad)]
        else:
            padded_imgs = imgs
            padded_ids = ids

        batch = adapter.prepare_inputs(padded_imgs, padded_ids)
        proj = adapter.extract_projected(batch)[:actual] if include_projected else None

        with ResidualTap(
            adapter.decoder_layers(),
            block_indices,
            transform=lambda h, b=batch: b.extract_image_tokens(h, image_index=0),
            early_stop=True,
            to_cpu=True,
        ) as captured:
            run_with_early_stop(adapter.forward_prefill, batch)

        for row_idx, key in enumerate(keys):
            entry: dict[tuple[str, int], torch.Tensor] = {}
            if proj is not None:
                entry[("projected", adapter.spec.num_layers)] = proj[row_idx]
            for layer_idx in layer_indices:
                entry[("llm", layer_idx)] = captured[layer_idx - 1][row_idx]
            bank[key] = entry

        done = offset + actual
        if done == len(views) or (done // batch_size) % 25 == 0:
            elapsed = time.perf_counter() - started
            print(f"views {done}/{len(views)}  {done / elapsed:5.2f} img/s", flush=True)

    return bank, time.perf_counter() - started


def _top_share(values: torch.Tensor, count: int) -> float:
    return round((values.topk(min(count, len(values))).values.sum() / values.sum()).item(), 6)


@torch.inference_mode()
def _channel_stats(
    bank: dict[Any, dict[tuple[str, int], torch.Tensor]], device: str
) -> tuple[dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]], dict[str, dict]]:
    """Per-stage channel mean and std over every token in the view bank, plus how concentrated the channels are."""
    scalers, concentration = {}, {}
    for key in next(iter(bank.values())):
        count, total, square = 0, 0.0, 0.0
        for entry in bank.values():
            tokens = entry[key].to(device).double()
            count += len(tokens)
            total = total + tokens.sum(dim=0)
            square = square + tokens.square().sum(dim=0)
        mean = total / count
        variance = (square - count * mean.square()).clamp_min(0) / (count - 1)
        scalers[key] = (mean.float(), variance.sqrt().clamp_min(1e-6).float())
        concentration[f"{key[0]}:{key[1]}"] = {
            "channels": len(mean),
            "energy_top1": _top_share(square, 1),
            "energy_top10": _top_share(square, 10),
            "variance_top1": _top_share(variance, 1),
            "variance_top10": _top_share(variance, 10),
        }
    return scalers, concentration


def _standardize(tokens: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (tokens.to(mean.device).float() - mean) / scale


def _pair_bootstrap(rows: list[dict], first_key: str, second_key: str, metric: str, resamples: int) -> dict:
    paired = [
        (row["cells"][first_key][metric], row["cells"][second_key][metric])
        for row in rows
    ]
    paired = [(a, b) for a, b in paired if math.isfinite(a) and math.isfinite(b)]
    result = paired_bootstrap(
        torch.tensor([a for a, _ in paired]),
        torch.tensor([b for _, b in paired]),
        resamples=resamples,
        confidence=0.95,
        seed=0,
    )
    return result | {"pairs": len(paired)}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run Probe3D correspondence across projected and llm stages.")
    ap.add_argument("--parent", required=True, choices=list_adapters())
    ap.add_argument("--datasets", nargs="+", choices=sorted(vtb_corr.DATASETS), default=["navi", "scannet", "spair"])
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--depths", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--evaluation-side", type=int, default=64)
    ap.add_argument("--num-correspondences", type=int, default=1000)
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--standardize-channels", action="store_true", help="also score channel-standardized features")
    ap.add_argument("--device", default=None)
    return ap


def _dataset_root(data_root: Path, name: str) -> Path:
    mapping = {
        "scannet": data_root / "scannet" / "scannet_test_1500",
        "navi": data_root / "navi" / "navi_v1",
        "spair": data_root / "spair" / "SPair-71k",
    }
    return mapping[name]


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = args.device or default_device()
    adapter = get_adapter(args.parent)(device=device)
    schedule = DepthSchedule(adapter.spec.num_layers, args.depths)
    layer_indices = schedule.layer_indices()
    adapter.load(max_layer=max(layer_indices))
    score_device = default_device() if device == "auto" else device

    args.out_dir.mkdir(parents=True, exist_ok=True)
    score_args = argparse.Namespace(
        device=score_device,
        resolution=adapter.resolution,
        evaluation_side=args.evaluation_side,
        num_correspondences=args.num_correspondences,
    )

    for dataset_name in args.datasets:
        print(f"\n=== correspondence: {dataset_name} ===", flush=True)
        ds_root = _dataset_root(args.data_root, dataset_name)
        dataset = vtb_corr.DATASETS[dataset_name](ds_root, adapter.resolution)
        views, pair_keys = _unique_views(dataset_name, dataset)
        print(f"{dataset_name}: {len(dataset)} pairs, {len(views)} unique views", flush=True)

        bank, extract_seconds = _extract_view_bank(
            adapter,
            views,
            layer_indices,
            batch_size=args.batch_size,
            include_projected=True,
        )

        scalings = {"raw": None}
        concentration = None
        if args.standardize_channels:
            scalings["standardized"], concentration = _channel_stats(bank, score_device)

        scaled_rows: dict[str, list[dict]] = {name: [] for name in scalings}
        score_start = time.perf_counter()
        for index in range(len(dataset)):
            instance = dataset[index]
            k0, k1 = pair_keys[index]
            for name, scalers in scalings.items():
                pair_features = {
                    stage_layer: tuple(
                        bank[k][stage_layer] if scalers is None else _standardize(bank[k][stage_layer], *scalers[stage_layer])
                        for k in (k0, k1)
                    )
                    for stage_layer in bank[k0]
                }
                cells = vtb_corr.score_pair(dataset_name, instance, pair_features, score_args)
                row = {"pair_id": instance["id"], "cells": cells}
                for key in ("angle", "class", "viewpoint"):
                    if key in instance:
                        row[key] = instance[key]
                scaled_rows[name].append(row)
            if (index + 1) % 250 == 0 or index + 1 == len(dataset):
                print(f"scored {index + 1}/{len(dataset)} pairs", flush=True)
        score_seconds = time.perf_counter() - score_start

        for scaling, rows in scaled_rows.items():
            suffix = "" if scaling == "raw" else f"_{scaling}"
            summary_cells = vtb_corr.summarise(dataset_name, rows)
            primary_metric = PRIMARY[dataset_name]
            proj_key = f"projected:{adapter.spec.num_layers}"
            deltas_vs_projected = {}
            for layer_idx in layer_indices:
                llm_key = f"llm:{layer_idx}"
                boot = _pair_bootstrap(rows, llm_key, proj_key, primary_metric, args.resamples)
                deltas_vs_projected[f"llm@L{layer_idx}"] = {
                    "layer_index": layer_idx,
                    "relative_depth": layer_idx / adapter.spec.num_layers,
                    "metric": primary_metric,
                    "delta_llm_minus_projected": boot["point_estimate"],
                    "bootstrap_95ci": boot,
                }

            payload = {
                "dataset": dataset_name,
                "parent": args.parent,
                "model_id": adapter.spec.model_id,
                "revision": adapter.spec.revision,
                "channel_scaling": scaling,
                "resolution": adapter.resolution,
                "batch_size": args.batch_size,
                "evaluation_side": args.evaluation_side,
                "num_correspondences": args.num_correspondences,
                "pairs": len(rows),
                "unique_views": len(views),
                "channel_concentration": concentration,
                "extract_seconds": round(extract_seconds, 2),
                "score_seconds": round(score_seconds, 2),
                "primary_metric": primary_metric,
                "cells": summary_cells,
                "deltas_vs_projected": deltas_vs_projected,
                "measurements": rows,
            }
            out_path = args.out_dir / f"{args.parent}_correspondence_{dataset_name}{suffix}.json"
            out_path.write_text(json.dumps(payload, indent=2, allow_nan=True) + "\n")
            for cell in summary_cells:
                print(
                    f"{cell['stage']:>9} L{cell['layer_index']:02d}  {scaling} {primary_metric}={cell[primary_metric]:.4f}",
                    flush=True,
                )
            print(f"wrote {out_path}", flush=True)
        del bank


if __name__ == "__main__":
    main()
