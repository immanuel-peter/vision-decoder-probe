import argparse
import json
from pathlib import Path
from typing import Any

import torch
from vtb.bootstrap import paired_image_bootstrap


def _stage_key(stage: str, layer: int, num_layers: int = 64) -> str:
    if stage == "projected":
        return "projected"
    return f"llm@{layer / num_layers:g}"


def _recognition_deltas(payload: dict, resamples: int = 10_000) -> dict[str, dict]:
    by_stage = {(c["stage"], c["layer_index"]): c for c in payload["cells"]}
    proj_cells = [c for c in payload["cells"] if c["stage"] == "projected"]
    if len(proj_cells) != 1:
        raise ValueError(f"expected 1 projected cell, found {len(proj_cells)}")
    proj = proj_cells[0]
    proj_labels = torch.tensor(proj["test_labels"])
    proj_correct = torch.tensor(proj["test_predictions_by_seed"]) == proj_labels[None, :]

    deltas = {}
    for (stage, layer), cell in sorted(by_stage.items(), key=lambda kv: (kv[0][0] != "projected", kv[0][1])):
        if stage != "llm":
            continue
        labels = torch.tensor(cell["test_labels"])
        if not torch.equal(labels, proj_labels):
            raise ValueError("test labels differ between llm and projected cells")
        correct = torch.tensor(cell["test_predictions_by_seed"]) == labels[None, :]
        boot = paired_image_bootstrap(correct, proj_correct, resamples=resamples)
        deltas[f"llm@L{layer}"] = {
            "layer_index": layer,
            "relative_depth": cell["relative_depth"],
            "delta_llm_minus_projected": boot["point_estimate"],
            "bootstrap_95ci": boot,
        }
    return deltas


def _strip_recognition(payload: dict, deltas: dict) -> dict:
    cells = []
    for cell in payload["cells"]:
        clean = {
            k: v
            for k, v in cell.items()
            if k not in ("test_predictions_by_seed", "test_labels", "test_image_ids")
        }
        cells.append(clean)
    return {k: v for k, v in payload.items() if k != "cells"} | {
        "cells": cells,
        "deltas_vs_projected": deltas,
    }


def _strip_correspondence(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if k != "measurements"}


def _depth_series(
    rows: list[dict[str, Any]],
    score_key: str,
    deltas: dict[str, dict],
    *,
    higher_is_better: bool,
    num_layers: int = 64,
) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda r: (r["stage"] != "projected", r["layer_index"]))
    series = []
    for r in ordered:
        key = _stage_key(r["stage"], r["layer_index"], num_layers)
        entry: dict[str, Any] = {
            "depth_id": key,
            "stage": r["stage"],
            "layer_index": r["layer_index"],
            "relative_depth": r["layer_index"] / num_layers if r["stage"] == "llm" else 0.0,
            "score": round(float(r[score_key]), 6),
        }
        if f"{score_key}_std" in r:
            entry["std"] = round(float(r[f"{score_key}_std"]), 6)
        elif "test_std" in r and score_key == "test_accuracy":
            entry["std"] = round(float(r["test_std"]), 6)
        if r["stage"] == "llm":
            d = deltas[f"llm@L{r['layer_index']}"]
            ci = d["bootstrap_95ci"]
            entry["delta_vs_projected"] = round(float(d["delta_llm_minus_projected"]), 6)
            entry["ci95_lower"] = round(float(ci["lower"]), 6)
            entry["ci95_upper"] = round(float(ci["upper"]), 6)
        else:
            entry["delta_vs_projected"] = 0.0
        series.append(entry)

    llm_only = [s for s in series if s["stage"] == "llm"]
    best = max(llm_only, key=lambda s: s["score"] if higher_is_better else -s["score"])
    even_layers = {16, 32, 48, 64}
    even_only = [s for s in llm_only if s["layer_index"] in even_layers]
    best_even = max(even_only, key=lambda s: s["score"] if higher_is_better else -s["score"])

    # Linear interpolation error at odd depths (L8, L24, L40, L56) from [projected, L16, L32, L48, L64]
    by_l = {s["layer_index"]: s["score"] for s in llm_only}
    proj_score = next(s["score"] for s in series if s["stage"] == "projected")
    interp_errors = {
        8: abs(by_l[8] - 0.5 * (proj_score + by_l[16])),
        24: abs(by_l[24] - 0.5 * (by_l[16] + by_l[32])),
        40: abs(by_l[40] - 0.5 * (by_l[32] + by_l[48])),
        56: abs(by_l[56] - 0.5 * (by_l[48] + by_l[64])),
    }
    peak_gap = abs(best["score"] - best_even["score"])
    return {
        "metric": score_key,
        "higher_is_better": higher_is_better,
        "series": series,
        "best_llm_8depth": best["depth_id"],
        "best_llm_4depth": best_even["depth_id"],
        "peak_gap_8_vs_4": round(peak_gap, 6),
        "max_odd_interp_error": round(max(interp_errors.values()), 6),
        "odd_interp_errors": {f"L{k}": round(v, 6) for k, v in interp_errors.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize Qwen3.8-27B E1 probe sweep into results/.")
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    rec100_raw = json.loads((args.raw_dir / "recognition_100.json").read_text())
    rec1_raw = json.loads((args.raw_dir / "recognition_1.json").read_text())
    rec100_deltas = _recognition_deltas(rec100_raw)
    rec1_deltas = _recognition_deltas(rec1_raw)

    diode_depth = json.loads((args.raw_dir / "diode_depth.json").read_text())
    diode_normal = json.loads((args.raw_dir / "diode_normal.json").read_text())
    kitti_depth = json.loads((args.raw_dir / "kitti_depth.json").read_text())
    occlusion = json.loads((args.raw_dir / "occlusion_l4.json").read_text())

    navi = json.loads((args.raw_dir / "correspondence" / "qwen3_8_correspondence_navi.json").read_text())
    scannet = json.loads((args.raw_dir / "correspondence" / "qwen3_8_correspondence_scannet.json").read_text())
    spair = json.loads((args.raw_dir / "correspondence" / "qwen3_8_correspondence_spair.json").read_text())

    # Save compact per-axis payloads
    (args.out_dir / "recognition_100.json").write_text(json.dumps(_strip_recognition(rec100_raw, rec100_deltas), indent=2) + "\n")
    (args.out_dir / "recognition_1.json").write_text(json.dumps(_strip_recognition(rec1_raw, rec1_deltas), indent=2) + "\n")
    (args.out_dir / "geometry_diode_depth.json").write_text(json.dumps(diode_depth, indent=2) + "\n")
    (args.out_dir / "geometry_diode_normal.json").write_text(json.dumps(diode_normal, indent=2) + "\n")
    (args.out_dir / "geometry_kitti_depth.json").write_text(json.dumps(kitti_depth, indent=2) + "\n")
    (args.out_dir / "occlusion_l4.json").write_text(json.dumps(occlusion, indent=2) + "\n")
    (args.out_dir / "correspondence_navi.json").write_text(json.dumps(_strip_correspondence(navi), indent=2) + "\n")
    (args.out_dir / "correspondence_scannet.json").write_text(json.dumps(_strip_correspondence(scannet), indent=2) + "\n")
    (args.out_dir / "correspondence_spair.json").write_text(json.dumps(_strip_correspondence(spair), indent=2) + "\n")

    # Build occlusion rows for both identity (2k) and occlusion_l4 (50% kept)
    occ_l4_rows = []
    occ_clean_rows = []
    for c in occlusion["cells"]:
        by_cond = {cond["condition"]: cond for cond in c["conditions"]}
        occ_l4_rows.append(
            {
                "stage": c["stage"],
                "layer_index": c["layer_index"],
                "accuracy": by_cond["occlusion_l4"]["accuracy"],
                "clean_minus_occluded": by_cond["occlusion_l4"]["clean_minus_condition"]["point_estimate"],
            }
        )
        occ_clean_rows.append(
            {
                "stage": c["stage"],
                "layer_index": c["layer_index"],
                "accuracy": by_cond["identity"]["accuracy"],
            }
        )

    axes = {
        "recognition_100": _depth_series(rec100_raw["cells"], "test_accuracy", rec100_deltas, higher_is_better=True),
        "recognition_1": _depth_series(rec1_raw["cells"], "test_accuracy", rec1_deltas, higher_is_better=True),
        "geometry_diode_depth": _depth_series(diode_depth["cells"], "d1", diode_depth["deltas_vs_projected"], higher_is_better=True),
        "geometry_diode_normal": _depth_series(diode_normal["cells"], "mean_deg", diode_normal["deltas_vs_projected"], higher_is_better=False),
        "geometry_kitti_depth": _depth_series(kitti_depth["cells"], "d1", kitti_depth["deltas_vs_projected"], higher_is_better=True),
        "correspondence_navi": _depth_series(navi["cells"], "recall_2cm", navi["deltas_vs_projected"], higher_is_better=True),
        "correspondence_scannet": _depth_series(scannet["cells"], "recall_10px", scannet["deltas_vs_projected"], higher_is_better=True),
        "correspondence_spair": _depth_series(spair["cells"], "pck_0.1", spair["deltas_vs_projected"], higher_is_better=True),
        "occlusion_50pct": _depth_series(occ_l4_rows, "accuracy", occlusion["deltas_vs_projected"]["occlusion_l4"], higher_is_better=True),
        "occlusion_clean_2k": _depth_series(occ_clean_rows, "accuracy", occlusion["deltas_vs_projected"]["identity"], higher_is_better=True),
    }

    # Extraction stats from manifests + correspondence timing
    cache_stats = {}
    total_cache_bytes = 0
    total_extract_seconds = 0.0
    for name, rel in (
        ("imagenet100_pool4", "imagenet100/qwen3_8_448_pool4"),
        ("occlusion_l4_pool4", "occlusion_l4/qwen3_8_448_pool4"),
        ("diode_full", "diode/qwen3_8_448_full"),
        ("kitti_full", "kitti/qwen3_8_448_full"),
    ):
        manifest_path = args.cache_dir / rel / "manifest.json"
        if manifest_path.is_file():
            m = json.loads(manifest_path.read_text())
            cache_stats[name] = {
                "images": m.get("images"),
                "pooled_to": m.get("pooled_to"),
                "batch_size": m.get("batch_size"),
                "elapsed_seconds": m.get("elapsed_seconds"),
                "images_per_second": m.get("images_per_second"),
                "on_disk_bytes": m.get("on_disk_bytes"),
                "on_disk_gb": round((m.get("on_disk_bytes") or 0) / 1e9, 3),
            }
            total_cache_bytes += m.get("on_disk_bytes") or 0
            total_extract_seconds += m.get("elapsed_seconds") or 0.0

    for name, payload in (("correspondence_navi", navi), ("correspondence_scannet", scannet), ("correspondence_spair", spair)):
        cache_stats[name] = {
            "unique_views": payload["unique_views"],
            "pairs": payload["pairs"],
            "batch_size": payload["batch_size"],
            "extract_seconds": payload["extract_seconds"],
            "score_seconds": payload["score_seconds"],
            "on_disk_bytes": 0,
        }
        total_extract_seconds += payload["extract_seconds"]

    summary = {
        "experiment": "E1",
        "parent": "qwen3_8",
        "model_id": "Qwen/Qwen3.8-27B",
        "revision": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
        "num_layers": 64,
        "layer_indices": [8, 16, 24, 32, 40, 48, 56, 64],
        "resolution": 448,
        "dtype": "bfloat16",
        "extraction_batch_size": 8,
        "cache_stats": cache_stats,
        "total_cache_bytes": total_cache_bytes,
        "total_cache_gb": round(total_cache_bytes / 1e9, 3),
        "total_extract_seconds": round(total_extract_seconds, 2),
        "axes": axes,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
