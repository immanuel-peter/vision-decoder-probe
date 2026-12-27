import argparse
import json
from pathlib import Path

from summarize_e1 import _depth_series

AXES = {
    "geometry_diode_depth": ("diode_depth", "d1", True),
    "geometry_kitti_depth": ("kitti_depth", "d1", True),
    "geometry_diode_normal": ("diode_normal", "mean_deg", False),
    "correspondence_navi": ("navi", "recall_2cm", True),
    "correspondence_scannet": ("scannet", "recall_10px", True),
    "correspondence_spair": ("spair", "pck_0.1", True),
}


def _load(raw_dir: Path, parent: str, axis: str, *, standardized: bool) -> dict | None:
    stem = AXES[axis][0] + ("_standardized" if standardized else "")
    path = raw_dir / f"{stem}.json"
    if axis.startswith("correspondence"):
        path = raw_dir / "correspondence" / f"{parent}_correspondence_{stem}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def _verdict(cell: dict, higher_is_better: bool) -> str:
    if cell["ci95_lower"] <= 0 <= cell["ci95_upper"]:
        return "unclear"
    return "better" if (cell["ci95_lower"] > 0) == higher_is_better else "worse"


def _format(cell: dict, percent: bool) -> str:
    scale = 100 if percent else 1
    return f"{cell['delta_vs_projected'] * scale:+6.1f} [{cell['ci95_lower'] * scale:+.1f}, {cell['ci95_upper'] * scale:+.1f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare the published spatial drops with channel-standardized reruns.")
    ap.add_argument("--parent", required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    published = json.loads((args.results_dir / f"{args.parent}_e1" / "summary.json").read_text())
    num_layers = published["num_layers"]
    axes, concentration = {}, {}
    print(f"{args.parent}: change from projector to last layer\n{'':24}{'published':>24}{'standardized':>24}  max rerun difference")
    for axis, (_, metric, higher) in AXES.items():
        payload = _load(args.raw_dir, args.parent, axis, standardized=True)
        if payload is None:
            raise FileNotFoundError(f"no standardized {axis} in {args.raw_dir}")
        before = published["axes"][axis]["series"]
        after = _depth_series(payload["cells"], metric, payload["deltas_vs_projected"], higher_is_better=higher, num_layers=num_layers)["series"]
        rerun = _load(args.raw_dir, args.parent, axis, standardized=False)
        rerun_difference = None
        if rerun is not None:
            scores = {(c["stage"], c["layer_index"]): c[metric] for c in rerun["cells"]}
            rerun_difference = round(max(abs(scores[c["stage"], c["layer_index"]] - c["score"]) for c in before), 6)
        axes[axis] = {
            "metric": metric,
            "higher_is_better": higher,
            "published": before,
            "standardized": after,
            "raw_rerun_max_score_difference": rerun_difference,
        }
        if payload.get("channel_concentration"):
            concentration[axis] = payload["channel_concentration"]
        percent = metric != "mean_deg"
        print(f"{axis:24}{_format(before[-1], percent):>24}{_format(after[-1], percent):>24}  {rerun_difference}")

    counts = {
        name: {
            verdict: [sum(_verdict(a[name][k], a["higher_is_better"]) == verdict for a in axes.values()) for k in range(1, 9)]
            for verdict in ("worse", "better")
        }
        for name in ("published", "standardized")
    }
    for name, count in counts.items():
        print(f"{name:>12}, of {len(axes)} tests at each depth: worse {count['worse']} better {count['better']}")

    out = args.results_dir / f"{args.parent}_scaling" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "experiment": "channel_scaling",
        "parent": args.parent,
        "model_id": published["model_id"],
        "revision": published["revision"],
        "num_layers": num_layers,
        "axes": axes,
        "counts_by_depth": counts,
        "channel_concentration": concentration,
    }
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
