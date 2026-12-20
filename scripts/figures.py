#!/usr/bin/env python3
"""Render atomic, minimal-text figures directly from results/ JSONs."""

import argparse
import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

MODEL_STYLE: dict[str, tuple[str, str]] = {
    "muse_glimmer": ("Muse Glimmer", "#E69F00"),
    "qwen4_35b_a3b": ("Qwen4 35B-A3B", "#00A6D6"),
    "qwen3_8": ("Qwen3.8 27B", "#005599"),
    "inkling2_mini": ("Inkling 2 Mini", "#009E73"),
    "gemma4_31b": ("Gemma 4 31B", "#7B52AB"),
    "nemotron3_omni": ("Nemotron 3 Omni", "#F06C9B"),
    "nemotron35_bolt": ("Nemotron 3.5 Bolt", "#D6275B"),
    "nemotron35_super": ("Nemotron 3.5 Super", "#7F1237"),
}

CORE_8 = tuple(MODEL_STYLE)
NEMOTRON_TRIO = ("nemotron3_omni", "nemotron35_bolt", "nemotron35_super")
SMALL_5 = ("muse_glimmer", "nemotron3_omni", "qwen3_8", "inkling2_mini", "gemma4_31b")


@dataclass(frozen=True)
class Series:
    slug: str
    label: str
    color: str
    x: np.ndarray
    y: np.ndarray
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Helvetica Neue", "DejaVu Sans", "Arial"],
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.85,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#E5E7EB",
            "grid.linestyle": "-",
            "grid.linewidth": 0.65,
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "text.color": "#111827",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
        }
    )


@cache
def load_summary(results_dir: Path, parent: str, experiment: str) -> dict:
    path = results_dir / f"{parent}_{experiment}" / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing summary: {path}")
    return json.loads(path.read_text())


def _validate_finite(values: list[float], context: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"non-finite values in {context}")
    return arr


def _validate_ordered_unique(xs: np.ndarray, context: str) -> None:
    if xs.size == 0 or np.any(np.diff(xs) <= 0):
        raise ValueError(f"x values must be strictly increasing in {context}: {xs.tolist()}")


def _validate_intervals(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, context: str) -> None:
    mask = np.isfinite(lo) & np.isfinite(hi)
    if np.any(lo[mask] > hi[mask] + 1e-9):
        raise ValueError(f"inverted CI bounds in {context}")
    if np.any((y[mask] < lo[mask] - 1e-4) | (y[mask] > hi[mask] + 1e-4)):
        raise ValueError(f"point estimate outside CI in {context}")


def e1_series(results_dir: Path, parent: str, axis: str, *, mode: str = "delta") -> Series:
    summary = load_summary(results_dir, parent, "e1")
    rows = summary["axes"][axis]["series"]
    xs = _validate_finite([r["relative_depth"] for r in rows], f"{parent}:{axis}:x")
    _validate_ordered_unique(xs, f"{parent}:{axis}:x")
    label, color = MODEL_STYLE[parent]

    if mode == "delta":
        ys = _validate_finite([r["delta_vs_projected"] * 100.0 for r in rows], f"{parent}:{axis}:delta")
        lo = np.asarray([r.get("ci95_lower", math.nan) * 100.0 if "ci95_lower" in r else math.nan for r in rows], dtype=float)
        hi = np.asarray([r.get("ci95_upper", math.nan) * 100.0 if "ci95_upper" in r else math.nan for r in rows], dtype=float)
        _validate_intervals(ys, lo, hi, f"{parent}:{axis}:delta")
        return Series(parent, label, color, xs, ys, lo, hi)

    if mode == "score":
        ys = _validate_finite([r["score"] * 100.0 for r in rows], f"{parent}:{axis}:score")
        return Series(parent, label, color, xs, ys)

    raise ValueError(f"unknown E1 mode: {mode!r}")


def e2_series(results_dir: Path, parent: str, dataset: str, metric: str) -> Series:
    summary = load_summary(results_dir, parent, "e2")
    rows = summary["datasets"][dataset]["layers"]
    ci_key = {
        "gain_ab": "gain_ab_ci95",
        "gain_ba": "gain_ba_ci95",
        "swap_diff_ab_minus_ba": "swap_diff_ci95",
    }[metric]

    xs = _validate_finite([r["relative_depth"] for r in rows], f"{parent}:e2:{dataset}:x")
    _validate_ordered_unique(xs, f"{parent}:e2:{dataset}:x")
    ys = _validate_finite([r[metric] * 100.0 for r in rows], f"{parent}:e2:{dataset}:{metric}")
    lo = _validate_finite([r[ci_key][0] * 100.0 for r in rows], f"{parent}:e2:{dataset}:{ci_key}:lo")
    hi = _validate_finite([r[ci_key][1] * 100.0 for r in rows], f"{parent}:e2:{dataset}:{ci_key}:hi")
    _validate_intervals(ys, lo, hi, f"{parent}:e2:{dataset}:{metric}")
    label, color = MODEL_STYLE[parent]
    return Series(parent, label, color, xs, ys, lo, hi)


def e3_conditions(results_dir: Path, parent: str, metric: str) -> Series:
    summary = load_summary(results_dir, parent, "e3")
    conditions = summary["conditions"]
    parsed = sorted((int(k.split("_", 1)[1]), k) for k in conditions if k.startswith("occ_"))
    if not parsed:
        raise ValueError(f"no occ_* conditions in {parent} E3 summary")
    ci_key = f"{metric}_ci95"

    xs = _validate_finite([float(occ) for occ, _ in parsed], f"{parent}:e3:x")
    _validate_ordered_unique(xs, f"{parent}:e3:x")
    ys = _validate_finite([conditions[k][metric] * 100.0 for _, k in parsed], f"{parent}:e3:{metric}")
    lo = _validate_finite([conditions[k][ci_key][0] * 100.0 for _, k in parsed], f"{parent}:e3:{ci_key}:lo")
    hi = _validate_finite([conditions[k][ci_key][1] * 100.0 for _, k in parsed], f"{parent}:e3:{ci_key}:hi")
    _validate_intervals(ys, lo, hi, f"{parent}:e3:{metric}")
    label, color = MODEL_STYLE[parent]
    return Series(parent, label, color, xs, ys, lo, hi)


def e4_uniform(results_dir: Path, parent: str) -> tuple[Series, float]:
    summary = load_summary(results_dir, parent, "e4")
    rows = [r for r in summary["curves"]["uniform"] if r["keep_rate"] < 1.0]
    rows.sort(key=lambda r: r["keep_rate"], reverse=True)
    xs = _validate_finite([r["keep_rate"] * 100.0 for r in rows], f"{parent}:e4:keep")
    ys = _validate_finite([r["kl_mean"] for r in rows], f"{parent}:e4:kl")
    lo = _validate_finite([r["kl_ci95"][0] for r in rows], f"{parent}:e4:kl_lo")
    hi = _validate_finite([r["kl_ci95"][1] for r in rows], f"{parent}:e4:kl_hi")
    _validate_intervals(ys, lo, hi, f"{parent}:e4:kl")
    erank = float(summary["tower_redundancy"]["normalized_effective_rank"])
    if not math.isfinite(erank):
        raise ValueError(f"non-finite effective rank for {parent}")
    label, color = MODEL_STYLE[parent]
    return Series(parent, label, color, xs, ys, lo, hi), erank


def _render_depth_plot(
    series_list: list[Series],
    *,
    ylabel: str,
    zero_line: bool,
    has_projected: bool,
    show_ci: bool,
    focus_models: set[str] | None,
    figsize: tuple[float, float],
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    if zero_line:
        ax.axhline(0.0, color="#6B7280", linestyle="--", linewidth=1.0, zorder=1)

    for s in series_list:
        focused = focus_models is None or s.slug in focus_models
        color = s.color if focused else "#D1D5DB"
        alpha = 1.0 if focused else 0.55
        lw = 2.0 if focused else 1.1
        ms = 3.6 if focused else 0.0
        zorder = 3 if focused else 2
        label = s.label if focused else None

        ax.plot(s.x, s.y, marker="o" if ms else None, markersize=ms, linewidth=lw, color=color, alpha=alpha, label=label, zorder=zorder)
        if show_ci and focused and s.lo is not None and s.hi is not None:
            valid = np.isfinite(s.lo) & np.isfinite(s.hi)
            if np.any(valid):
                ax.fill_between(s.x[valid], s.lo[valid], s.hi[valid], color=color, alpha=0.14, linewidth=0, zorder=zorder - 1)

    ax.set_xlabel("Relative depth")
    ax.set_ylabel(ylabel)
    if has_projected:
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["Proj.", "0.25", "0.50", "0.75", "1.0"])
    else:
        ax.set_xticks([0.125, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0.125", "0.25", "0.50", "0.75", "1.0"])

    ncols = min(len([s for s in series_list if focus_models is None or s.slug in focus_models]), 3)
    ax.legend(frameon=False, fontsize=8.2, ncol=max(1, ncols), loc="upper center", bbox_to_anchor=(0.5, 1.18))
    return fig


def _render_occlusion_plot(
    series_list: list[Series],
    *,
    ylabel: str,
    show_ci: bool,
    figsize: tuple[float, float],
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.axhline(0.0, color="#6B7280", linestyle="--", linewidth=1.0, zorder=1)
    xs = series_list[0].x

    for s in series_list:
        if show_ci and s.lo is not None and s.hi is not None:
            yerr = np.vstack([s.y - s.lo, s.hi - s.y])
            ax.errorbar(s.x, s.y, yerr=yerr, fmt="-o", markersize=4.5, linewidth=2.0, capsize=3, color=s.color, label=s.label, zorder=3)
        else:
            ax.plot(s.x, s.y, "-o", markersize=4.5, linewidth=2.0, color=s.color, label=s.label, zorder=3)

    ax.set_xlabel("Occlusion (%)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{int(v)}%" for v in xs])
    ax.legend(frameon=False, fontsize=8.5, ncol=min(len(series_list), 3), loc="upper center", bbox_to_anchor=(0.5, 1.16))
    return fig


def _render_forest_plot(
    series_list: list[Series],
    *,
    xlabel: str,
    figsize: tuple[float, float],
) -> plt.Figure:
    # Sort models by 0% occlusion gap descending so highest readout efficiency sits on top.
    ordered = sorted(series_list, key=lambda s: s.y[0], reverse=True)
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.axvline(0.0, color="#6B7280", linestyle="--", linewidth=1.0, zorder=1)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")

    occ_values = ordered[0].x
    offsets = np.linspace(0.22, -0.22, len(occ_values))
    markers = ("o", "s", "^")
    shades = ("#111827", "#4B5563", "#9CA3AF")

    for row_idx, s in enumerate(ordered):
        y_base = len(ordered) - 1 - row_idx
        for ci_idx, (offset, marker) in enumerate(zip(offsets, markers)):
            y_pos = y_base + offset
            val = s.y[ci_idx]
            lo = s.lo[ci_idx] if s.lo is not None else val
            hi = s.hi[ci_idx] if s.hi is not None else val
            ax.errorbar(
                val,
                y_pos,
                xerr=[[val - lo], [hi - val]],
                fmt=marker,
                markersize=5.0,
                color=s.color,
                ecolor=s.color,
                elinewidth=1.4,
                capsize=2.5,
                alpha=1.0 - 0.18 * ci_idx,
                zorder=3,
            )

    ax.set_yticks(range(len(ordered)))
    ax.set_yticklabels([s.label for s in reversed(ordered)])
    ax.set_xlabel(xlabel)

    legend_handles = [
        plt.Line2D([0], [0], marker=m, color=sh, linestyle="None", markersize=5.2, label=f"{int(v)}% occlusion")
        for v, m, sh in zip(occ_values, markers, shades)
    ]
    ax.legend(handles=legend_handles, frameon=False, fontsize=8.5, ncol=len(occ_values), loc="upper center", bbox_to_anchor=(0.5, 1.10))
    return fig


def _render_pruning_curve(
    items: list[tuple[Series, float]],
    *,
    show_ci: bool,
    figsize: tuple[float, float],
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ticks = items[0][0].x

    for s, _ in items:
        if show_ci and s.lo is not None and s.hi is not None:
            yerr = np.vstack([np.maximum(0.0, s.y - s.lo), np.maximum(0.0, s.hi - s.y)])
            ax.errorbar(s.x, s.y, yerr=yerr, fmt="-o", markersize=4.5, linewidth=2.0, capsize=2.5, color=s.color, label=s.label, zorder=3)
        else:
            ax.plot(s.x, s.y, "-o", markersize=4.5, linewidth=2.0, color=s.color, label=s.label, zorder=3)

    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(round(v))}%" for v in ticks])
    ax.set_xlabel("Tokens kept (%)")
    ax.set_ylabel("KL (nats)")
    ax.legend(frameon=False, fontsize=8.3, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    return fig


def _render_rank_scatter(
    items: list[tuple[Series, float]],
    *,
    keep_rate: float,
    figsize: tuple[float, float],
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    target_pct = keep_rate * 100.0

    for s, erank in items:
        matches = np.where(np.isclose(s.x, target_pct, atol=1e-6))[0]
        if matches.size == 0:
            available = [round(v / 100.0, 4) for v in s.x.tolist()]
            raise ValueError(f"keep_rate={keep_rate} unavailable for {s.slug} (available: {available})")
        idx = int(matches[0])
        kl = float(s.y[idx])
        lo = float(s.lo[idx]) if s.lo is not None else kl
        hi = float(s.hi[idx]) if s.hi is not None else kl
        ax.errorbar(
            erank,
            kl,
            yerr=[[max(0.0, kl - lo)], [max(0.0, hi - kl)]],
            fmt="o",
            markersize=6.5,
            color=s.color,
            ecolor=s.color,
            elinewidth=1.5,
            capsize=3,
            label=s.label,
            zorder=3,
        )

    ax.set_yscale("log")
    ax.set_xlabel("Normalized effective rank")
    ax.set_ylabel("KL (nats)")
    ax.legend(frameon=False, fontsize=8.3, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    return fig


def build_figure(
    name: str,
    *,
    results_dir: Path,
    focus_models: set[str] | None = None,
    force_ci: bool = False,
    keep_rate: float = 0.25,
) -> plt.Figure:
    if name == "e1_recognition_delta":
        return _render_depth_plot(
            [e1_series(results_dir, p, "recognition_1", mode="delta") for p in CORE_8],
            ylabel="Δ Top-1 (pp)",
            zero_line=True,
            has_projected=True,
            show_ci=force_ci,
            focus_models=focus_models,
            figsize=(6.4, 4.6),
        )
    if name == "e1_diode_delta":
        return _render_depth_plot(
            [e1_series(results_dir, p, "geometry_diode_depth", mode="delta") for p in CORE_8],
            ylabel="Δ d1 (pp)",
            zero_line=True,
            has_projected=True,
            show_ci=force_ci,
            focus_models=focus_models,
            figsize=(6.4, 4.6),
        )
    if name == "e1_spair_delta":
        return _render_depth_plot(
            [e1_series(results_dir, p, "correspondence_spair", mode="delta") for p in CORE_8],
            ylabel="Δ PCK@0.1 (pp)",
            zero_line=True,
            has_projected=True,
            show_ci=force_ci,
            focus_models=focus_models,
            figsize=(6.4, 4.6),
        )
    if name == "e1_occlusion_delta":
        return _render_depth_plot(
            [e1_series(results_dir, p, "occlusion_50pct", mode="delta") for p in CORE_8],
            ylabel="Δ Top-1 (pp)",
            zero_line=True,
            has_projected=True,
            show_ci=force_ci,
            focus_models=focus_models,
            figsize=(6.4, 4.6),
        )
    if name == "nemotron_recognition":
        return _render_depth_plot(
            [e1_series(results_dir, p, "recognition_1", mode="score") for p in NEMOTRON_TRIO],
            ylabel="Top-1 (%)",
            zero_line=False,
            has_projected=True,
            show_ci=False,
            focus_models=focus_models,
            figsize=(6.4, 4.2),
        )
    if name == "nemotron_occlusion":
        return _render_depth_plot(
            [e1_series(results_dir, p, "occlusion_50pct", mode="score") for p in NEMOTRON_TRIO],
            ylabel="Top-1 (%)",
            zero_line=False,
            has_projected=True,
            show_ci=False,
            focus_models=focus_models,
            figsize=(6.4, 4.2),
        )
    if name == "nemotron_navi_gain":
        return _render_depth_plot(
            [e2_series(results_dir, p, "navi", "gain_ab") for p in NEMOTRON_TRIO],
            ylabel="Recall@2cm gain (pp)",
            zero_line=True,
            has_projected=False,
            show_ci=True,
            focus_models=focus_models,
            figsize=(6.4, 4.2),
        )
    if name == "nemotron_readout_gap":
        return _render_occlusion_plot(
            [e3_conditions(results_dir, p, "gap_summed_minus_probe_projected") for p in NEMOTRON_TRIO],
            ylabel="Gap vs projected (pp)",
            show_ci=True,
            figsize=(6.4, 4.2),
        )
    if name == "e2_navi_gain":
        return _render_depth_plot(
            [e2_series(results_dir, p, "navi", "gain_ab") for p in CORE_8],
            ylabel="Recall@2cm gain (pp)",
            zero_line=True,
            has_projected=False,
            show_ci=force_ci,
            focus_models=focus_models,
            figsize=(6.4, 4.6),
        )
    if name == "e2_spair_gain":
        return _render_depth_plot(
            [e2_series(results_dir, p, "spair", "gain_ab") for p in CORE_8],
            ylabel="PCK@0.1 gain (pp)",
            zero_line=True,
            has_projected=False,
            show_ci=force_ci,
            focus_models=focus_models,
            figsize=(6.4, 4.6),
        )
    if name == "e2_spair_order":
        return _render_depth_plot(
            [e2_series(results_dir, p, "spair", "swap_diff_ab_minus_ba") for p in CORE_8],
            ylabel="AB − BA (pp)",
            zero_line=True,
            has_projected=False,
            show_ci=force_ci,
            focus_models=focus_models,
            figsize=(6.4, 4.6),
        )
    if name == "e3_readout_gap":
        return _render_forest_plot(
            [e3_conditions(results_dir, p, "gap_summed_minus_probe_projected") for p in CORE_8],
            xlabel="Summed readout − projected probe (pp)",
            figsize=(6.5, 5.4),
        )
    if name == "e3_first_token_gap":
        return _render_forest_plot(
            [e3_conditions(results_dir, p, "gap_first_minus_probe_projected") for p in CORE_8],
            xlabel="First-token readout − projected probe (pp)",
            figsize=(6.5, 5.4),
        )
    if name == "e4_uniform_kl":
        return _render_pruning_curve(
            [e4_uniform(results_dir, p) for p in SMALL_5],
            show_ci=True,
            figsize=(6.4, 4.6),
        )
    if name == "e4_rank_vs_kl":
        return _render_rank_scatter(
            [e4_uniform(results_dir, p) for p in SMALL_5],
            keep_rate=keep_rate,
            figsize=(6.4, 4.6),
        )
    raise KeyError(f"unknown figure: {name!r}")


FIGURES: tuple[str, ...] = (
    "e1_recognition_delta",
    "e1_diode_delta",
    "e1_spair_delta",
    "e1_occlusion_delta",
    "nemotron_recognition",
    "nemotron_occlusion",
    "nemotron_navi_gain",
    "nemotron_readout_gap",
    "e2_navi_gain",
    "e2_spair_gain",
    "e2_spair_order",
    "e3_readout_gap",
    "e3_first_token_gap",
    "e4_uniform_kl",
    "e4_rank_vs_kl",
)


def save_figure(fig: plt.Figure, out_dir: Path, name: str, fmt: str) -> list[Path]:
    exts = ("svg", "png") if fmt == "both" else (fmt,)
    paths: list[Path] = []
    for ext in exts:
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Render atomic figures from results/ JSONs.")
    parser.add_argument("--list", action="store_true", help="list available figure names")
    parser.add_argument("--fig", choices=FIGURES, default=None, help="render a single figure")
    parser.add_argument("--all", action="store_true", help="render all figures")
    parser.add_argument("--models", nargs="+", choices=sorted(MODEL_STYLE), default=None, help="highlight subset of models")
    parser.add_argument("--ci", action="store_true", help="draw 95%% CI bands on multi-model depth plots")
    parser.add_argument("--keep-rate", type=float, default=0.25, help="keep rate for e4_rank_vs_kl")
    parser.add_argument("--format", choices=("svg", "png", "both"), default="both")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()

    if args.list:
        for name in FIGURES:
            print(name)
        return

    targets = [args.fig] if args.fig else list(FIGURES) if args.all else list(FIGURES)
    focus = set(args.models) if args.models else None

    args.out.mkdir(parents=True, exist_ok=True)
    setup_style()
    for name in targets:
        fig = build_figure(
            name,
            results_dir=args.results,
            focus_models=focus,
            force_ci=args.ci,
            keep_rate=args.keep_rate,
        )
        for path in save_figure(fig, args.out, name, args.format):
            print("Wrote", path)


if __name__ == "__main__":
    main()
