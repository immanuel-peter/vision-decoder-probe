#!/usr/bin/env python3
"""Render publication figures for Past the Projector directly from results/ JSONs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

PARENTS = [
    ("muse_glimmer", "Muse Glimmer", "#E69F00"),
    ("nemotron3_omni", "Nemotron 3 Omni", "#CC3366"),
    ("qwen3_8", "Qwen3.8 27B", "#0072B2"),
    ("inkling2_mini", "Inkling 2 Mini", "#009E73"),
    ("gemma4_31b", "Gemma 4 31B", "#7B52AB"),
]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Helvetica Neue", "DejaVu Sans", "Arial"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "text.color": "#111827",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
        }
    )


def load_json(rel: str) -> dict:
    return json.loads((RESULTS / rel).read_text())


def fig_a_two_phase_split(out_dir: Path) -> Path:
    panels = [
        ("recognition_1", "1% Few-Label Recognition", "Δ Top-1 vs Projected (pp)"),
        ("geometry_diode_depth", "DIODE Depth (d1)", "Δ d1 vs Projected (pp)"),
        ("correspondence_spair", "SPair-71k Cross-View (PCK@0.1)", "Δ PCK vs Projected (pp)"),
        ("occlusion_50pct", "Occlusion (50% Kept)", "Δ Top-1 vs Projected (pp)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), sharex=True)
    x_grid = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]

    for ax, (axis_key, title, ylabel) in zip(axes.flat, panels):
        ax.axhline(0.0, color="#6B7280", linestyle="--", linewidth=1.1, zorder=1)
        for slug, label, color in PARENTS:
            data = load_json(f"{slug}_e1/summary.json")["axes"][axis_key]["series"]
            ys = [row["delta_vs_projected"] * 100.0 for row in data]
            ax.plot(
                x_grid,
                ys,
                marker="o",
                markersize=4.5,
                linewidth=2.1,
                color=color,
                label=label,
                zorder=3,
            )
        ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left", pad=8)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["proj", "0.25", "0.50", "0.75", "1.0"])

    for ax in axes[1]:
        ax.set_xlabel("Decoder Relative Depth", fontsize=10)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.965),
    )
    fig.suptitle(
        "Fig. A · Past the Projector: Decoders Sharpen Few-Label Semantics and Discard 3D Geometry",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = out_dir / "fig_a_two_phase_split.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_c_shared_context_e2(out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), sharex=True)
    x_grid = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]

    for ax in (ax1, ax2):
        ax.axhline(0.0, color="#6B7280", linestyle="--", linewidth=1.1, zorder=1)

    for slug, label, color in PARENTS:
        d2 = load_json(f"{slug}_e2/summary.json")["datasets"]
        navi_ab = [r["gain_ab"] * 100.0 for r in d2["navi"]["layers"]]
        spair_ab = [r["gain_ab"] * 100.0 for r in d2["spair"]["layers"]]
        spair_ba = [r["gain_ba"] * 100.0 for r in d2["spair"]["layers"]]

        ax1.plot(x_grid, navi_ab, marker="o", markersize=4.5, linewidth=2.1, color=color, label=label)
        ax2.plot(x_grid, spair_ab, marker="o", markersize=4.2, linewidth=2.0, color=color, label=label)
        ax2.plot(x_grid, spair_ba, linestyle=":", linewidth=1.5, color=color, alpha=0.75)

    ax1.set_title("NAVI · Shared-Context Gain (Order AB)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax1.set_ylabel("gain(k) = corr[1 ctx] − corr[2 ctx] (pp)", fontsize=9.5)
    ax2.set_title("SPair-71k · Order AB (solid) vs Swapped BA (dotted)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax2.set_ylabel("gain(k) (pp)", fontsize=9.5)

    for ax in (ax1, ax2):
        ax.set_xlabel("Decoder Relative Depth", fontsize=10)
        ax.set_xticks([0.125, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0.125", "0.25", "0.50", "0.75", "1.0"])

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.945),
    )
    fig.suptitle(
        "Fig. C · E2 Shared-Context Cross-View: Causal Conditioning Hurts Geometric Matching (Worst in Mamba2)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    out = out_dir / "fig_c_shared_context_e2.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_d_first_token_e3(out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    conds = [("occ_0", 0), ("occ_25", 25), ("occ_50", 50)]
    xs = [0, 25, 50]

    ax2.axhline(0.0, color="#6B7280", linestyle="--", linewidth=1.1, zorder=1)
    for slug, label, color in PARENTS:
        d3 = load_json(f"{slug}_e3/summary.json")["conditions"]
        summed = [d3[k]["summed_logprob_accuracy"] * 100.0 for k, _ in conds]
        proj = [d3[k]["probe_projected_accuracy"] * 100.0 for k, _ in conds]
        gap = [s - p for s, p in zip(summed, proj)]

        ax1.plot(xs, summed, marker="o", markersize=5, linewidth=2.2, color=color, label=label)
        ax1.plot(xs, proj, linestyle="--", linewidth=1.3, color=color, alpha=0.55)
        ax2.plot(xs, gap, marker="o", markersize=5, linewidth=2.2, color=color, label=label)

    ax1.set_title("Zero-Shot Summed Log-Prob (solid) vs Projected Probe (dashed)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax1.set_ylabel("ImageNet-100 Top-1 (%)", fontsize=9.5)
    ax1.set_ylim(0, 100)

    ax2.set_title("Readout Gap vs Projected Probe (acc[summed] − acc[proj])", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax2.set_ylabel("Gap (pp)", fontsize=9.5)
    ax2.set_ylim(-68, 18)
    ax2.annotate(
        "Muse Glimmer +4.5 pp\n(language prior fills in)",
        xy=(49.2, 4.45),
        xytext=(15, 9.5),
        fontsize=8.5,
        fontweight="bold",
        color="#B47B00",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#B47B00", "lw": 1.2},
    )

    for ax in (ax1, ax2):
        ax.set_xlabel("Occluded Image Area", fontsize=10)
        ax.set_xticks(xs)
        ax.set_xticklabels(["0%", "25%", "50%"])

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.945),
    )
    fig.suptitle(
        "Fig. D · E3 First-Token Readout: Huge Zero-Shot Gap Across Parents, Narrowing Under Occlusion",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    out = out_dir / "fig_d_first_token_e3.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_e_kv_pruning_e4(out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    keep_rates = [0.75, 0.50, 0.25, 0.10]

    eranks, kl25s = [], []
    for slug, label, color in PARENTS:
        d4 = load_json(f"{slug}_e4/summary.json")
        uniform = {row["keep_rate"]: row for row in d4["curves"]["uniform"]}
        kls = [uniform[kr]["kl_mean"] for kr in keep_rates]
        ax1.plot(
            [kr * 100 for kr in keep_rates],
            kls,
            marker="o",
            markersize=5,
            linewidth=2.2,
            color=color,
            label=label,
        )
        er = d4["tower_redundancy"]["normalized_effective_rank"]
        kl25 = uniform[0.25]["kl_mean"]
        eranks.append(er)
        kl25s.append(kl25)
        ax2.scatter([er], [kl25], s=85, color=color, edgecolor="#111827", linewidth=0.9, zorder=4)
        dx, dy = (0.008, 0.0) if slug != "gemma4_31b" else (-0.012, -0.35)
        ha = "left" if slug != "gemma4_31b" else "right"
        if slug == "qwen3_8":
            dy = 0.22
        ax2.text(er + dx, kl25 * (1.0 + dy), label, fontsize=8.5, fontweight="bold", ha=ha, va="center", color=color)

    ax1.set_yscale("log")
    ax1.invert_xaxis()
    ax1.set_xticks([75, 50, 25, 10])
    ax1.set_xticklabels(["75%", "50%", "25%", "10%"])
    ax1.set_xlabel("Visual Tokens Kept (Uniform 2D Strided)", fontsize=10)
    ax1.set_ylabel("KL(p_full || p_pruned) [nats, log scale]", fontsize=9.5)
    ax1.set_title("Pruning Tolerance Across Keep Rates", fontsize=11.5, fontweight="bold", loc="left", pad=8)

    ax2.set_yscale("log")
    ax2.set_xlim(0.42, 0.77)
    ax2.set_xlabel("Tower Normalized Effective Rank (erank / N; higher = less redundant)", fontsize=9.5)
    ax2.set_ylabel("KL at 25% Kept [nats, log scale]", fontsize=9.5)
    ax2.set_title("Tower Redundancy Predicts Pruning KL (Spearman ρ = +0.70)", fontsize=11, fontweight="bold", loc="left", pad=8)

    # Trend line in log-KL space
    coef = np.polyfit(eranks, np.log10(kl25s), 1)
    xs_line = np.linspace(0.44, 0.71, 50)
    ax2.plot(xs_line, 10 ** (coef[0] * xs_line + coef[1]), linestyle="--", color="#9CA3AF", linewidth=1.2, zorder=2)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.945),
    )
    fig.suptitle(
        "Fig. E · E4 KV-Cache Visual-Token Pruning: Redundant Towers Survive 75% Pruning; Gemma 4 Collapses",
        fontsize=12.2,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    out = out_dir / "fig_e_kv_pruning_e4.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Past the Projector blog figures from results/.")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    setup_style()
    for fn in (fig_a_two_phase_split, fig_c_shared_context_e2, fig_d_first_token_e3, fig_e_kv_pruning_e4):
        path = fn(args.out)
        print("Wrote", path)


if __name__ == "__main__":
    main()
