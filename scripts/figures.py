#!/usr/bin/env python3
"""Render publication figures (Figs. A-E) for Past the Projector directly from results/ JSONs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

CORE_8 = [
    ("muse_glimmer", "Muse Glimmer", "#E69F00"),
    ("qwen4_35b_a3b", "Qwen4 35B-A3B", "#00A6D6"),
    ("qwen3_8", "Qwen3.8 27B", "#005599"),
    ("inkling2_mini", "Inkling 2 Mini", "#009E73"),
    ("gemma4_31b", "Gemma 4 31B", "#7B52AB"),
    ("nemotron3_omni", "Nemotron 3 Omni (31B)", "#F06C9B"),
    ("nemotron35_bolt", "Nemotron 3.5 Bolt (74B)", "#D6275B"),
    ("nemotron35_super", "Nemotron 3.5 Super (120B)", "#7F1237"),
]

NEMOTRON_TRIO = [
    ("nemotron3_omni", "Nemotron 3 Omni (31B)", "#F06C9B"),
    ("nemotron35_bolt", "Nemotron 3.5 Bolt (74B)", "#D6275B"),
    ("nemotron35_super", "Nemotron 3.5 Super (120B)", "#7F1237"),
]

SMALL_5 = [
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
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0), sharex=True)
    x_grid = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]

    for ax, (axis_key, title, ylabel) in zip(axes.flat, panels):
        ax.axhline(0.0, color="#6B7280", linestyle="--", linewidth=1.1, zorder=1)
        for slug, label, color in CORE_8:
            data = load_json(f"{slug}_e1/summary.json")["axes"][axis_key]["series"]
            ys = [row["delta_vs_projected"] * 100.0 for row in data]
            ax.plot(
                x_grid,
                ys,
                marker="o",
                markersize=4.0,
                linewidth=2.0,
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
        ncol=4,
        frameon=False,
        fontsize=9.0,
        bbox_to_anchor=(0.5, 0.962),
    )
    fig.suptitle(
        "Fig. A · Past the Projector (8 Core Parents): Decoders Sharpen Few-Label Semantics and Discard 3D Geometry",
        fontsize=12.6,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out = out_dir / "fig_a_two_phase_split.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_b_nemotron_trio(out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6))
    x_e1 = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
    x_e2 = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
    xs_e3 = [0, 25, 50]

    ax_rec, ax_occ, ax_e2, ax_e3 = axes.flat

    for slug, label, color in NEMOTRON_TRIO:
        e1 = load_json(f"{slug}_e1/summary.json")["axes"]
        rec1 = [r["score"] * 100.0 for r in e1["recognition_1"]["series"]]
        occ50 = [r["score"] * 100.0 for r in e1["occlusion_50pct"]["series"]]
        ax_rec.plot(x_e1, rec1, marker="o", markersize=4.8, linewidth=2.3, color=color, label=label)
        ax_occ.plot(x_e1, occ50, marker="o", markersize=4.8, linewidth=2.3, color=color, label=label)

        e2 = load_json(f"{slug}_e2/summary.json")["datasets"]["navi"]["layers"]
        navi_ab = [r["gain_ab"] * 100.0 for r in e2]
        ax_e2.plot(x_e2, navi_ab, marker="o", markersize=4.8, linewidth=2.3, color=color, label=label)

        e3 = load_json(f"{slug}_e3/summary.json")["conditions"]
        conds = ["occ_0", "occ_25", "occ_50"]
        summed = [e3[c]["summed_logprob_accuracy"] * 100.0 for c in conds]
        proj = [e3[c]["probe_projected_accuracy"] * 100.0 for c in conds]
        ax_e3.plot(xs_e3, summed, marker="o", markersize=5.0, linewidth=2.3, color=color, label=label)
        ax_e3.plot(xs_e3, proj, linestyle="--", linewidth=1.4, color=color, alpha=0.55)

    ax_rec.set_title("E1 · 1% Few-Label Recognition", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax_rec.set_ylabel("ImageNet-100 Top-1 (%)", fontsize=9.5)
    ax_rec.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_rec.set_xticklabels(["proj", "0.25", "0.50", "0.75", "1.0"])
    ax_rec.set_xlabel("Decoder Relative Depth", fontsize=9.5)

    ax_occ.set_title("E1 · Occlusion (50% Kept) Recovery", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax_occ.set_ylabel("ImageNet-100 Top-1 (%)", fontsize=9.5)
    ax_occ.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_occ.set_xticklabels(["proj", "0.25", "0.50", "0.75", "1.0"])
    ax_occ.set_xlabel("Decoder Relative Depth", fontsize=9.5)

    ax_e2.axhline(0.0, color="#6B7280", linestyle="--", linewidth=1.1, zorder=1)
    ax_e2.set_title("E2 · NAVI Shared-Context Gain (Mamba2 Drift Fix)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax_e2.set_ylabel("gain(k) = corr[1 ctx] − corr[2 ctx] (pp)", fontsize=9.5)
    ax_e2.set_xticks([0.125, 0.25, 0.5, 0.75, 1.0])
    ax_e2.set_xticklabels(["0.125", "0.25", "0.50", "0.75", "1.0"])
    ax_e2.set_xlabel("Decoder Relative Depth", fontsize=9.5)

    ax_e3.set_title("E3 · Zero-Shot Readout (solid) vs Projected Probe (dashed)", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    ax_e3.set_ylabel("ImageNet-100 Top-1 (%)", fontsize=9.5)
    ax_e3.set_ylim(0, 100)
    ax_e3.set_xticks(xs_e3)
    ax_e3.set_xticklabels(["0%", "25%", "50%"])
    ax_e3.set_xlabel("Occluded Image Area", fontsize=9.5)

    handles, labels = ax_rec.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=10.0,
        bbox_to_anchor=(0.5, 0.962),
    )
    fig.suptitle(
        "Fig. B · One Tower Family (C-RADIOv4-H), Three Decoders: Scaling Improves Semantics, E2 Stability, and Readout",
        fontsize=12.4,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = out_dir / "fig_b_nemotron_trio.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_c_shared_context_e2(out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), sharex=True)
    x_grid = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]

    for ax in (ax1, ax2):
        ax.axhline(0.0, color="#6B7280", linestyle="--", linewidth=1.1, zorder=1)

    for slug, label, color in CORE_8:
        d2 = load_json(f"{slug}_e2/summary.json")["datasets"]
        navi_ab = [r["gain_ab"] * 100.0 for r in d2["navi"]["layers"]]
        spair_ab = [r["gain_ab"] * 100.0 for r in d2["spair"]["layers"]]
        spair_ba = [r["gain_ba"] * 100.0 for r in d2["spair"]["layers"]]

        ax1.plot(x_grid, navi_ab, marker="o", markersize=4.0, linewidth=2.0, color=color, label=label)
        ax2.plot(x_grid, spair_ab, marker="o", markersize=3.8, linewidth=1.9, color=color, label=label)
        ax2.plot(x_grid, spair_ba, linestyle=":", linewidth=1.3, color=color, alpha=0.65)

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
        ncol=4,
        frameon=False,
        fontsize=8.8,
        bbox_to_anchor=(0.5, 0.945),
    )
    fig.suptitle(
        "Fig. C · E2 Shared-Context Cross-View (8 Core Parents): Causal Conditioning Hurts Geometric Matching",
        fontsize=12.4,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    out = out_dir / "fig_c_shared_context_e2.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_d_first_token_e3(out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7))
    conds = [("occ_0", 0), ("occ_25", 25), ("occ_50", 50)]
    xs = [0, 25, 50]

    ax2.axhline(0.0, color="#6B7280", linestyle="--", linewidth=1.1, zorder=1)
    for slug, label, color in CORE_8:
        d3 = load_json(f"{slug}_e3/summary.json")["conditions"]
        summed = [d3[k]["summed_logprob_accuracy"] * 100.0 for k, _ in conds]
        proj = [d3[k]["probe_projected_accuracy"] * 100.0 for k, _ in conds]
        gap = [s - p for s, p in zip(summed, proj)]

        ax1.plot(xs, summed, marker="o", markersize=4.6, linewidth=2.1, color=color, label=label)
        ax1.plot(xs, proj, linestyle="--", linewidth=1.2, color=color, alpha=0.45)
        ax2.plot(xs, gap, marker="o", markersize=4.6, linewidth=2.1, color=color, label=label)

    ax1.set_title("Zero-Shot Summed Log-Prob (solid) vs Projected Probe (dashed)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax1.set_ylabel("ImageNet-100 Top-1 (%)", fontsize=9.5)
    ax1.set_ylim(0, 100)

    ax2.set_title("Readout Gap vs Projected Probe (acc[summed] − acc[proj])", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax2.set_ylabel("Gap (pp)", fontsize=9.5)
    ax2.set_ylim(-68, 22)
    ax2.annotate(
        "Super +14.3 pp · Bolt +10.6 pp · Muse +4.5 pp\n(language prior beats projected probe)",
        xy=(49.2, 14.3),
        xytext=(5, 13.5),
        fontsize=8.2,
        fontweight="bold",
        color="#7F1237",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#7F1237", "lw": 1.1},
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
        ncol=4,
        frameon=False,
        fontsize=8.8,
        bbox_to_anchor=(0.5, 0.945),
    )
    fig.suptitle(
        "Fig. D · E3 First-Token Readout (8 Core Parents): Large Clean Gap, Language Prior Fills In Under Occlusion",
        fontsize=12.2,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    out = out_dir / "fig_d_first_token_e3.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_e_kv_pruning_e4(out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    keep_rates = [0.75, 0.50, 0.25, 0.10]

    eranks, kl25s = [], []
    for slug, label, color in SMALL_5:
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
    parser = argparse.ArgumentParser(description="Generate Past the Projector blog figures (Figs. A-E) from results/.")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    setup_style()
    for fn in (
        fig_a_two_phase_split,
        fig_b_nemotron_trio,
        fig_c_shared_context_e2,
        fig_d_first_token_e3,
        fig_e_kv_pruning_e4,
    ):
        path = fn(args.out)
        print("Wrote", path)


if __name__ == "__main__":
    main()
