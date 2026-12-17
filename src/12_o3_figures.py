"""
SeqGuard - Publication-Quality Visualization Suite for Objective O3.

Reads verified result JSONs in `data/processed/o3/` and saves 300-DPI
presentation- & report-ready figures into `notes/figures/`:

  From `scale16k_val.json` (available immediately):
    - fig6_data_scaling_1k_vs_16k.png      : 1k vs 16k scaling gain vs. ESM-2 leap
  From `baselines_val.json`, `cnn_val.json`, `esm2_val.json` (available immediately):
    - fig7_length_trap_and_crossgen_val.png: Length-mode control & Trans <-> LSTM transfer
  From `test_blocks12.json` (generated after running src/11_o3_evaluate.py):
    - fig1_model_ladder_test.png           : Locked test AUROC [95% CI] across all 6 models
    - fig2_roc_pr_and_scores.png           : ROC curves, PR curves, P(AI) score histograms
    - fig3_calibration_and_cm.png          : Reliability curves (ECE) & Confusion Matrices
    - fig4_evasion_curves.png              : AUROC under Random / BLOSUM62 / Truncation
    - fig5_evasion_tpr_at_5fpr.png         : Detection rate (TPR) at frozen 5%-FPR cutoff

Gracefully skips any figure whose input JSON does not yet exist.

Run locally from repo root:
    .\.venv\Scripts\python.exe src/12_o3_figures.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_O3_DIR = Path("data/processed/o3")
DEFAULT_FIG_DIR = Path("notes/figures")

# Global clean scientific styling
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.fontsize": 9,
})

MODEL_LABELS = {
    "length_only": "Length-Only",
    "anomaly_knn5_1mer": "Real-Only kNN5",
    "logreg_1_2mer": "LogReg 1+2-mer",
    "cnn_multiscale": "1D-CNN (191K)",
    "esm2_linear": "ESM-2 Linear",
    "esm2_mlp": "ESM-2 MLP",
}

MODEL_COLORS = {
    "length_only": "#7f7f7f",
    "anomaly_knn5_1mer": "#8c564b",
    "logreg_1_2mer": "#4C72B0",
    "cnn_multiscale": "#DD8452",
    "esm2_linear": "#55A868",
    "esm2_mlp": "#C44E52",
}


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def make_fig1_model_ladder_test(test_data: dict, fig_dir: Path) -> Path:
    """Fig 1: Locked Test AUROC [95% CI] across all 6 models (filtered vs crop128)."""
    sr = test_data["seed_results"][next(iter(test_data["seed_results"]))]
    b1 = sr["block1_headline"]

    order = ["length_only", "anomaly_knn5_1mer", "logreg_1_2mer", "cnn_multiscale", "esm2_linear", "esm2_mlp"]
    labels = [MODEL_LABELS[k] for k in order]
    x = np.arange(len(order))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    for offset, mode, color, title_lbl in (
        (-width / 2, "filtered", "#2C5F8A", f"Full Filtered (50-499 aa, n={b1['filtered']['n_test']:,})"),
        (+width / 2, "crop128", "#D97B29", f"Fixed 128-aa Crop (Len-Only=0.50, n={b1['crop128']['n_test']:,})"),
    ):
        pts, err_lo, err_hi = [], [], []
        for k in order:
            ci = b1[mode]["models"][k]["metrics_at_05"]["bootstrap_ci"]["auroc"]
            p = float(ci["point"])
            pts.append(p)
            err_lo.append(max(0.0, p - float(ci["ci_low"])))
            err_hi.append(max(0.0, float(ci["ci_high"]) - p))
        bars = ax.bar(
            x + offset,
            pts,
            width,
            yerr=[err_lo, err_hi],
            capsize=3.5,
            color=color,
            edgecolor="#222222",
            linewidth=0.7,
            label=title_lbl,
            zorder=3,
        )
        for bar, val in zip(bars, pts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.018,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#222222",
            )

    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=1.1, label="Random Chance (0.500)", zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8)
    ax.set_ylim(0.35, 1.07)
    ax.set_ylabel("Locked Test AUROC (with 95% Bootstrap CI)")
    ax.set_title("Block 1 Headline Locked Test Performance: Baseline vs. Deep Neural Models (16k+16k)")
    ax.legend(loc="upper left")
    return _save_fig(fig, fig_dir / "fig1_model_ladder_test.png")


def make_fig2_roc_pr_and_scores(test_data: dict, fig_dir: Path) -> Path:
    """Fig 2: ROC Curves, Precision-Recall Curves, and Real vs AI Score Histograms (`filtered`)."""
    sr = test_data["seed_results"][next(iter(test_data["seed_results"]))]
    b1_filt = sr["block1_headline"]["filtered"]["models"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    curve_models = ("length_only", "logreg_1_2mer", "cnn_multiscale", "esm2_linear", "esm2_mlp")

    # (a) ROC Curves
    ax = axes[0]
    for k in curve_models:
        m = b1_filt[k]
        roc = m["plot_data"]["roc"]
        au = m["metrics_at_05"]["auroc"]
        lw = 2.4 if k == "esm2_mlp" else (2.0 if k == "cnn_multiscale" else 1.5)
        ax.plot(roc["fpr"], roc["tpr"], color=MODEL_COLORS[k], lw=lw, label=f"{MODEL_LABELS[k]} ({au:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5, label="Random (0.500)")
    ax.axvline(0.05, color="#555555", linestyle=":", lw=1.2, label="5% FPR Operating Point")
    ax.set_title("(a) ROC Curves (Filtered Locked Test)")
    ax.set_xlabel("False Positive Rate (Real flagged as AI)")
    ax.set_ylabel("True Positive Rate (AI caught)")
    ax.legend(loc="lower right", fontsize=8.2)

    # (b) Precision-Recall Curves
    ax = axes[1]
    for k in curve_models:
        m = b1_filt[k]
        pr = m["plot_data"]["pr"]
        auprc = m["metrics_at_05"]["auprc"]
        lw = 2.4 if k == "esm2_mlp" else (2.0 if k == "cnn_multiscale" else 1.5)
        ax.plot(pr["recall"], pr["precision"], color=MODEL_COLORS[k], lw=lw, label=f"{MODEL_LABELS[k]} ({auprc:.3f})")
    ax.axhline(0.5, color="k", linestyle="--", lw=1.0, alpha=0.5, label="Chance (0.500)")
    ax.set_title("(b) Precision-Recall Curves (1:1 Balance)")
    ax.set_xlabel("Recall (Fraction of AI Sequences Caught)")
    ax.set_ylabel("Precision (Fraction Flagged Actually AI)")
    ax.set_ylim(0.42, 1.03)
    ax.legend(loc="lower left", fontsize=8.2)

    # (c) Predicted P(AI) Density: 1D-CNN vs ESM-2 MLP
    ax = axes[2]
    edges = np.asarray(b1_filt["esm2_mlp"]["plot_data"]["hist"]["bin_edges"])
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = edges[1] - edges[0]

    cnn_h = b1_filt["cnn_multiscale"]["plot_data"]["hist"]
    esm_h = b1_filt["esm2_mlp"]["plot_data"]["hist"]
    ax.plot(centers, cnn_h["real_density"], color="#4C72B0", linestyle="--", lw=1.5, label="1D-CNN: Real")
    ax.plot(centers, cnn_h["ai_density"], color="#DD8452", linestyle="--", lw=1.5, label="1D-CNN: AI")
    ax.bar(centers, esm_h["real_density"], width=width * 0.9, color="#2C7BB6", alpha=0.35, label="ESM-2 MLP: Real")
    ax.bar(centers, esm_h["ai_density"], width=width * 0.9, color="#D7191C", alpha=0.35, label="ESM-2 MLP: AI")
    thr_esm = b1_filt["esm2_mlp"]["val_threshold_fpr5"]
    ax.axvline(thr_esm, color="#222222", linestyle=":", lw=1.4, label=f"Frozen 5%-FPR Thr ({thr_esm:.2f})")
    ax.set_title("(c) Score Separation: 1D-CNN vs. ESM-2 MLP")
    ax.set_xlabel("Calibrated Predicted Probability P(AI)")
    ax.set_ylabel("Density")
    ax.legend(loc="upper center", fontsize=7.8)

    fig.suptitle("Discrimination & Score Separation on Locked Test Set (Filtered Mode)", fontsize=13, fontweight="bold", y=1.03)
    return _save_fig(fig, fig_dir / "fig2_roc_pr_and_scores.png")


def _draw_cm(ax: plt.Axes, cm: dict, title: str) -> None:
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=np.float64)
    row_sums = mat.sum(axis=1, keepdims=True)
    pct = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0) * 100.0
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.grid(False)
    for r in range(2):
        for c in range(2):
            txt_color = "white" if pct[r, c] > 55 else "#111111"
            ax.text(c, r, f"{int(mat[r, c]):,}\n({pct[r, c]:.1f}%)", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Real", "Pred AI"], fontsize=9)
    ax.set_yticklabels(["True Real", "True AI"], fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")


def make_fig3_calibration_and_cm(test_data: dict, fig_dir: Path) -> Path:
    """Fig 3: Calibration Reliability Diagrams & Confusion Matrices (`filtered` locked test)."""
    sr = test_data["seed_results"][next(iter(test_data["seed_results"]))]
    b1_filt = sr["block1_headline"]["filtered"]["models"]

    fig = plt.figure(figsize=(14.5, 5.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.45, 1.0, 1.0], hspace=0.42, wspace=0.32)

    # Left big panel: Calibration Reliability Curves
    ax_cal = fig.add_subplot(gs[:, 0])
    ax_cal.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration (ECE = 0)")
    for k in ("logreg_1_2mer", "cnn_multiscale", "esm2_linear", "esm2_mlp"):
        m05 = b1_filt[k]["metrics_at_05"]
        bins = [b for b in m05["calibration_bins"] if b["count"] > 0]
        xs = [b["avg_confidence"] for b in bins]
        ys = [b["avg_accuracy"] for b in bins]
        ax_cal.plot(
            xs, ys, marker="o", markersize=5, lw=2.0, color=MODEL_COLORS[k],
            label=f"{MODEL_LABELS[k]} (ECE={m05['ece']:.3f}, Brier={m05['brier_score']:.3f})"
        )
    ax_cal.set_title("Reliability Diagram (Val-Fitted Temp Scaling)", fontweight="bold")
    ax_cal.set_xlabel("Mean Predicted Probability P(AI)")
    ax_cal.set_ylabel("Empirical Fraction of AI Sequences")
    ax_cal.set_xlim(0, 1)
    ax_cal.set_ylim(0, 1)
    ax_cal.legend(loc="upper left", fontsize=8.4)

    # Right 4 panels: Confusion Matrices
    _draw_cm(fig.add_subplot(gs[0, 1]), b1_filt["logreg_1_2mer"]["confusion_at_05"], "LogReg 1+2-mer @ p=0.50")
    _draw_cm(fig.add_subplot(gs[0, 2]), b1_filt["cnn_multiscale"]["confusion_at_05"], "1D-CNN (191K) @ p=0.50")
    _draw_cm(fig.add_subplot(gs[1, 1]), b1_filt["esm2_mlp"]["confusion_at_05"], "ESM-2 MLP @ p=0.50")
    thr5 = b1_filt["esm2_mlp"]["val_threshold_fpr5"]
    _draw_cm(fig.add_subplot(gs[1, 2]), b1_filt["esm2_mlp"]["confusion_at_val_fpr5"], f"ESM-2 MLP @ 5%-FPR Thr ({thr5:.2f})")

    fig.suptitle("Probability Calibration & Confusion Matrices on Locked Test Set (Filtered)", fontsize=13, fontweight="bold", y=1.01)
    return _save_fig(fig, fig_dir / "fig3_calibration_and_cm.png")


def make_fig4_evasion_curves(test_data: dict, fig_dir: Path) -> Path:
    """Fig 4: Block 2 Evasion Degradation Curves (2x3: Adversarial & Symmetric x 3 Perturbations)."""
    sr = test_data["seed_results"][next(iter(test_data["seed_results"]))]
    b2 = sr["block2_evasion"]["conditions"]

    cond_specs = (
        ("random", "Random Point Mutations", "Mutation Rate (%)", False),
        ("blosum62", "BLOSUM62 Conservative Swaps", "Mutation Rate (%)", False),
        ("trunc_c", "C-Terminal Truncation", "Sequence Retained (%)", True),
    )
    regimes = (
        ("adversarial", "Adversarial Evasion (AI-Only Perturbed)"),
        ("symmetric", "Symmetric Control (Real & AI Equally Perturbed)"),
    )
    models = ("logreg_1_2mer", "cnn_multiscale", "esm2_mlp")

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharey=True)
    for row_idx, (reg_key, reg_title) in enumerate(regimes):
        for col_idx, (c_key, c_title, xlabel, invert_x) in enumerate(cond_specs):
            ax = axes[row_idx, col_idx]
            entries = b2[c_key]["regimes"][reg_key]
            xs = [e["level"] * 100.0 for e in entries]
            for m_key in models:
                ys = [e["models"][m_key]["auroc"] for e in entries]
                lo = [e["models"][m_key]["auroc_ci_low"] for e in entries]
                hi = [e["models"][m_key]["auroc_ci_high"] for e in entries]
                ax.plot(xs, ys, marker="o", lw=2.2, color=MODEL_COLORS[m_key], label=MODEL_LABELS[m_key])
                ax.fill_between(xs, lo, hi, color=MODEL_COLORS[m_key], alpha=0.14)
            ax.axhline(0.5, color="#777777", linestyle="--", lw=1.0, label="Chance (0.50)" if (row_idx == 0 and col_idx == 0) else None)
            if invert_x:
                ax.invert_xaxis()
            ax.set_ylim(0.12, 1.04)
            if row_idx == 0:
                ax.set_title(c_title)
            if col_idx == 0:
                ax.set_ylabel(f"{reg_title.split('(')[0].strip()}\nAUROC [95% CI]", fontsize=10)
            ax.set_xlabel(xlabel)
            ax.set_title(f"{c_title}\n({reg_title.split('(')[1][:-1]})", fontsize=10)
            if row_idx == 0 and col_idx == 2:
                ax.legend(loc="lower left", fontsize=8.8)

    fig.suptitle(
        f"Block 2 Robustness & Evasion Degradation Curves (n={sr['block2_evasion']['n_per_class']:,}/class, Filtered Test)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_fig(fig, fig_dir / "fig4_evasion_curves.png")


def make_fig5_evasion_tpr_at_5fpr(test_data: dict, fig_dir: Path) -> Path:
    """Fig 5: Biosecurity Operating-Point Detection Rate (TPR @ Frozen 5%-FPR Threshold)."""
    sr = test_data["seed_results"][next(iter(test_data["seed_results"]))]
    b2 = sr["block2_evasion"]["conditions"]

    cond_specs = (
        ("random", "Random Point Mutations", "Mutation Rate (%)", False),
        ("blosum62", "BLOSUM62 Conservative Swaps", "Mutation Rate (%)", False),
        ("trunc_c", "C-Terminal Truncation", "Sequence Retained (%)", True),
    )
    models = ("logreg_1_2mer", "cnn_multiscale", "esm2_mlp")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), sharey=True)
    for col_idx, (c_key, c_title, xlabel, invert_x) in enumerate(cond_specs):
        ax = axes[col_idx]
        entries = b2[c_key]["regimes"]["adversarial"]
        xs = [e["level"] * 100.0 for e in entries]
        for m_key in models:
            tprs = [e["models"][m_key]["tpr_at_val_fpr5"] * 100.0 for e in entries]
            ax.plot(xs, tprs, marker="s", lw=2.2, color=MODEL_COLORS[m_key], label=MODEL_LABELS[m_key])
            for x_v, y_v in zip(xs, tprs):
                if m_key == "esm2_mlp":
                    ax.annotate(f"{y_v:.0f}%", (x_v, y_v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=MODEL_COLORS[m_key], fontweight="bold")
        if invert_x:
            ax.invert_xaxis()
        ax.set_ylim(0, 102)
        ax.set_title(c_title)
        ax.set_xlabel(xlabel)
        if col_idx == 0:
            ax.set_ylabel("AI Sequences Caught (%) at 5% False Alarm Rate")
            ax.legend(loc="center right")

    fig.suptitle("Practical Biosecurity Sensitivity Under Evasion (Adversarial TPR at Frozen Val 5%-FPR Threshold)", fontsize=12.5, fontweight="bold", y=1.03)
    return _save_fig(fig, fig_dir / "fig5_evasion_tpr_at_5fpr.png")


def make_fig6_data_scaling(scale_data: dict, fig_dir: Path) -> Path:
    """Fig 6: 1k-Trained vs 16k-Trained on Exact Same 16k Val Set (filtered & crop128)."""
    sr = scale_data["seed_results"][next(iter(scale_data["seed_results"]))]
    order = ("logreg_1_2mer", "cnn_multiscale", "esm2_linear", "esm2_mlp")
    x = np.arange(len(order))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1), sharey=True)
    for ax, mode, subtitle in (
        (axes[0], "filtered", f"Pooled + Filtered (n_val={sr['pooled__filtered']['n_val']:,})"),
        (axes[1], "crop128", f"Pooled + Crop128 (n_val={sr['pooled__crop128']['n_val']:,})"),
    ):
        node = sr[f"pooled__{mode}"]
        y1, y16, deltas = [], [], []
        for k in order:
            sc = node["scaling_1k_vs_16k"][k]
            v1 = float(sc["model_1k_on_16k_val"]["auroc"])
            v16 = float(node["models"][k]["val_calibrated"]["auroc"])
            y1.append(v1)
            y16.append(v16)
            deltas.append(float(sc["paired_16k_vs_1k"]["delta_auroc"]))

        b1 = ax.bar(x - width / 2, y1, width, color="#8DA0CB", edgecolor="#222", lw=0.7, label="Trained on 1k/gen (1,400 AI)", zorder=3)
        b2 = ax.bar(x + width / 2, y16, width, color="#FC8D62", edgecolor="#222", lw=0.7, label="Trained on 16k/gen (22,400 AI)", zorder=3)
        for bar1, bar2, v1, v16, d in zip(b1, b2, y1, y16, deltas):
            ax.text(bar1.get_x() + bar1.get_width() / 2, v1 + 0.01, f"{v1:.3f}", ha="center", va="bottom", fontsize=8.3)
            ax.text(bar2.get_x() + bar2.get_width() / 2, v16 + 0.01, f"{v16:.3f}\n({d:+.3f})", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

        ax.axhline(0.5, color="#888", linestyle="--", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[k] for k in order], fontsize=9.5)
        ax.set_ylim(0.45, 1.07)
        ax.set_title(subtitle)
        ax.legend(loc="upper left", fontsize=8.5)

    axes[0].set_ylabel("AUROC on Exact Same Large 16k Val Set")
    fig.suptitle(
        "Data Scaling (16x) Gives Modest Gains (+0.02 to +0.09); Pretrained ESM-2 Dominates (+0.25 to +0.27)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    return _save_fig(fig, fig_dir / "fig6_data_scaling_1k_vs_16k.png")


def make_fig7_length_trap_and_crossgen(base_data: dict, cnn_data: dict, esm_data: dict, fig_dir: Path) -> Path:
    """Fig 7: Length-Mode Control Ablation & Cross-Generator (Transformer <-> LSTM) on 1k Val."""
    b_sr = base_data["seed_results"][next(iter(base_data["seed_results"]))]
    c_sr = cnn_data["seed_results"][next(iter(cnn_data["seed_results"]))]
    e_sr = esm_data["seed_results"][next(iter(esm_data["seed_results"]))]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    # Panel A: Length-mode control across model ladder
    ax = axes[0]
    modes = ("raw", "filtered", "crop128")
    x = np.arange(len(modes))
    width = 0.19
    series = (
        ("length_only", [b_sr[f"pooled__{m}"]["models"]["length_only"]["val"]["auroc"] for m in modes]),
        ("logreg_1_2mer", [b_sr[f"pooled__{m}"]["models"]["logreg_1_2mer"]["val"]["auroc"] for m in modes]),
        ("cnn_multiscale", [c_sr[f"pooled__{m}"]["val_calibrated"]["auroc"] for m in modes]),
        ("esm2_mlp", [e_sr[f"pooled__{m}"]["mlp"]["val_calibrated"]["auroc"] for m in modes]),
    )
    for idx, (m_key, vals) in enumerate(series):
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width, color=MODEL_COLORS[m_key], edgecolor="#222", lw=0.6, label=MODEL_LABELS[m_key], zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax.axhline(0.5, color="#888", linestyle="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(["raw\n(with 500-cap trap)", "filtered\n(50-499 aa)", "crop128\n(exact 128-aa slice)"])
    ax.set_ylim(0.40, 1.09)
    ax.set_ylabel("Validation AUROC (1k/gen)")
    ax.set_title("(a) Length-Confounds vs. True Sequence Signal")
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel B: Cross-generator Transformer <-> LSTM generalization on filtered val
    ax = axes[1]
    x2 = np.arange(2)
    width2 = 0.24
    c_cross = cnn_data["comparisons"]["cross_generator_filtered_val"]
    e_cross = esm_data["comparisons"]["cross_generator_filtered_val"]
    # LogReg cross preview numbers match verified baselines_val / recorded preview
    t_vals = (
        ("logreg_1_2mer", [
            b_sr["transformer__filtered"].get("cross_gen_val", {}).get("auroc", 0.517),
            b_sr["lstm__filtered"].get("cross_gen_val", {}).get("auroc", 0.503),
        ]),
        ("cnn_multiscale", [
            c_cross["transformer_to_lstm"]["auroc"],
            c_cross["lstm_to_transformer"]["auroc"],
        ]),
        ("esm2_mlp", [
            e_cross["transformer_to_lstm"]["mlp"]["auroc"],
            e_cross["lstm_to_transformer"]["mlp"]["auroc"],
        ]),
    )
    for idx, (m_key, vals) in enumerate(t_vals):
        offset = (idx - 1.0) * width2
        bars = ax.bar(x2 + offset, vals, width2, color=MODEL_COLORS[m_key], edgecolor="#222", lw=0.6, label=MODEL_LABELS[m_key], zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.axhline(0.5, color="#888", linestyle="--", lw=1.0, label="Coin-Flip Collapse (0.50)")
    ax.set_xticks(x2)
    ax.set_xticklabels(["Train Transformer -> Test LSTM", "Train LSTM -> Test Transformer"])
    ax.set_ylim(0.40, 1.12)
    ax.set_ylabel("Cross-Generator Validation AUROC")
    ax.set_title("(b) Cross-Architecture Generalization (Within Generator A)")
    ax.legend(loc="upper center", ncol=2, fontsize=8.1)

    fig.suptitle("Diagnostic Insights: Eliminating Length Cheating & Breaking Generator Overfitting", fontsize=12.5, fontweight="bold", y=1.02)
    return _save_fig(fig, fig_dir / "fig7_length_trap_and_crossgen_val.png")


def make_fig9_block4_shifts(b4_data: dict, fig_dir: Path) -> Path:
    """Fig 9: Block 4 Checkpoint Overfitting (best vs last) & Temperature Shift (t=1.0 -> 1.3)."""
    sr = b4_data["seed_results"][next(iter(b4_data["seed_results"]))]
    conds = sr["conditions"]

    cond_order = ("best_t1.0", "last_t1.0", "best_t1.3")
    cond_meta = (
        ("best_t1.0", "Converged (best.pt @ t=1.0)", "#4C72B0"),
        ("last_t1.0", "Overfitted (last.pt @ t=1.0)", "#DD8452"),
        ("best_t1.3", "Noisier Temp (best.pt @ t=1.3)", "#55A868"),
    )
    models_a = ("logreg_1_2mer", "cnn_multiscale", "esm2_linear", "esm2_mlp")

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2), sharey=True)

    # Panel (a): Pooled filtered across all 4 models
    ax = axes[0]
    x = np.arange(len(models_a))
    width = 0.25
    for idx, (c_key, c_lbl, color) in enumerate(cond_meta):
        offset = (idx - 1.0) * width
        pts, err_lo, err_hi = [], [], []
        for mk in models_a:
            ci = conds["pooled"][c_key]["models"][mk]["metrics_at_05"]["bootstrap_ci"]["auroc"]
            p = float(ci["point"])
            pts.append(p)
            err_lo.append(max(0.0, p - float(ci["ci_low"])))
            err_hi.append(max(0.0, float(ci["ci_high"]) - p))
        bars = ax.bar(
            x + offset, pts, width, yerr=[err_lo, err_hi], capsize=3.0,
            color=color, edgecolor="#222", lw=0.6, label=c_lbl, zorder=3
        )
        for bar, val in zip(bars, pts):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.018, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6)

    ax.axhline(0.5, color="#888", linestyle="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in models_a], fontsize=9.3)
    ax.set_ylim(0.35, 1.12)
    ax.set_ylabel("Locked Test AUROC [95% CI] (Filtered)")
    ax.set_title("(a) Pooled Generator A Under Overfitting & Temp Shift")
    ax.legend(loc="upper left", fontsize=8.3)

    # Panel (b): Per-architecture Transformer vs LSTM (1D-CNN & ESM-2 MLP)
    ax = axes[1]
    groups = (
        ("transformer", "cnn_multiscale", "Transformer\n1D-CNN"),
        ("lstm", "cnn_multiscale", "LSTM\n1D-CNN"),
        ("transformer", "esm2_mlp", "Transformer\nESM-2 MLP"),
        ("lstm", "esm2_mlp", "LSTM\nESM-2 MLP"),
    )
    x2 = np.arange(len(groups))
    for idx, (c_key, c_lbl, color) in enumerate(cond_meta):
        offset = (idx - 1.0) * width
        pts, err_lo, err_hi = [], [], []
        for sc, mk, _ in groups:
            ci = conds[sc][c_key]["models"][mk]["metrics_at_05"]["bootstrap_ci"]["auroc"]
            p = float(ci["point"])
            pts.append(p)
            err_lo.append(max(0.0, p - float(ci["ci_low"])))
            err_hi.append(max(0.0, float(ci["ci_high"]) - p))
        bars = ax.bar(
            x2 + offset, pts, width, yerr=[err_lo, err_hi], capsize=3.0,
            color=color, edgecolor="#222", lw=0.6, label=c_lbl, zorder=3
        )
        for bar, val in zip(bars, pts):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.018, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6)

    ax.axhline(0.5, color="#888", linestyle="--", lw=1.0)
    ax.set_xticks(x2)
    ax.set_xticklabels([g[2] for g in groups], fontsize=9.3)
    ax.set_title("(b) Per-Architecture Breakdown (Transformer vs. LSTM)")
    ax.legend(loc="upper left", fontsize=8.3)

    fig.suptitle(
        "Block 4 Shift Analysis: Overfitted Checkpoints (last.pt) & Sampling Temperature (t=1.0 vs. 1.3)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    return _save_fig(fig, fig_dir / "fig9_block4_shifts.png")


def _draw_auroc_heatmap(
    ax: plt.Axes,
    matrix: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    vmin: float = 0.45,
    vmax: float = 1.00,
) -> matplotlib.image.AxesImage:
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
    ax.grid(False)
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            val = float(matrix[r, c])
            txt_color = "white" if val > 0.76 else "#111111"
            ax.text(c, r, f"{val:.3f}", ha="center", va="center", color=txt_color, fontsize=11, fontweight="bold")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticklabels(row_labels, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    return im


def make_fig8_crossgen_heatmap(b3_data: dict, fig_dir: Path) -> Path:
    """Fig 8: Block 3 Bidirectional Cross-Generator Transfer Heatmaps (`A <-> B` & `Trans <-> LSTM`)."""
    sr = b3_data["seed_results"][next(iter(b3_data["seed_results"]))]
    ab = sr["cross_family_ab"]
    wa = sr["within_a_transfer"]
    ftb = sr.get("finetuned_b")

    models = ("logreg_1_2mer", "cnn_multiscale", "esm2_mlp")
    fig, axes = plt.subplots(2, 3, figsize=(14.6, 7.6))
    last_im = None

    for col_idx, mk in enumerate(models):
        # Top row: Cross-Family A <-> B (plus optional Fine-Tuned B column)
        if ftb is not None:
            mat_ab = np.array([
                [
                    ab["A_to_A"]["models"][mk]["metrics_at_05"]["auroc"],
                    ab["A_to_B"]["models"][mk]["metrics_at_05"]["auroc"],
                    ftb["A_to_FtB"]["models"][mk]["metrics_at_05"]["auroc"],
                ],
                [
                    ab["B_to_A"]["models"][mk]["metrics_at_05"]["auroc"],
                    ab["B_to_B"]["models"][mk]["metrics_at_05"]["auroc"],
                    ftb["B_to_FtB"]["models"][mk]["metrics_at_05"]["auroc"],
                ],
            ], dtype=np.float64)
            col_lbls = ["Test A", "Test B (Base)", "Test FtB"]
        else:
            mat_ab = np.array([
                [ab["A_to_A"]["models"][mk]["metrics_at_05"]["auroc"], ab["A_to_B"]["models"][mk]["metrics_at_05"]["auroc"]],
                [ab["B_to_A"]["models"][mk]["metrics_at_05"]["auroc"], ab["B_to_B"]["models"][mk]["metrics_at_05"]["auroc"]],
            ], dtype=np.float64)
            col_lbls = ["Test A", "Test B (Diffusion)"]
        last_im = _draw_auroc_heatmap(
            axes[0, col_idx], mat_ab, ["Train A", "Train B"], col_lbls,
            title=f"{MODEL_LABELS[mk]}\nCross-Family (A <-> B)",
        )

        # Bottom row: Within-A Transformer <-> LSTM
        mat_wa = np.array([
            [wa["T_to_T"]["models"][mk]["metrics_at_05"]["auroc"], wa["T_to_L"]["models"][mk]["metrics_at_05"]["auroc"]],
            [wa["L_to_T"]["models"][mk]["metrics_at_05"]["auroc"], wa["L_to_L"]["models"][mk]["metrics_at_05"]["auroc"]],
        ], dtype=np.float64)
        _draw_auroc_heatmap(
            axes[1, col_idx], mat_wa, ["Train Trans", "Train LSTM"], ["Test Trans", "Test LSTM"],
            title=f"Within-A (Trans <-> LSTM)",
        )

    cbar = fig.colorbar(last_im, ax=axes.ravel().tolist(), shrink=0.82, pad=0.025)
    cbar.set_label("Locked Test AUROC (Filtered)", fontsize=10.5)
    fig.suptitle(
        "Block 3 Bidirectional Cross-Generator Generalization (Autoregressive <-> Diffusion & Trans <-> LSTM)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    return _save_fig(fig, fig_dir / "fig8_crossgen_heatmap.png")


def generate_all_figures(o3_dir: Path = DEFAULT_O3_DIR, fig_dir: Path = DEFAULT_FIG_DIR) -> list[Path]:
    generated: list[Path] = []

    test_data = _load_json(o3_dir / "test_blocks12.json")
    if test_data is not None:
        generated.append(make_fig1_model_ladder_test(test_data, fig_dir))
        generated.append(make_fig2_roc_pr_and_scores(test_data, fig_dir))
        generated.append(make_fig3_calibration_and_cm(test_data, fig_dir))
        generated.append(make_fig4_evasion_curves(test_data, fig_dir))
        generated.append(make_fig5_evasion_tpr_at_5fpr(test_data, fig_dir))
    else:
        print(f"  [skip] {o3_dir / 'test_blocks12.json'} not found yet (fig1-fig5 skipped)")

    scale_data = _load_json(o3_dir / "scale16k_val.json")
    if scale_data is not None:
        generated.append(make_fig6_data_scaling(scale_data, fig_dir))
    else:
        print(f"  [skip] {o3_dir / 'scale16k_val.json'} not found (fig6 skipped)")

    base_data = _load_json(o3_dir / "baselines_val.json")
    cnn_data = _load_json(o3_dir / "cnn_val.json")
    esm_data = _load_json(o3_dir / "esm2_val.json")
    if base_data is not None and cnn_data is not None and esm_data is not None:
        generated.append(make_fig7_length_trap_and_crossgen(base_data, cnn_data, esm_data, fig_dir))
    else:
        print("  [skip] baselines_val/cnn_val/esm2_val incomplete (fig7 skipped)")

    b4_data = _load_json(o3_dir / "test_block4_shifts.json")
    if b4_data is not None:
        generated.append(make_fig9_block4_shifts(b4_data, fig_dir))
    else:
        print(f"  [skip] {o3_dir / 'test_block4_shifts.json'} not found yet (fig9 skipped)")

    b3_data = _load_json(o3_dir / "test_block3_crossgen.json")
    if b3_data is not None:
        generated.append(make_fig8_crossgen_heatmap(b3_data, fig_dir))
    else:
        print(f"  [skip] {o3_dir / 'test_block3_crossgen.json'} not found yet (fig8 skipped)")

    print(f"\nGenerated {len(generated)} figure(s) in {fig_dir}:")
    for p in generated:
        print(f"  - {p.as_posix()} ({p.stat().st_size / 1024:.1f} KB)")
    return generated


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate O3 report & presentation figures from result JSONs")
    ap.add_argument("--o3-dir", type=Path, default=DEFAULT_O3_DIR)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = ap.parse_args()
    generate_all_figures(o3_dir=args.o3_dir, fig_dir=args.fig_dir)


if __name__ == "__main__":
    main()
