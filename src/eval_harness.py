"""
SeqGuard - shared multi-seed evaluation harness (O2 & O3).

Both Track O2 (memorisation / membership-inference auditing) and Track O3
(provenance detection) evaluate binary predictions with probabilities across
one or more random seeds, report uncertainty intervals and statistical tests,
and log results in one uniform schema for Stage 3 compilation.

Public API
----------
  seed_everything(seed)
  sigmoid(logits)
  compute_calibration(y_true, y_prob, n_bins=10)
  fit_temperature_scaling(val_logits, val_y)
  apply_temperature_scaling(logits, temperature)
  find_threshold_at_fpr(y_true, y_prob, target_fpr=0.05)
  compute_binary_metrics(y_true, y_prob, threshold=0.5, target_fpr=0.05, n_bins=10)
  bootstrap_ci(y_true, y_prob, metric_names=..., n_boot=1000, ci=0.95, seed=0, ...)
  compare_models_paired(y_true, prob_a, prob_b, threshold_a=0.5, threshold_b=0.5, ...)
  aggregate_seeds(seed_results, metrics=None)
  save_eval_record(out_path, experiment, track, metadata, seed_results, summary, ...)
  format_markdown_table(rows, columns)

Run directly to execute the self-test suite:
    python src/eval_harness.py
"""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import optimize, stats
from sklearn import metrics as sk_metrics


DEFAULT_BOOTSTRAP_METRICS = (
    "auroc",
    "auprc",
    "accuracy",
    "f1",
    "ece",
    "brier_score",
)


def seed_everything(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch (if installed)."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except (ImportError, OSError):
        # OSError handles environments (e.g., Windows Application Control) where
        # local torch DLLs cannot load; Colab/Linux seeds PyTorch normally.
        pass


def _to_1d_arrays(y_true, y_prob):
    """Validate and convert binary targets and predicted probabilities to 1-D arrays."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"y_true shape {yt.shape} != y_prob shape {yp.shape}")
    if len(yt) == 0:
        raise ValueError("inputs must be non-empty")
    if not np.all((yt == 0) | (yt == 1)):
        raise ValueError("y_true must contain only binary labels 0 and 1")
    if np.any(np.isnan(yp)):
        raise ValueError("y_prob contains NaN values")
    yp = np.clip(yp, 0.0, 1.0)
    return yt, yp


def sigmoid(logits) -> np.ndarray:
    """Numerically stable element-wise sigmoid over scalar or array logits."""
    x = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def compute_calibration(y_true, y_prob, n_bins: int = 10) -> dict:
    """Compute Brier score, ECE, MCE, and reliability-diagram bin statistics.

    Uses equal-width confidence bins in [0, 1].
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    yt, yp = _to_1d_arrays(y_true, y_prob)
    n = len(yt)
    brier = float(np.mean((yp - yt) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == 0:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp > lo) & (yp <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(yp[mask].mean())
            avg_acc = float(yt[mask].mean())
            gap = abs(avg_acc - avg_conf)
            ece += (cnt / n) * gap
            if gap > mce:
                mce = gap
        else:
            avg_conf = None
            avg_acc = None
        bins.append({
            "bin_lower": lo,
            "bin_upper": hi,
            "count": cnt,
            "avg_confidence": avg_conf,
            "avg_accuracy": avg_acc,
        })

    return {
        "brier_score": brier,
        "ece": float(ece),
        "mce": float(mce),
        "bins": bins,
    }


def fit_temperature_scaling(val_logits, val_y) -> float:
    """Fit scalar temperature T > 0 minimizing binary NLL on validation logits."""
    logits = np.asarray(val_logits, dtype=np.float64).ravel()
    yt = np.asarray(val_y, dtype=np.float64).ravel()
    if logits.shape != yt.shape or len(yt) == 0:
        raise ValueError("val_logits and val_y must be non-empty arrays of identical shape")
    if not np.all((yt == 0.0) | (yt == 1.0)):
        raise ValueError("val_y must be binary (0/1)")

    eps = 1e-12

    def nll(temp: float) -> float:
        p = np.clip(sigmoid(logits / temp), eps, 1.0 - eps)
        return float(-np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))

    res = optimize.minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded")
    return float(res.x)


def apply_temperature_scaling(logits, temperature: float) -> np.ndarray:
    """Convert raw logits to calibrated probabilities using scalar temperature T."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    return sigmoid(np.asarray(logits, dtype=np.float64) / float(temperature))


def find_threshold_at_fpr(y_true, y_prob, target_fpr: float = 0.05) -> float:
    """Return lowest probability threshold keeping empirical FPR <= target_fpr.

    Intended to be fit on validation data only, then applied unchanged to test
    and evasion curves.
    """
    if not (0.0 <= target_fpr <= 1.0):
        raise ValueError(f"target_fpr must be in [0, 1], got {target_fpr}")
    yt, yp = _to_1d_arrays(y_true, y_prob)
    neg_scores = yp[yt == 0]
    if len(neg_scores) == 0:
        raise ValueError("cannot choose threshold at target FPR with zero negative samples")

    # Candidate thresholds: unique predicted scores descending + safe upper bound.
    candidates = np.unique(yp)[::-1]
    chosen = float(neg_scores.max()) + 1e-9
    for thr in candidates:
        fpr = float((neg_scores >= thr).mean())
        if fpr <= target_fpr + 1e-12:
            chosen = float(thr)
        else:
            break
    return min(max(chosen, 0.0), 1.0 + 1e-9)


def _tpr_at_target_fpr(yt: np.ndarray, yp: np.ndarray, target_fpr: float) -> float | None:
    """Highest TPR achievable on these scores with empirical FPR <= target_fpr."""
    if (yt == 0).sum() == 0 or (yt == 1).sum() == 0:
        return None
    fpr_arr, tpr_arr, _ = sk_metrics.roc_curve(yt, yp)
    valid = fpr_arr <= target_fpr + 1e-12
    return float(tpr_arr[valid].max()) if np.any(valid) else 0.0


def compute_binary_metrics(
    y_true,
    y_prob,
    threshold: float = 0.5,
    target_fpr: float = 0.05,
    n_bins: int = 10,
) -> dict:
    """Compute discrimination, random-baseline, and calibration metrics.

    Works identically for O3 provenance detection (0=real, 1=AI) and O2
    membership-inference attacks (0=non-member, 1=member).
    """
    yt, yp = _to_1d_arrays(y_true, y_prob)
    n = int(len(yt))
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    prevalence = float(n_pos / n)
    both_classes = (n_pos > 0) and (n_neg > 0)

    if both_classes:
        auroc = float(sk_metrics.roc_auc_score(yt, yp))
        auprc = float(sk_metrics.average_precision_score(yt, yp))
        tpr_at_fpr = _tpr_at_target_fpr(yt, yp, target_fpr)
    else:
        auroc = None
        auprc = None
        tpr_at_fpr = None

    y_pred = (yp >= threshold).astype(np.int64)
    accuracy = float(sk_metrics.accuracy_score(yt, y_pred))

    if both_classes:
        tn, fp, fn, tp = sk_metrics.confusion_matrix(yt, y_pred, labels=[0, 1]).ravel()
        tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        tnr = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        balanced_acc = 0.5 * (tpr + tnr)
        precision = float(sk_metrics.precision_score(yt, y_pred, zero_division=0))
        recall = float(sk_metrics.recall_score(yt, y_pred, zero_division=0))
        f1 = float(sk_metrics.f1_score(yt, y_pred, zero_division=0))
    else:
        fpr = float((yp[yt == 0] >= threshold).mean()) if n_neg > 0 else None
        balanced_acc = accuracy
        precision = float(sk_metrics.precision_score(yt, y_pred, zero_division=0))
        recall = float(sk_metrics.recall_score(yt, y_pred, zero_division=0))
        f1 = float(sk_metrics.f1_score(yt, y_pred, zero_division=0))

    cal = compute_calibration(yt, yp, n_bins=n_bins)

    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": prevalence,
        "auroc": auroc,
        "auprc": auprc,
        "random_auroc": 0.5,
        "random_auprc": prevalence,
        "threshold": float(threshold),
        "accuracy": accuracy,
        "balanced_accuracy": float(balanced_acc),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "target_fpr": float(target_fpr),
        "tpr_at_target_fpr": tpr_at_fpr,
        "brier_score": cal["brier_score"],
        "ece": cal["ece"],
        "mce": cal["mce"],
        "calibration_bins": cal["bins"],
    }


def _fast_auroc(yt: np.ndarray, yp: np.ndarray) -> float:
    """Exact Mann-Whitney U equivalence to sklearn roc_auc_score, ~20x faster."""
    n_pos = int((yt == 1).sum())
    n_neg = int(len(yt) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires both positive and negative examples")
    ranks = stats.rankdata(yp, method="average")
    rank_sum = float(ranks[yt == 1].sum())
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fast_binary_subset(
    yt: np.ndarray,
    yp: np.ndarray,
    metric_names: tuple[str, ...],
    threshold: float,
    target_fpr: float,
) -> dict:
    """Compute only requested metrics quickly inside bootstrap replicates."""
    out = {}
    need_pred = any(
        m in metric_names for m in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "fpr")
    )
    if need_pred:
        pred = yp >= threshold
        pos = yt == 1
        neg = ~pos
        tp = int(np.sum(pred & pos))
        fp = int(np.sum(pred & neg))
        fn = int(np.sum((~pred) & pos))
        tn = int(np.sum((~pred) & neg))
        n = len(yt)
        if "accuracy" in metric_names:
            out["accuracy"] = float((tp + tn) / n)
        if "precision" in metric_names:
            out["precision"] = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        if "recall" in metric_names:
            out["recall"] = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        if "f1" in metric_names:
            denom = 2 * tp + fp + fn
            out["f1"] = float((2 * tp) / denom) if denom > 0 else 0.0
        if "fpr" in metric_names:
            out["fpr"] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        if "balanced_accuracy" in metric_names:
            tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            tnr = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            out["balanced_accuracy"] = 0.5 * (tpr + tnr)

    if "auroc" in metric_names:
        out["auroc"] = _fast_auroc(yt, yp)
    if "brier_score" in metric_names:
        out["brier_score"] = float(np.mean((yp - yt) ** 2))
    if "ece" in metric_names or "mce" in metric_names:
        cal = compute_calibration(yt, yp, n_bins=10)
        if "ece" in metric_names:
            out["ece"] = cal["ece"]
        if "mce" in metric_names:
            out["mce"] = cal["mce"]
    if "auprc" in metric_names:
        out["auprc"] = float(sk_metrics.average_precision_score(yt, yp))
    if "tpr_at_target_fpr" in metric_names:
        out["tpr_at_target_fpr"] = _tpr_at_target_fpr(yt, yp, target_fpr)
    return out


def bootstrap_ci(
    y_true,
    y_prob,
    metric_names=DEFAULT_BOOTSTRAP_METRICS,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
    threshold: float = 0.5,
    target_fpr: float = 0.05,
) -> dict:
    """Compute stratified bootstrap confidence intervals for binary metrics.

    Positives and negatives are resampled separately so every bootstrap replicate
    preserves exact class counts and never collapses to a single class.
    """
    if n_boot < 10:
        raise ValueError(f"n_boot must be >= 10, got {n_boot}")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}")

    yt, yp = _to_1d_arrays(y_true, y_prob)
    pos_idx = np.flatnonzero(yt == 1)
    neg_idx = np.flatnonzero(yt == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("stratified bootstrap requires both positive and negative examples")

    point_metrics = compute_binary_metrics(
        yt, yp, threshold=threshold, target_fpr=target_fpr
    )
    metric_names = tuple(metric_names)
    for name in metric_names:
        if name not in point_metrics:
            raise KeyError(f"unknown metric {name!r}")

    rng = np.random.default_rng(int(seed))
    samples = {name: [] for name in metric_names}
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    for _ in range(n_boot):
        draw_pos = pos_idx[rng.integers(0, n_pos, size=n_pos)]
        draw_neg = neg_idx[rng.integers(0, n_neg, size=n_neg)]
        idx = np.concatenate([draw_pos, draw_neg])
        m = _fast_binary_subset(
            yt[idx], yp[idx], metric_names=metric_names, threshold=threshold, target_fpr=target_fpr
        )
        for name in metric_names:
            val = m[name]
            if val is not None:
                samples[name].append(val)

    alpha = (1.0 - ci) / 2.0
    out = {}
    for name in metric_names:
        arr = np.asarray(samples[name], dtype=np.float64)
        out[name] = {
            "point": point_metrics[name],
            "ci_low": float(np.quantile(arr, alpha)) if len(arr) else None,
            "ci_high": float(np.quantile(arr, 1.0 - alpha)) if len(arr) else None,
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "ci_level": float(ci),
            "n_boot": int(n_boot),
        }
    return out


def compare_models_paired(
    y_true,
    prob_a,
    prob_b,
    threshold_a: float = 0.5,
    threshold_b: float = 0.5,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Paired statistical comparison of Model B vs Model A on the same test set.

    Computes:
      1. Paired stratified bootstrap CI and two-sided p-value for delta_auroc
         (AUROC_B - AUROC_A), testing H0: delta_auroc == 0.
      2. Exact McNemar binomial test on discordant binary predictions (n01, n10).
    """
    yt, pa = _to_1d_arrays(y_true, prob_a)
    _, pb = _to_1d_arrays(y_true, prob_b)

    pos_idx = np.flatnonzero(yt == 1)
    neg_idx = np.flatnonzero(yt == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("compare_models_paired requires both positive and negative samples")

    auroc_a = _fast_auroc(yt, pa)
    auroc_b = _fast_auroc(yt, pb)
    delta_auroc = auroc_b - auroc_a

    rng = np.random.default_rng(int(seed))
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw_pos = pos_idx[rng.integers(0, n_pos, size=n_pos)]
        draw_neg = neg_idx[rng.integers(0, n_neg, size=n_neg)]
        idx = np.concatenate([draw_pos, draw_neg])
        deltas[b] = _fast_auroc(yt[idx], pb[idx]) - _fast_auroc(yt[idx], pa[idx])

    ci_low = float(np.quantile(deltas, 0.025))
    ci_high = float(np.quantile(deltas, 0.975))

    # Shift bootstrap distribution to the null (mean 0) for two-sided p-value,
    # with +1 smoothing so p is never reported as an exact 0.0.
    centered = deltas - deltas.mean()
    if abs(delta_auroc) <= 1e-12:
        auroc_p = 1.0
    else:
        auroc_p = float((np.sum(np.abs(centered) >= abs(delta_auroc)) + 1) / (n_boot + 1))

    # Exact McNemar test on paired correctness.
    corr_a = (pa >= threshold_a).astype(np.int64) == yt
    corr_b = (pb >= threshold_b).astype(np.int64) == yt
    acc_a = float(corr_a.mean())
    acc_b = float(corr_b.mean())
    n01 = int(np.sum((~corr_a) & corr_b))  # A wrong, B right
    n10 = int(np.sum(corr_a & (~corr_b)))  # A right, B wrong
    n_disc = n01 + n10
    if n_disc == 0:
        mcnemar_p = 1.0
    else:
        mcnemar_p = float(stats.binomtest(min(n01, n10), n=n_disc, p=0.5, alternative="two-sided").pvalue)

    return {
        "auroc_a": auroc_a,
        "auroc_b": auroc_b,
        "delta_auroc": float(delta_auroc),
        "delta_auroc_ci_low": ci_low,
        "delta_auroc_ci_high": ci_high,
        "auroc_p_value": auroc_p,
        "acc_a": acc_a,
        "acc_b": acc_b,
        "delta_acc": float(acc_b - acc_a),
        "n01_b_better": n01,
        "n10_a_better": n10,
        "mcnemar_p_value": mcnemar_p,
        "n_boot": int(n_boot),
    }


def aggregate_seeds(seed_results: dict, metrics: list[str] | None = None) -> dict:
    """Aggregate metric dictionaries keyed by seed (works for 1 seed or 3+ seeds).

    If only 1 seed is supplied, sets `single_seed_caveat=True`, `std=0.0`, and
    preserves any attached `bootstrap_ci` block for uncertainty reporting.
    """
    if not seed_results:
        raise ValueError("seed_results must be a non-empty mapping of {seed: metrics_dict}")

    seeds = sorted(seed_results.keys(), key=lambda x: str(x))
    n_seeds = len(seeds)
    first = seed_results[seeds[0]]

    if metrics is None:
        metrics = [
            k for k, v in first.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]

    summary_metrics = {}
    for name in metrics:
        vals = [
            seed_results[s][name]
            for s in seeds
            if name in seed_results[s] and seed_results[s][name] is not None
        ]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        mean_val = float(arr.mean())
        std_val = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        sem_val = float(std_val / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        summary_metrics[name] = {
            "mean": mean_val,
            "std": std_val,
            "sem": sem_val,
            "min": float(arr.min()),
            "max": float(arr.max()),
            "n_values": int(len(arr)),
        }

    out = {
        "seeds": [str(s) for s in seeds],
        "n_seeds": n_seeds,
        "single_seed_caveat": n_seeds < 2,
        "metrics": summary_metrics,
    }
    if n_seeds == 1 and "bootstrap_ci" in first:
        out["bootstrap_ci"] = first["bootstrap_ci"]
    return out


def _json_safe(obj):
    """Recursively convert NumPy/Path objects into plain JSON-serializable types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def save_eval_record(
    out_path,
    experiment: str,
    track: str,
    metadata: dict,
    seed_results: dict,
    summary: dict,
    comparisons: dict | None = None,
) -> Path:
    """Write a standardized UTF-8 LF evaluation JSON record."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0",
        "experiment": experiment,
        "track": track,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata,
        "seed_results": seed_results,
        "summary": summary,
        "comparisons": comparisons or {},
    }
    text = json.dumps(_json_safe(payload), indent=2) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return path


def format_markdown_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    """Render a list of row dicts into a GitHub-flavored Markdown table.

    `columns` is a sequence of (key, header_label) pairs.
    """
    if not columns:
        raise ValueError("columns must be non-empty")
    headers = [label for _, label in columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = []
        for key, _ in columns:
            val = row.get(key, "")
            if isinstance(val, float):
                cells.append(f"{val:.4f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --- self-test -------------------------------------------------------------

def _run_self_tests() -> None:
    print("running eval_harness self-tests...\n")

    # 1. Determinism
    seed_everything(42)
    a1 = np.random.rand(5)
    seed_everything(42)
    a2 = np.random.rand(5)
    assert np.allclose(a1, a2), "seed_everything failed determinism check"
    print("  [ok] seed_everything determinism")

    # 2. Binary metrics on perfect and balanced synthetic cases
    yt = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    yp_perfect = np.array([0.05, 0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.95])
    m_perf = compute_binary_metrics(yt, yp_perfect)
    assert m_perf["auroc"] == 1.0 and m_perf["accuracy"] == 1.0
    assert m_perf["random_auroc"] == 0.5 and m_perf["random_auprc"] == 0.5
    assert m_perf["tpr_at_target_fpr"] == 1.0
    # Verify _fast_auroc matches sklearn on continuous and tied scores
    yt_ties = np.array([0, 0, 0, 1, 1, 1])
    yp_ties = np.array([0.2, 0.5, 0.5, 0.5, 0.8, 0.9])
    assert abs(_fast_auroc(yt_ties, yp_ties) - sk_metrics.roc_auc_score(yt_ties, yp_ties)) < 1e-12
    print(f"  [ok] perfect synthetic metrics (AUROC={m_perf['auroc']:.3f}, ECE={m_perf['ece']:.3f})")

    # 3. Overconfident logits -> temperature scaling improves ECE & Brier
    rng = np.random.default_rng(7)
    n_cal = 600
    y_cal = np.array([0] * (n_cal // 2) + [1] * (n_cal // 2))
    # True underlying signal is mild, multiplied by 4.0 to simulate overconfidence
    signal = np.where(y_cal == 1, 1.0, -1.0) + rng.normal(0.0, 1.2, size=n_cal)
    overconf_logits = 4.0 * signal
    p_raw = sigmoid(overconf_logits)
    temp = fit_temperature_scaling(overconf_logits, y_cal)
    p_cal = apply_temperature_scaling(overconf_logits, temp)
    cal_raw = compute_calibration(y_cal, p_raw)
    cal_post = compute_calibration(y_cal, p_cal)
    assert temp > 1.5, f"expected T > 1.5 for overconfident logits, got {temp}"
    assert cal_post["ece"] < cal_raw["ece"], "temperature scaling did not reduce ECE"
    assert cal_post["brier_score"] < cal_raw["brier_score"], "temperature scaling did not reduce Brier"
    print(f"  [ok] temperature scaling T={temp:.2f} (ECE {cal_raw['ece']:.4f} -> {cal_post['ece']:.4f})")

    # 4. find_threshold_at_fpr
    thr_5 = find_threshold_at_fpr(y_cal, p_cal, target_fpr=0.05)
    emp_fpr = float((p_cal[y_cal == 0] >= thr_5).mean())
    assert emp_fpr <= 0.05 + 1e-12, f"empirical FPR {emp_fpr} exceeded 0.05"
    print(f"  [ok] find_threshold_at_fpr thr={thr_5:.4f}, emp_FPR={emp_fpr:.4f}")

    # 5. Stratified bootstrap CI brackets point estimate and shrinks with larger N
    sub_idx = np.r_[np.arange(100), np.arange(n_cal // 2, n_cal // 2 + 100)]
    ci_small = bootstrap_ci(y_cal[sub_idx], p_cal[sub_idx], metric_names=("auroc", "accuracy"), n_boot=300, seed=0)
    ci_large = bootstrap_ci(y_cal, p_cal, metric_names=("auroc", "accuracy"), n_boot=300, seed=0)
    assert ci_small["auroc"]["ci_low"] <= ci_small["auroc"]["point"] <= ci_small["auroc"]["ci_high"]
    w_small = ci_small["auroc"]["ci_high"] - ci_small["auroc"]["ci_low"]
    w_large = ci_large["auroc"]["ci_high"] - ci_large["auroc"]["ci_low"]
    assert w_large < w_small, "bootstrap CI did not tighten as N tripled"
    print(f"  [ok] bootstrap_ci (N=200 width={w_small:.4f} -> N=600 width={w_large:.4f})")

    # 6. Paired comparison: real improvement vs identical models
    p_weak = sigmoid(0.4 * signal + rng.normal(0.0, 1.5, size=n_cal))
    cmp_diff = compare_models_paired(y_cal, p_weak, p_cal, n_boot=500, seed=0)
    assert cmp_diff["delta_auroc"] > 0.05 and cmp_diff["auroc_p_value"] < 0.01
    assert cmp_diff["mcnemar_p_value"] < 0.01
    cmp_same = compare_models_paired(y_cal, p_cal, p_cal, n_boot=200, seed=0)
    assert cmp_same["delta_auroc"] == 0.0 and cmp_same["auroc_p_value"] == 1.0
    assert cmp_same["mcnemar_p_value"] == 1.0
    print(f"  [ok] compare_models_paired (delta_AUROC={cmp_diff['delta_auroc']:+.3f}, p={cmp_diff['auroc_p_value']:.4f})")

    # 7. Seed aggregation: 1-seed and 3-seed modes
    m0 = compute_binary_metrics(y_cal, p_cal)
    m0["bootstrap_ci"] = ci_large
    agg1 = aggregate_seeds({0: m0}, metrics=["auroc", "accuracy", "ece"])
    assert agg1["n_seeds"] == 1 and agg1["single_seed_caveat"] is True
    assert agg1["metrics"]["auroc"]["std"] == 0.0 and "bootstrap_ci" in agg1

    m1 = compute_binary_metrics(y_cal, np.clip(p_cal + 0.01, 0, 1))
    m2 = compute_binary_metrics(y_cal, np.clip(p_cal - 0.01, 0, 1))
    agg3 = aggregate_seeds({0: m0, 1: m1, 2: m2}, metrics=["auroc", "accuracy", "ece"])
    assert agg3["n_seeds"] == 3 and agg3["single_seed_caveat"] is False
    print(f"  [ok] aggregate_seeds (1-seed caveat={agg1['single_seed_caveat']}, 3-seed caveat={agg3['single_seed_caveat']})")

    # 8. Save record + Markdown table formatting
    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = save_eval_record(
            Path(tmpdir) / "test_record.json",
            experiment="self_test",
            track="O3",
            metadata={"seed": 0},
            seed_results={0: m0},
            summary=agg1,
            comparisons={"calibrated_vs_weak": cmp_diff},
        )
        loaded = json.loads(out_file.read_text(encoding="utf-8"))
        assert loaded["experiment"] == "self_test" and loaded["summary"]["n_seeds"] == 1

    md = format_markdown_table(
        [
            {"model": "Weak", "auroc": cmp_diff["auroc_a"], "acc": cmp_diff["acc_a"]},
            {"model": "Calibrated", "auroc": cmp_diff["auroc_b"], "acc": cmp_diff["acc_b"]},
        ],
        [("model", "Model"), ("auroc", "AUROC"), ("acc", "Accuracy")],
    )
    assert "| Weak |" in md and "| Calibrated |" in md
    print("  [ok] save_eval_record & format_markdown_table")
    print("\nall eval_harness self-tests passed")


if __name__ == "__main__":
    _run_self_tests()
