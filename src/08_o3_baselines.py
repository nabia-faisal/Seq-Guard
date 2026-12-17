"""
SeqGuard - Step 4(a): Length-only sanity check & Composition/k-mer Logistic Regression.

Implements the official O3 reference baseline (SeqGuard_Dataset_and_Baselines.docx):
logistic regression over amino-acid (1-mer) and dipeptide (1+2-mer) composition,
alongside a blindfolded Length-Only sanity check across all three length modes
(`raw`, `filtered`, `crop128`) and all three Generator A sets (`transformer`,
`lstm`, `pooled`).

Strictly evaluates on `val` only (`test.fasta` remains locked until Step 6).

Run from the project root:
    python src/08_o3_baselines.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from eval_harness import (
    aggregate_seeds,
    bootstrap_ci,
    compare_models_paired,
    compute_binary_metrics,
    format_markdown_table,
    save_eval_record,
    seed_everything,
)
from o3_data import LENGTH_MODES, load_o3_dataset
from tokenizer import AMINO_ACIDS

AA = "".join(AMINO_ACIDS)  # Canonical 20 standard amino acids
AA_IDX = {c: i for i, c in enumerate(AA)}
N_AA = len(AA)

DEFAULT_C_GRID = (0.01, 0.1, 1.0, 10.0)
DEFAULT_OUT = Path("data/processed/o3/baselines_val.json")


def extract_length_features(sequences: list[str]) -> np.ndarray:
    """Return (N, 3) features: [length, is_len_500, is_len_lt_50]."""
    feats = np.empty((len(sequences), 3), dtype=np.float64)
    for i, s in enumerate(sequences):
        L = len(s)
        feats[i, 0] = float(L)
        feats[i, 1] = 1.0 if L == 500 else 0.0
        feats[i, 2] = 1.0 if L < 50 else 0.0
    return feats


def extract_kmer_features(sequences: list[str], include_dimers: bool = True) -> np.ndarray:
    """Return normalized 1-mer (20-d) or 1+2-mer (420-d) composition frequencies."""
    n = len(sequences)
    unigrams = np.zeros((n, N_AA), dtype=np.float64)
    dimers = np.zeros((n, N_AA * N_AA), dtype=np.float64) if include_dimers else None

    for row, seq in enumerate(sequences):
        codes = [AA_IDX.get(ch, -1) for ch in seq]
        valid = [c for c in codes if c >= 0]
        if valid:
            counts1 = np.bincount(valid, minlength=N_AA)
            unigrams[row] = counts1 / len(valid)
        if include_dimers and len(codes) >= 2:
            pairs = [
                codes[k] * N_AA + codes[k + 1]
                for k in range(len(codes) - 1)
                if codes[k] >= 0 and codes[k + 1] >= 0
            ]
            if pairs:
                counts2 = np.bincount(pairs, minlength=N_AA * N_AA)
                dimers[row] = counts2 / len(pairs)

    if include_dimers:
        return np.hstack([unigrams, dimers])
    return unigrams


def fit_and_tune_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    c_grid: tuple[float, ...] = DEFAULT_C_GRID,
    seed: int = 0,
):
    """Fit StandardScaler + L2 LogisticRegression and select C on validation AUROC."""
    best_model = None
    best_c = None
    best_probs = None
    best_key = None
    sweep = []

    for c in c_grid:
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=float(c), max_iter=2000, random_state=int(seed), solver="lbfgs"),
        )
        pipe.fit(X_train, y_train)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        m = compute_binary_metrics(y_val, val_probs)
        sweep.append({
            "C": float(c),
            "auroc": m["auroc"],
            "accuracy": m["accuracy"],
            "brier_score": m["brier_score"],
            "ece": m["ece"],
        })
        # Maximize AUROC, break ties with lowest Brier score
        key = (round(float(m["auroc"]), 12), -float(m["brier_score"]))
        if best_key is None or key > best_key:
            best_key = key
            best_model = pipe
            best_c = float(c)
            best_probs = val_probs

    return best_model, best_c, best_probs, sweep


def _evaluate_on_val(y_val: np.ndarray, val_probs: np.ndarray, n_boot: int, seed: int) -> dict:
    """Score validation probabilities through eval_harness with 95% bootstrap CIs."""
    m = compute_binary_metrics(y_val, val_probs)
    m["bootstrap_ci"] = bootstrap_ci(
        y_val,
        val_probs,
        metric_names=("auroc", "accuracy", "f1", "ece", "brier_score"),
        n_boot=n_boot,
        seed=seed,
    )
    return m


def _run_feature_selftests() -> None:
    """Verify exact 1-mer, 2-mer, and length feature values on small examples."""
    kfeat = extract_kmer_features(["MKVLA"], include_dimers=True)
    assert kfeat.shape == (1, 420), f"expected (1, 420), got {kfeat.shape}"
    assert np.isclose(kfeat[0, :20].sum(), 1.0)
    assert np.isclose(kfeat[0, 20:].sum(), 1.0)
    for ch in "MKVLA":
        assert np.isclose(kfeat[0, AA_IDX[ch]], 0.2)
    for a, b in ("MK", "KV", "VL", "LA"):
        idx = 20 + AA_IDX[a] * N_AA + AA_IDX[b]
        assert np.isclose(kfeat[0, idx], 0.25)

    lfeat = extract_length_features(["M" * 30, "M" * 200, "M" * 500])
    expected_l = np.array([
        [30.0, 0.0, 1.0],
        [200.0, 0.0, 0.0],
        [500.0, 1.0, 0.0],
    ])
    assert np.allclose(lfeat, expected_l), f"unexpected length features: {lfeat}"
    print("  [ok] feature extraction self-tests passed")


def _fmt_ci(ci_dict: dict) -> str:
    return f"{ci_dict['point']:.3f} [{ci_dict['ci_low']:.3f}, {ci_dict['ci_high']:.3f}]"


def run_step4a(seed: int = 0, n_boot: int = 1000, out_path: Path = DEFAULT_OUT) -> dict:
    """Run all 9 Step 4(a) configurations on train/val and save standardized JSON."""
    print("running Step 4(a) baselines...\n")
    _run_feature_selftests()
    seed_everything(seed)

    generators = ("transformer", "lstm", "pooled")
    configs_out = {}
    fitted_filtered_12mer = {}
    val_datasets_filtered = {}
    table_rows = []

    for gen in generators:
        for mode in LENGTH_MODES:
            print(f"  evaluating {gen:<11} [{mode}] ...", flush=True)
            tr = load_o3_dataset(gen, "train", length_mode=mode, real_ratio=1.0, seed=seed)
            va = load_o3_dataset(gen, "val", length_mode=mode, real_ratio=1.0, seed=seed)

            y_tr, y_va = tr["labels"], va["labels"]
            X_len_tr = extract_length_features(tr["sequences"])
            X_len_va = extract_length_features(va["sequences"])
            X_1_tr = extract_kmer_features(tr["sequences"], include_dimers=False)
            X_1_va = extract_kmer_features(va["sequences"], include_dimers=False)
            X_12_tr = extract_kmer_features(tr["sequences"], include_dimers=True)
            X_12_va = extract_kmer_features(va["sequences"], include_dimers=True)

            _, c_len, p_len, _ = fit_and_tune_logreg(X_len_tr, y_tr, X_len_va, y_va, seed=seed)
            _, c_1, p_1, _ = fit_and_tune_logreg(X_1_tr, y_tr, X_1_va, y_va, seed=seed)
            m_12, c_12, p_12, sweep_12 = fit_and_tune_logreg(X_12_tr, y_tr, X_12_va, y_va, seed=seed)

            res_len = _evaluate_on_val(y_va, p_len, n_boot=n_boot, seed=seed)
            res_1 = _evaluate_on_val(y_va, p_1, n_boot=n_boot, seed=seed)
            res_12 = _evaluate_on_val(y_va, p_12, n_boot=n_boot, seed=seed)

            if mode == "crop128":
                assert abs(res_len["auroc"] - 0.5) < 1e-9, (
                    f"crop128 length_only AUROC must be 0.5, got {res_len['auroc']}"
                )

            cmp_vs_len = compare_models_paired(y_va, p_len, p_12, n_boot=max(n_boot, 1000), seed=seed)
            cmp_vs_1mer = compare_models_paired(y_va, p_1, p_12, n_boot=max(n_boot, 1000), seed=seed)

            if mode == "filtered" and gen in ("transformer", "lstm"):
                fitted_filtered_12mer[gen] = m_12
                val_datasets_filtered[gen] = (X_12_va, y_va)

            key = f"{gen}__{mode}"
            configs_out[key] = {
                "generator": gen,
                "length_mode": mode,
                "n_train": int(len(y_tr)),
                "n_val": int(len(y_va)),
                "models": {
                    "length_only": {"best_C": c_len, "val": res_len},
                    "logreg_1mer": {"best_C": c_1, "val": res_1},
                    "logreg_1_2mer": {"best_C": c_12, "val": res_12, "c_sweep": sweep_12},
                },
                "comparisons": {
                    "logreg_1_2mer_vs_length_only": cmp_vs_len,
                    "logreg_1_2mer_vs_1mer": cmp_vs_1mer,
                },
            }

            table_rows.append({
                "gen": gen,
                "mode": mode,
                "len_auroc": f"{res_len['auroc']:.3f}",
                "m1_auroc": f"{res_1['auroc']:.3f}",
                "m12_auroc_ci": _fmt_ci(res_12["bootstrap_ci"]["auroc"]),
                "m12_acc": f"{res_12['accuracy']:.3f}",
                "m12_ece": f"{res_12['ece']:.3f}",
                "best_c": f"{c_12:g}",
                "p_vs_len": f"{cmp_vs_len['auroc_p_value']:.4f}",
            })

    # Intra-family cross-generator validation preview (filtered mode)
    cross_val = {}
    cross_rows = []
    for src_gen, tgt_gen in (("transformer", "lstm"), ("lstm", "transformer")):
        model = fitted_filtered_12mer[src_gen]
        X_tgt, y_tgt = val_datasets_filtered[tgt_gen]
        probs = model.predict_proba(X_tgt)[:, 1]
        m = _evaluate_on_val(y_tgt, probs, n_boot=n_boot, seed=seed)
        pair_key = f"{src_gen}_to_{tgt_gen}"
        cross_val[pair_key] = m
        cross_rows.append({
            "transfer": f"{src_gen} -> {tgt_gen}",
            "auroc_ci": _fmt_ci(m["bootstrap_ci"]["auroc"]),
            "acc": f"{m['accuracy']:.3f}",
            "f1": f"{m['f1']:.3f}",
            "ece": f"{m['ece']:.3f}",
        })

    # Summarize primary filtered 1+2-mer runs through eval_harness.aggregate_seeds
    headline_seed_map = {
        "seed": seed,
        "transformer_filtered_auroc": configs_out["transformer__filtered"]["models"]["logreg_1_2mer"]["val"]["auroc"],
        "lstm_filtered_auroc": configs_out["lstm__filtered"]["models"]["logreg_1_2mer"]["val"]["auroc"],
        "pooled_filtered_auroc": configs_out["pooled__filtered"]["models"]["logreg_1_2mer"]["val"]["auroc"],
    }
    summary = aggregate_seeds({seed: headline_seed_map})

    save_eval_record(
        out_path=out_path,
        experiment="step4a_baselines_val",
        track="O3",
        metadata={
            "seed": int(seed),
            "n_boot": int(n_boot),
            "c_grid": list(DEFAULT_C_GRID),
            "split_evaluated": "val_only",
            "note": "test.fasta remained locked throughout Step 4(a).",
        },
        seed_results={str(seed): configs_out},
        summary=summary,
        comparisons={"cross_generator_filtered_val": cross_val},
    )

    print("\n### Step 4(a) Validation Results (9 Configurations)\n")
    print(format_markdown_table(
        table_rows,
        [
            ("gen", "Generator"),
            ("mode", "Length Mode"),
            ("len_auroc", "Len-Only AUROC"),
            ("m1_auroc", "1-mer AUROC"),
            ("m12_auroc_ci", "1+2-mer AUROC [95% CI]"),
            ("m12_acc", "1+2-mer Acc"),
            ("m12_ece", "ECE"),
            ("best_c", "Best C"),
            ("p_vs_len", "p vs Len-Only"),
        ],
    ))

    print("\n### Cross-Generator Validation Preview (`filtered`, 1+2-mer LogReg)\n")
    print(format_markdown_table(
        cross_rows,
        [
            ("transfer", "Train -> Val"),
            ("auroc_ci", "AUROC [95% CI]"),
            ("acc", "Acc"),
            ("f1", "F1"),
            ("ece", "ECE"),
        ],
    ))
    print(f"\nsaved {out_path}")
    return configs_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 4(a): O3 Length-Only & k-mer LogReg Baselines (val only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    run_step4a(seed=args.seed, n_boot=args.n_boot, out_path=args.out)


if __name__ == "__main__":
    main()
