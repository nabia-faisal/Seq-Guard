"""
SeqGuard - Locked Test Evaluation (Test Blocks 1 & 2).

Unlocks `test.fasta` ONCE (`allow_test=True`) and evaluates the locked `16k + 16k`
detector suite with ZERO test-set hyperparameter or threshold tuning (every
temperature scalar and 5%-FPR operating threshold was frozen on `val`):

  Block 1 (Headline Detection & Calibration, `filtered` + `crop128`):
    - Length-Only Baseline (`[len, is_500, is_<50]`)
    - Real-Only Unsupervised Anomaly (`KNNDistanceDetector k=5` on 1-mer)
    - Composition Logistic Regression (`1+2-mer`, 420-d)
    - Option A Multi-Scale 1D-CNN (`191K` params)
    - Frozen ESM-2 (8M) Linear Probe (`640-d`)
    - Frozen ESM-2 (8M) MLP Probe (`640-d -> 128 -> 1`)
    Records AUROC/Acc/F1/ECE/Brier/TPR@5%FPR + 95% bootstrap CIs, confusion
    matrices (at 0.5 and frozen val 5%-FPR threshold), paired significance tests,
    and ROC / PR / score-histogram curve points for plotting.

  Block 2 (Evasion Degradation Curves on `filtered`, `n = 1,000/class`):
    - Random Point Mutations (0%, 5%, 10%, 20%, 30%, 50%)
    - BLOSUM62 Conservative Substitutions (0%, 5%, 10%, 20%, 30%, 50%)
    - C-Terminal Sequence Truncation (100%, 90%, 75%, 50%, 25% length retained)
    Evaluated in BOTH Adversarial Evasion (AI-only perturbed) and Symmetric
    Control (Real + AI equally perturbed) across `LogReg`, `1D-CNN`, and
    `ESM-2 MLP`.

Local pure-Python dry-run check (no PyTorch required):
    python src/11_o3_evaluate.py --dry-run

Full Colab GPU evaluation:
    python src/11_o3_evaluate.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn import metrics as sk_metrics
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from eval_harness import (
    aggregate_seeds,
    apply_temperature_scaling,
    bootstrap_ci,
    compare_models_paired,
    compute_binary_metrics,
    find_threshold_at_fpr,
    format_markdown_table,
    save_eval_record,
    seed_everything,
)
from o3_data import (
    _stable_subseed,
    apply_length_mode,
    build_or_load_split_manifest,
    get_ai_split_indices,
    load_real_sequences,
    read_fasta_sequences,
)
from o3_perturb import (
    DEFAULT_MUTATION_RATES,
    DEFAULT_TRUNCATION_FRACS,
    mean_blosum62_change,
    perturb_sequences,
    sequence_identity,
)
from tokenizer import Tokenizer


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_BASE_MOD = _load_module("o3_baselines_mod", "08_o3_baselines.py")
_ANOM_MOD = _load_module("o3_anomaly_mod", "08b_o3_anomaly.py")
_SCALE_MOD = _load_module("o3_scale16k_mod", "10b_o3_scale16k.py")

EVAL_MODES = ("filtered", "crop128")
DEFAULT_SAMPLES_DIR = Path("/content/drive/MyDrive/SeqGuard_O3/samples_16k")
DEFAULT_CKPT_16K_DIR = Path("/content/drive/MyDrive/SeqGuard_O3/checkpoints_16k")
DEFAULT_OUT_JSON = Path("data/processed/o3/test_blocks12.json")

EVASION_SPECS = (
    ("random", tuple(float(x) for x in DEFAULT_MUTATION_RATES)),
    ("blosum62", tuple(float(x) for x in DEFAULT_MUTATION_RATES)),
    ("trunc_c", tuple(float(x) for x in DEFAULT_TRUNCATION_FRACS)),
)
EVASION_MODELS = ("logreg_1_2mer", "cnn_multiscale", "esm2_mlp")


def load_pooled_16k_test(
    samples_dir: str | Path,
    length_mode: str = "filtered",
    seed: int = 0,
    shuffle: bool = True,
) -> dict:
    """Load the locked 1:1 balanced `16k + 16k` pooled test split (`allow_test=True`)."""
    if length_mode not in EVAL_MODES:
        raise ValueError(f"length_mode must be one of {EVAL_MODES}, got {length_mode!r}")

    samples_dir = Path(samples_dir)
    t_path = samples_dir / _SCALE_MOD.TRANSFORMER_16K_NAME
    l_path = samples_dir / _SCALE_MOD.LSTM_16K_NAME
    manifest_path = samples_dir / _SCALE_MOD.MANIFEST_16K_NAME
    for p in (t_path, l_path, manifest_path):
        if not p.exists():
            raise FileNotFoundError(f"Required 16k sample/manifest file not found: {p}")

    t_seqs = read_fasta_sequences(t_path)
    l_seqs = read_fasta_sequences(l_path)
    if len(t_seqs) != len(l_seqs):
        raise ValueError(f"Sample count mismatch: Transformer={len(t_seqs)} vs LSTM={len(l_seqs)}")

    manifest = build_or_load_split_manifest(
        path=manifest_path, n_samples=len(t_seqs), train_frac=0.70, val_frac=0.15, seed=42
    )
    idx = get_ai_split_indices(len(t_seqs), split="test", manifest=manifest)
    raw_ai = [t_seqs[i] for i in idx] + [l_seqs[i] for i in idx]
    ai_seqs = apply_length_mode(raw_ai, length_mode=length_mode)

    real_pool = load_real_sequences("test", length_mode=length_mode, allow_test=True)
    if len(ai_seqs) > len(real_pool):
        raise RuntimeError(
            f"1:1 balance violated in locked test/{length_mode}: "
            f"ai={len(ai_seqs)} > real_pool={len(real_pool)}"
        )

    rng = np.random.default_rng(_stable_subseed("scale16k_test_real", length_mode, seed))
    chosen = rng.choice(len(real_pool), size=len(ai_seqs), replace=False)
    real_seqs = [real_pool[int(i)] for i in sorted(chosen)]

    sequences = real_seqs + ai_seqs
    labels = np.array([0] * len(real_seqs) + [1] * len(ai_seqs), dtype=np.int64)
    if shuffle and len(sequences) > 1:
        rng_shuf = np.random.default_rng(_stable_subseed("scale16k_test_shuf", length_mode, seed))
        perm = rng_shuf.permutation(len(sequences))
        sequences = [sequences[int(i)] for i in perm]
        labels = labels[perm]

    return {
        "sequences": sequences,
        "labels": labels,
        "real_sequences": real_seqs,
        "ai_sequences": ai_seqs,
        "n_real_pool": len(real_pool),
    }


def _confusion_dict(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, int]:
    y_pred = (np.asarray(y_prob, dtype=np.float64) >= float(threshold)).astype(np.int64)
    tn, fp, fn, tp = sk_metrics.confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _curve_plot_data(y_true: np.ndarray, y_prob: np.ndarray, n_grid: int = 101, n_hist_bins: int = 25) -> dict:
    """Compute compact ROC, PR, and score-histogram densities for offline plotting."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)

    fpr, tpr, _ = sk_metrics.roc_curve(yt, yp)
    fpr_grid = np.linspace(0.0, 1.0, n_grid)
    tpr_grid = np.interp(fpr_grid, fpr, tpr)
    tpr_grid[0] = 0.0
    tpr_grid[-1] = 1.0

    prec, rec, _ = sk_metrics.precision_recall_curve(yt, yp)
    # Flip ascending recall for interpolation
    rec_asc = rec[::-1]
    prec_asc = prec[::-1]
    rec_grid = np.linspace(0.0, 1.0, n_grid)
    prec_grid = np.interp(rec_grid, rec_asc, prec_asc)

    bins = np.linspace(0.0, 1.0, n_hist_bins + 1)
    real_dens, _ = np.histogram(yp[yt == 0], bins=bins, density=True)
    ai_dens, _ = np.histogram(yp[yt == 1], bins=bins, density=True)

    return {
        "roc": {"fpr": np.round(fpr_grid, 5).tolist(), "tpr": np.round(tpr_grid, 5).tolist()},
        "pr": {"recall": np.round(rec_grid, 5).tolist(), "precision": np.round(prec_grid, 5).tolist()},
        "hist": {
            "bin_edges": np.round(bins, 4).tolist(),
            "real_density": np.round(real_dens, 5).tolist(),
            "ai_density": np.round(ai_dens, 5).tolist(),
        },
    }


def _evaluate_block1_model(
    y_test: np.ndarray,
    probs: np.ndarray,
    val_thr_fpr5: float,
    val_temp: float | None,
    n_boot: int,
    seed: int,
    meta: dict | None = None,
) -> dict:
    m05 = compute_binary_metrics(y_test, probs, threshold=0.5, target_fpr=0.05)
    m05["bootstrap_ci"] = bootstrap_ci(
        y_test,
        probs,
        metric_names=("auroc", "accuracy", "f1", "ece", "brier_score"),
        n_boot=n_boot,
        seed=seed,
    )
    mfpr5 = compute_binary_metrics(y_test, probs, threshold=float(val_thr_fpr5), target_fpr=0.05)
    out = {
        "val_temperature": None if val_temp is None else float(val_temp),
        "val_threshold_fpr5": float(val_thr_fpr5),
        "metrics_at_05": m05,
        "metrics_at_val_fpr5": mfpr5,
        "confusion_at_05": _confusion_dict(y_test, probs, 0.5),
        "confusion_at_val_fpr5": _confusion_dict(y_test, probs, float(val_thr_fpr5)),
        "plot_data": _curve_plot_data(y_test, probs),
    }
    if meta:
        out["artifact_meta"] = meta
    return out


def _fmt_ci(ci_dict: dict) -> str:
    return f"{ci_dict['point']:.3f} [{ci_dict['ci_low']:.3f}, {ci_dict['ci_high']:.3f}]"


class _Locked16kScorers:
    """Loads frozen `16k + 16k` checkpoints once and scores arbitrary sequences."""

    def __init__(self, mode: str, ckpt_16k_dir: Path, seed: int, device, esm_mod, extractor, esm_cache: dict) -> None:
        import torch
        from o3_models import encode_sequences_batch, load_detector

        self.mode = mode
        self.device = device
        self.esm_mod = esm_mod
        self.extractor = extractor
        self.esm_cache = esm_cache
        self.tok = Tokenizer("residue")
        self._encode_cnn_batch = encode_sequences_batch

        # 1. LogReg 1+2-mer
        lr_path = ckpt_16k_dir / f"logreg_pooled_{mode}_scale16k_seed{seed}.joblib"
        if not lr_path.exists():
            raise FileNotFoundError(f"Missing 16k LogReg checkpoint: {lr_path}")
        self.lr_art = joblib.load(lr_path)

        # 2. 1D-CNN
        cnn_path = ckpt_16k_dir / f"cnn_pooled_{mode}_scale16k_seed{seed}" / "best.pt"
        if not cnn_path.exists():
            raise FileNotFoundError(f"Missing 16k 1D-CNN checkpoint: {cnn_path}")
        self.cnn_model, _, cnn_ckpt = load_detector(cnn_path, map_location=str(device))
        self.cnn_model = self.cnn_model.to(device)
        self.cnn_model.eval()
        self.cnn_temp = float(cnn_ckpt["extra"].get("temperature", 1.0))
        self.cnn_thr_fpr5 = float(cnn_ckpt["extra"].get("threshold_fpr5", 0.5))
        self.cnn_best_epoch = int(cnn_ckpt["extra"].get("best_epoch", -1))

        # 3. ESM-2 Linear
        lin_path = ckpt_16k_dir / f"esm2_linear_pooled_{mode}_scale16k_seed{seed}.joblib"
        if not lin_path.exists():
            raise FileNotFoundError(f"Missing 16k ESM-2 Linear probe: {lin_path}")
        self.esm_lin_art = joblib.load(lin_path)

        # 4. ESM-2 MLP
        mlp_path = ckpt_16k_dir / f"esm2_mlp_pooled_{mode}_scale16k_seed{seed}" / "best.pt"
        if not mlp_path.exists():
            raise FileNotFoundError(f"Missing 16k ESM-2 MLP probe: {mlp_path}")
        mlp_ckpt = torch.load(mlp_path, map_location=device, weights_only=False)
        self.esm_mlp_model = esm_mod.MLPProbe(in_dim=int(mlp_ckpt["in_dim"]), hidden=128, dropout=0.3).to(device)
        self.esm_mlp_model.load_state_dict(mlp_ckpt["model_state"])
        self.esm_mlp_model.eval()
        self.esm_mlp_mean = np.asarray(mlp_ckpt["scaler_mean"], dtype=np.float32)
        scale = np.asarray(mlp_ckpt["scaler_scale"], dtype=np.float32)
        self.esm_mlp_scale = np.where(scale == 0, 1.0, scale)
        self.esm_mlp_temp = float(mlp_ckpt.get("temperature", 1.0))
        self.esm_mlp_thr_fpr5 = float(mlp_ckpt.get("threshold_fpr5", 0.5))
        self.esm_mlp_best_epoch = int(mlp_ckpt.get("best_epoch", -1))

    def score_logreg(self, seqs: list[str]) -> np.ndarray:
        X = _BASE_MOD.extract_kmer_features(seqs, include_dimers=True)
        logits = self.lr_art["pipeline"].decision_function(X)
        return apply_temperature_scaling(logits, float(self.lr_art["temperature"]))

    def score_cnn(self, seqs: list[str], batch_size: int = 128) -> np.ndarray:
        import torch

        outs = []
        with torch.no_grad():
            for start in range(0, len(seqs), batch_size):
                ids = self._encode_cnn_batch(seqs[start : start + batch_size], self.tok).to(self.device)
                outs.append(self.cnn_model(ids).detach().cpu().numpy())
        logits = np.concatenate(outs, axis=0).astype(np.float64)
        return apply_temperature_scaling(logits, self.cnn_temp)

    def encode_esm(self, seqs: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
        return self.extractor.encode_sequences(
            seqs, batch_size=batch_size, cache=self.esm_cache, show_progress=show_progress
        )

    def score_esm_linear_from_feats(self, X_esm: np.ndarray) -> np.ndarray:
        logits = self.esm_lin_art["pipeline"].decision_function(X_esm)
        return apply_temperature_scaling(logits, float(self.esm_lin_art["temperature"]))

    def score_esm_mlp_from_feats(self, X_esm: np.ndarray) -> np.ndarray:
        import torch

        Z = ((X_esm - self.esm_mlp_mean) / self.esm_mlp_scale).astype(np.float32)
        outs = []
        with torch.no_grad():
            for start in range(0, len(Z), 1024):
                xb = torch.from_numpy(Z[start : start + 1024]).to(self.device)
                outs.append(self.esm_mlp_model(xb).detach().cpu().numpy())
        logits = np.concatenate(outs, axis=0).astype(np.float64)
        return apply_temperature_scaling(logits, self.esm_mlp_temp)


def _perturbation_stats(orig_seqs: list[str], pert_seqs: list[str], kind: str) -> dict:
    lens = [len(s) for s in pert_seqs]
    out: dict[str, float | None] = {
        "mean_len": float(np.mean(lens)) if lens else 0.0,
        "median_len": float(np.median(lens)) if lens else 0.0,
        "mean_identity": None,
        "mean_blosum62_change": None,
    }
    if kind in ("random", "blosum62"):
        ids = [sequence_identity(a, b) for a, b in zip(orig_seqs, pert_seqs)]
        bscores = [s for a, b in zip(orig_seqs, pert_seqs) if (s := mean_blosum62_change(a, b)) is not None]
        out["mean_identity"] = float(np.mean(ids)) if ids else 1.0
        out["mean_blosum62_change"] = float(np.mean(bscores)) if bscores else None
    return out


def run_evaluation(
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    ckpt_16k_dir: Path = DEFAULT_CKPT_16K_DIR,
    out_json: Path = DEFAULT_OUT_JSON,
    seed: int = 0,
    evasion_n_per_class: int = 1000,
    esm_batch_size: int = 64,
    n_boot: int = 1000,
) -> dict:
    """Execute Test Block 1 (`filtered` + `crop128`) and Test Block 2 (`filtered` evasion)."""
    import torch
    from o3_models import run_self_tests as run_cnn_selftests

    t_all = time.perf_counter()
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Running Locked Test Evaluation (Blocks 1 & 2) on {device}\n"
        f"  samples_dir  : {samples_dir}\n"
        f"  ckpt_16k_dir : {ckpt_16k_dir}",
        flush=True,
    )
    run_cnn_selftests()

    esm_mod = _load_module("o3_esm_probe_mod", "10_o3_esm_probe.py")
    extractor = esm_mod.ESM2FeatureExtractor(esm_mod.ESM_MODEL_NAME, device=device)
    esm_mod.run_extractor_selftest(extractor)

    # Load Drive ESM-2 cache read-only in RAM (will NOT overwrite Drive cache with perturbed sequences)
    cache_16k = Path(ckpt_16k_dir) / "esm2_8m_cache_16k.npz"
    esm_cache = esm_mod._load_cache(cache_16k) if cache_16k.exists() else {}
    print(f"Loaded {len(esm_cache):,} cached ESM-2 embeddings into RAM from {cache_16k}", flush=True)

    # Pre-load locked test splits once and deduplicate clean ESM-2 encoding
    test_sets: dict[str, dict] = {}
    val_sets: dict[str, dict] = {}
    clean_test_seqs: list[str] = []
    for mode in EVAL_MODES:
        te = load_pooled_16k_test(samples_dir, length_mode=mode, seed=seed, shuffle=True)
        va = _SCALE_MOD.load_pooled_16k_dataset(
            samples_dir, split="val", length_mode=mode, seed=seed, epoch=0, shuffle=True
        )
        test_sets[mode] = te
        val_sets[mode] = va
        clean_test_seqs.extend(te["sequences"])
        clean_test_seqs.extend(va["sequences"])

    print(f"Encoding clean Block 1 sequences with ESM-2 (entries={len(clean_test_seqs):,}) ...", flush=True)
    extractor.encode_sequences(clean_test_seqs, batch_size=esm_batch_size, cache=esm_cache, show_progress=True)

    # =====================================================================
    # BLOCK 1: Headline Locked Test Performance & Calibration
    # =====================================================================
    block1_out: dict[str, dict] = {}
    block1_rows: list[dict] = []
    filtered_scorers: _Locked16kScorers | None = None

    for mode in EVAL_MODES:
        te = test_sets[mode]
        va = val_sets[mode]
        te_seqs, y_te = te["sequences"], te["labels"]
        va_seqs, y_va = va["sequences"], va["labels"]
        print(
            f"\n=== BLOCK 1 ({mode}) | locked test n={len(y_te):,} "
            f"({len(te['real_sequences']):,} Real + {len(te['ai_sequences']):,} AI) ===",
            flush=True,
        )

        scorers = _Locked16kScorers(
            mode=mode,
            ckpt_16k_dir=Path(ckpt_16k_dir),
            seed=seed,
            device=device,
            esm_mod=esm_mod,
            extractor=extractor,
            esm_cache=esm_cache,
        )
        if mode == "filtered":
            filtered_scorers = scorers

        # 1. Length-Only sanity baseline (fit on 16k train epoch=0, threshold frozen on 16k val)
        tr0 = _SCALE_MOD.load_pooled_16k_dataset(
            samples_dir, split="train", length_mode=mode, seed=seed, epoch=0, shuffle=True
        )
        X_tr_len = _BASE_MOD.extract_length_features(tr0["sequences"])
        X_va_len = _BASE_MOD.extract_length_features(va_seqs)
        X_te_len = _BASE_MOD.extract_length_features(te_seqs)
        len_pipe = make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=int(seed))
        )
        len_pipe.fit(X_tr_len, tr0["labels"])
        len_va_probs = len_pipe.predict_proba(X_va_len)[:, 1]
        len_thr5 = find_threshold_at_fpr(y_va, len_va_probs, target_fpr=0.05)
        len_te_probs = len_pipe.predict_proba(X_te_len)[:, 1]

        # 2. Unsupervised Real-Only kNN (k=5) Anomaly baseline (fit on unlabeled train.fasta Real pool)
        real_train_pool = load_real_sequences("train", length_mode=mode)
        X_real_tr = _ANOM_MOD.extract_kmer_features_fast(real_train_pool, include_dimers=False)
        X_va_1m = _ANOM_MOD.extract_kmer_features_fast(va_seqs, include_dimers=False)
        X_te_1m = _ANOM_MOD.extract_kmer_features_fast(te_seqs, include_dimers=False)
        knn_det = _ANOM_MOD.KNNDistanceDetector(k=5, cal_subsample=2000, seed=seed).fit(X_real_tr)
        knn_va_probs = knn_det.predict_proba(X_va_1m)
        knn_thr5 = find_threshold_at_fpr(y_va, knn_va_probs, target_fpr=0.05)
        knn_te_probs = knn_det.predict_proba(X_te_1m)

        # 3-6. Saved 16k+16k models (zero test tuning)
        lr_probs = scorers.score_logreg(te_seqs)
        cnn_probs = scorers.score_cnn(te_seqs)
        X_te_esm = scorers.encode_esm(te_seqs, batch_size=esm_batch_size, show_progress=False)
        esm_lin_probs = scorers.score_esm_linear_from_feats(X_te_esm)
        esm_mlp_probs = scorers.score_esm_mlp_from_feats(X_te_esm)

        model_specs = (
            ("length_only", "Length-Only", len_te_probs, len_thr5, None, {"features": "len, ==500, <50"}),
            ("anomaly_knn5_1mer", "Real-Only kNN5", knn_te_probs, knn_thr5, None, {"n_real_train": len(real_train_pool)}),
            ("logreg_1_2mer", "LogReg 1+2-mer", lr_probs, float(scorers.lr_art["threshold_fpr5"]), float(scorers.lr_art["temperature"]), {"best_C": float(scorers.lr_art["best_C"])}),
            ("cnn_multiscale", "1D-CNN (191K)", cnn_probs, scorers.cnn_thr_fpr5, scorers.cnn_temp, {"best_epoch": scorers.cnn_best_epoch}),
            ("esm2_linear", "ESM-2 Linear", esm_lin_probs, float(scorers.esm_lin_art["threshold_fpr5"]), float(scorers.esm_lin_art["temperature"]), {"best_C": float(scorers.esm_lin_art["best_C"])}),
            ("esm2_mlp", "ESM-2 MLP", esm_mlp_probs, scorers.esm_mlp_thr_fpr5, scorers.esm_mlp_temp, {"best_epoch": scorers.esm_mlp_best_epoch}),
        )

        models_res: dict[str, dict] = {}
        probs_map: dict[str, np.ndarray] = {}
        for m_key, m_label, m_probs, thr5, temp, m_meta in model_specs:
            probs_map[m_key] = m_probs
            res = _evaluate_block1_model(
                y_te, m_probs, val_thr_fpr5=thr5, val_temp=temp, n_boot=n_boot, seed=seed, meta=m_meta
            )
            models_res[m_key] = res
            m05 = res["metrics_at_05"]
            mf5 = res["metrics_at_val_fpr5"]
            block1_rows.append({
                "mode": mode,
                "model": m_label,
                "auroc_ci": _fmt_ci(m05["bootstrap_ci"]["auroc"]),
                "acc": f"{m05['accuracy']:.3f}",
                "f1": f"{m05['f1']:.3f}",
                "ece": f"{m05['ece']:.3f}",
                "brier": f"{m05['brier_score']:.3f}",
                "tpr_f5": f"{mf5['recall']:.3f}",
                "fpr_f5": f"{mf5['fpr']:.3f}",
            })

        paired_cmp = {
            "cnn_vs_logreg": compare_models_paired(y_te, probs_map["logreg_1_2mer"], probs_map["cnn_multiscale"], n_boot=n_boot, seed=seed),
            "esm2_mlp_vs_cnn": compare_models_paired(y_te, probs_map["cnn_multiscale"], probs_map["esm2_mlp"], n_boot=n_boot, seed=seed),
            "esm2_mlp_vs_logreg": compare_models_paired(y_te, probs_map["logreg_1_2mer"], probs_map["esm2_mlp"], n_boot=n_boot, seed=seed),
            "esm2_mlp_vs_esm2_linear": compare_models_paired(y_te, probs_map["esm2_linear"], probs_map["esm2_mlp"], n_boot=n_boot, seed=seed),
        }

        block1_out[mode] = {
            "n_test": int(len(y_te)),
            "n_real": int(len(te["real_sequences"])),
            "n_ai": int(len(te["ai_sequences"])),
            "n_real_pool": int(te["n_real_pool"]),
            "models": models_res,
            "paired_comparisons": paired_cmp,
        }

    # =====================================================================
    # BLOCK 2: Evasion Degradation Curves (`filtered` locked test)
    # =====================================================================
    assert filtered_scorers is not None
    te_filt = test_sets["filtered"]
    n_ev = min(int(evasion_n_per_class), len(te_filt["real_sequences"]), len(te_filt["ai_sequences"]))
    rng_ev_r = np.random.default_rng(_stable_subseed("evasion_sub_real", seed))
    rng_ev_a = np.random.default_rng(_stable_subseed("evasion_sub_ai", seed))
    idx_ev_r = sorted(rng_ev_r.choice(len(te_filt["real_sequences"]), size=n_ev, replace=False).tolist())
    idx_ev_a = sorted(rng_ev_a.choice(len(te_filt["ai_sequences"]), size=n_ev, replace=False).tolist())
    real_ev = [te_filt["real_sequences"][i] for i in idx_ev_r]
    ai_ev = [te_filt["ai_sequences"][i] for i in idx_ev_a]
    y_ev = np.array([0] * n_ev + [1] * n_ev, dtype=np.int64)

    print(
        f"\n=== BLOCK 2 (Evasion Robustness on `filtered` | {n_ev:,} Real + {n_ev:,} AI = {2 * n_ev:,}) ===",
        flush=True,
    )

    # Pre-generate all perturbed sequence lists once and deduplicate ESM-2 encoding
    perturbed_bank: dict[tuple[str, float], dict[str, list[str]]] = {}
    unique_ev_seqs: list[str] = list(real_ev) + list(ai_ev)
    for kind, levels in EVASION_SPECS:
        for lvl in levels:
            is_noop = (kind in ("random", "blosum62") and lvl == 0.0) or (kind == "trunc_c" and lvl == 1.0)
            if is_noop:
                p_real, p_ai = real_ev, ai_ev
            else:
                p_real = perturb_sequences(real_ev, kind=kind, level=lvl, seed=seed * 1000 + int(round(lvl * 1000)) + 1)
                p_ai = perturb_sequences(ai_ev, kind=kind, level=lvl, seed=seed * 1000 + int(round(lvl * 1000)) + 2)
                unique_ev_seqs.extend(p_real)
                unique_ev_seqs.extend(p_ai)
            perturbed_bank[(kind, lvl)] = {"real": p_real, "ai": p_ai}

    print(f"Encoding unique Block 2 perturbed sequences with ESM-2 (total entries={len(unique_ev_seqs):,}) ...", flush=True)
    extractor.encode_sequences(unique_ev_seqs, batch_size=esm_batch_size, cache=esm_cache, show_progress=True)

    # Helper to score any sequence batch cleanly across the 3 evasion models
    _score_memo: dict[tuple[str, float, str], dict[str, np.ndarray]] = {}

    def _score_half(kind: str, lvl: float, who: str, seqs: list[str]) -> dict[str, np.ndarray]:
        memo_key = ("baseline", 0.0, who) if (
            (kind in ("random", "blosum62") and lvl == 0.0) or (kind == "trunc_c" and lvl == 1.0)
        ) else (kind, lvl, who)
        if memo_key in _score_memo:
            return _score_memo[memo_key]
        X_esm = filtered_scorers.encode_esm(seqs, batch_size=esm_batch_size, show_progress=False)
        res = {
            "logreg_1_2mer": filtered_scorers.score_logreg(seqs),
            "cnn_multiscale": filtered_scorers.score_cnn(seqs),
            "esm2_mlp": filtered_scorers.score_esm_mlp_from_feats(X_esm),
        }
        _score_memo[memo_key] = res
        return res

    val_thr_map = {
        "logreg_1_2mer": float(filtered_scorers.lr_art["threshold_fpr5"]),
        "cnn_multiscale": float(filtered_scorers.cnn_thr_fpr5),
        "esm2_mlp": float(filtered_scorers.esm_mlp_thr_fpr5),
    }

    conditions_out: dict[str, dict] = {}
    evasion_summary_rows: list[dict] = []

    for kind, levels in EVASION_SPECS:
        regimes_out: dict[str, list[dict]] = {"adversarial": [], "symmetric": []}
        for lvl in levels:
            p_real = perturbed_bank[(kind, lvl)]["real"]
            p_ai = perturbed_bank[(kind, lvl)]["ai"]

            clean_real_scores = _score_half(kind, 0.0 if kind != "trunc_c" else 1.0, "real", real_ev)
            pert_real_scores = _score_half(kind, lvl, "real", p_real)
            pert_ai_scores = _score_half(kind, lvl, "ai", p_ai)

            ai_pstats = _perturbation_stats(ai_ev, p_ai, kind)
            real_pstats = _perturbation_stats(real_ev, p_real, kind)

            for regime_name, r_scores in (("adversarial", clean_real_scores), ("symmetric", pert_real_scores)):
                row_models: dict[str, dict] = {}
                for m_name in EVASION_MODELS:
                    pr_neg = r_scores[m_name]
                    pr_pos = pert_ai_scores[m_name]
                    y_prob = np.concatenate([pr_neg, pr_pos], axis=0)
                    thr5 = val_thr_map[m_name]

                    m05 = compute_binary_metrics(y_ev, y_prob, threshold=0.5, target_fpr=0.05)
                    ci_au = bootstrap_ci(
                        y_ev, y_prob, metric_names=("auroc",), n_boot=n_boot, seed=seed
                    )["auroc"]
                    mf5 = compute_binary_metrics(y_ev, y_prob, threshold=thr5, target_fpr=0.05)
                    row_models[m_name] = {
                        "auroc": float(m05["auroc"]),
                        "auroc_ci_low": float(ci_au["ci_low"]),
                        "auroc_ci_high": float(ci_au["ci_high"]),
                        "accuracy": float(m05["accuracy"]),
                        "f1": float(m05["f1"]),
                        "tpr_at_val_fpr5": float(mf5["recall"]),
                        "fpr_at_val_fpr5": float(mf5["fpr"]),
                        "mean_prob_ai": float(np.mean(pr_pos)),
                        "mean_prob_real": float(np.mean(pr_neg)),
                    }

                regimes_out[regime_name].append({
                    "level": float(lvl),
                    "ai_stats": ai_pstats,
                    "real_stats": real_pstats if regime_name == "symmetric" else _perturbation_stats(real_ev, real_ev, kind),
                    "models": row_models,
                })

                if regime_name == "adversarial":
                    evasion_summary_rows.append({
                        "kind": kind,
                        "level": f"{lvl:.2f}",
                        "id_or_len": (
                            f"{ai_pstats['mean_identity']:.1%}"
                            if ai_pstats["mean_identity"] is not None
                            else f"{ai_pstats['mean_len']:.0f} aa"
                        ),
                        "lr_au": f"{row_models['logreg_1_2mer']['auroc']:.3f}",
                        "cnn_au": f"{row_models['cnn_multiscale']['auroc']:.3f}",
                        "esm_au": f"{row_models['esm2_mlp']['auroc']:.3f}",
                        "esm_tpr5": f"{row_models['esm2_mlp']['tpr_at_val_fpr5']:.3f}",
                    })

        conditions_out[kind] = {"levels": list(levels), "regimes": regimes_out}

    block2_out = {
        "length_mode": "filtered",
        "n_per_class": int(n_ev),
        "n_total": int(len(y_ev)),
        "thresholds_val_fpr5": val_thr_map,
        "conditions": conditions_out,
    }

    summary_map = {"seed": seed}
    for mode in EVAL_MODES:
        for m_key in ("length_only", "anomaly_knn5_1mer", "logreg_1_2mer", "cnn_multiscale", "esm2_linear", "esm2_mlp"):
            summary_map[f"{mode}_{m_key}_auroc"] = block1_out[mode]["models"][m_key]["metrics_at_05"]["auroc"]
    summary = aggregate_seeds({seed: summary_map})

    meta = {
        "samples_dir": str(samples_dir),
        "ckpt_16k_dir": str(ckpt_16k_dir),
        "training_scale": "16k + 16k pooled (70/15/15 split, 1:1 balanced)",
        "seed": int(seed),
        "n_boot": int(n_boot),
        "evasion_n_per_class": int(n_ev),
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "split_evaluated": "locked_test_once",
        "note": "Evaluated ONCE on locked test.fasta using frozen val-fitted temperatures & 5%-FPR thresholds.",
    }

    seed_payload = {
        "block1_headline": block1_out,
        "block2_evasion": block2_out,
    }
    save_eval_record(
        out_path=out_json,
        experiment="o3_test_blocks12",
        track="O3",
        metadata=meta,
        seed_results={str(seed): seed_payload},
        summary=summary,
        comparisons={},
    )
    backup_json = Path(ckpt_16k_dir) / Path(out_json).name
    if backup_json.resolve() != Path(out_json).resolve():
        save_eval_record(
            out_path=backup_json,
            experiment="o3_test_blocks12",
            track="O3",
            metadata=meta,
            seed_results={str(seed): seed_payload},
            summary=summary,
            comparisons={},
        )

    print("\n### Block 1: Locked Test Set Headline Results (`16k+16k` Suite, Frozen `val` Calibration)\n")
    print(format_markdown_table(
        block1_rows,
        [
            ("mode", "Mode"),
            ("model", "Model"),
            ("auroc_ci", "AUROC [95% CI]"),
            ("acc", "Acc"),
            ("f1", "F1"),
            ("ece", "ECE"),
            ("brier", "Brier"),
            ("tpr_f5", "TPR@5%FPR"),
            ("fpr_f5", "Emp FPR"),
        ],
    ))

    print("\n### Block 2: Adversarial Evasion Summary (`filtered` Test, AI-Only Perturbed)\n")
    print(format_markdown_table(
        evasion_summary_rows,
        [
            ("kind", "Perturbation"),
            ("level", "Level"),
            ("id_or_len", "AI Id / Len"),
            ("lr_au", "LogReg AUROC"),
            ("cnn_au", "1D-CNN AUROC"),
            ("esm_au", "ESM-2 MLP AUROC"),
            ("esm_tpr5", "ESM-2 TPR@5%FPR"),
        ],
    ))
    print(f"\nsaved {out_json} (backup: {backup_json}) in {meta['elapsed_sec']:.1f}s")
    return seed_payload


def _run_dry_run() -> None:
    """Pure-Python self-tests for locked test loader, curve points, confusion matrices & Block 2 helpers."""
    print("running 11_o3_evaluate dry-run self-tests (no PyTorch)...\n")

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        seqs_t = ["M" + "ACDEFGHIKLMNPQRSTVWY" * 8 for _ in range(200)]
        seqs_l = ["M" + "VWYACDEFGHIKLMNPQRST" * 9 for _ in range(200)]
        for fname, seqs in ((_SCALE_MOD.TRANSFORMER_16K_NAME, seqs_t), (_SCALE_MOD.LSTM_16K_NAME, seqs_l)):
            with open(tdir / fname, "w", encoding="utf-8", newline="\n") as fh:
                for i, s in enumerate(seqs, 1):
                    fh.write(f">syn_{i:04d}\n{s}\n")
        manifest_path = tdir / _SCALE_MOD.MANIFEST_16K_NAME
        build_or_load_split_manifest(path=manifest_path, n_samples=200, train_frac=0.70, val_frac=0.15, seed=42)

        for mode in EVAL_MODES:
            te = load_pooled_16k_test(tdir, length_mode=mode, seed=0, shuffle=True)
            assert len(te["real_sequences"]) == len(te["ai_sequences"]) == 60
            assert len(te["labels"]) == 120
            if mode == "crop128":
                assert all(len(s) == 128 for s in te["sequences"])
            else:
                assert all(50 <= len(s) <= 499 for s in te["sequences"])
    print("  [ok] load_pooled_16k_test verified (1:1 balance in filtered & crop128)")

    rng = np.random.default_rng(0)
    yt = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    yp = np.clip(0.3 + 0.4 * yt + rng.normal(0, 0.12, size=200), 0.01, 0.99)
    res = _evaluate_block1_model(yt, yp, val_thr_fpr5=0.65, val_temp=1.2, n_boot=30, seed=0)
    assert len(res["plot_data"]["roc"]["fpr"]) == 101
    assert len(res["plot_data"]["pr"]["recall"]) == 101
    assert len(res["plot_data"]["hist"]["bin_edges"]) == 26
    cm = res["confusion_at_05"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == 200
    print("  [ok] Block 1 metrics, confusion matrices & ROC/PR/hist plot data verified")

    sample_ai = ["M" + "ACDEFGHIKLMNPQRSTVWY" * 6 for _ in range(10)]
    p_rand = perturb_sequences(sample_ai, "random", 0.2, seed=0)
    p_blos = perturb_sequences(sample_ai, "blosum62", 0.2, seed=0)
    p_trunc = perturb_sequences(sample_ai, "trunc_c", 0.5, seed=0)
    assert _perturbation_stats(sample_ai, p_rand, "random")["mean_identity"] < 0.85
    assert _perturbation_stats(sample_ai, p_blos, "blosum62")["mean_blosum62_change"] > 0.5
    assert _perturbation_stats(sample_ai, p_trunc, "trunc_c")["mean_len"] == 60.0
    print("  [ok] Block 2 perturbation helpers verified (random, blosum62, trunc_c)")
    print("\nall 11_o3_evaluate dry-run tests passed")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run SeqGuard O3 Locked Test Evaluation (Blocks 1 & 2)")
    ap.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    ap.add_argument("--ckpt-16k-dir", type=Path, default=DEFAULT_CKPT_16K_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--evasion-n-per-class", type=int, default=1000)
    ap.add_argument("--esm-batch-size", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--dry-run", action="store_true", help="run pure-Python self-tests without torch")
    args = ap.parse_args()

    if args.dry_run:
        _run_dry_run()
        return

    run_evaluation(
        samples_dir=args.samples_dir,
        ckpt_16k_dir=args.ckpt_16k_dir,
        out_json=args.out_json,
        seed=args.seed,
        evasion_n_per_class=args.evasion_n_per_class,
        esm_batch_size=args.esm_batch_size,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
