"""
SeqGuard - 16k+16k Data-Scaling Experiment (LogReg vs. 1D-CNN vs. ESM-2).

Retrains all three supervised O3 detector families on the scaled 16k+16k pooled
Generator A dataset (`32,000` AI sequences -> `22,400` train / `4,800` val under
an exact 70/15/15 split) across the two locked evaluation regimes:
  1. `pooled + filtered`  (50 <= len <= 499; length caps & stubs removed)
  2. `pooled + crop128`   (fixed 128-aa interior crops; exact Len-Only=0.500)

Maintains strict 1:1 Real:AI balance in both regimes, keeps `test.fasta` locked,
and evaluates BOTH:
  - Model scaling ladder at 16k+16k (`LogReg 1+2-mer` -> `1D-CNN` -> `ESM-2`)
  - Controlled `1k`-trained vs. `16k`-trained paired comparison on the EXACT
    same large `16k` validation set (reusing saved `1k` checkpoints on Drive).

Local dry-run self-test (no PyTorch required):
    python src/10b_o3_scale16k.py --dry-run

Full Colab GPU run:
    python src/10b_o3_scale16k.py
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
    fit_temperature_scaling,
    format_markdown_table,
    save_eval_record,
    seed_everything,
    sigmoid,
)
from o3_data import (
    _stable_subseed,
    apply_length_mode,
    build_or_load_split_manifest,
    get_ai_split_indices,
    load_o3_dataset,
    load_real_sequences,
    read_fasta_sequences,
)
from tokenizer import PAD, Tokenizer

# Reuse Step 4(a)'s k-mer extractor cleanly without duplicating logic
_BASE_SPEC = importlib.util.spec_from_file_location(
    "o3_baselines_mod", Path(__file__).parent / "08_o3_baselines.py"
)
_BASE_MOD = importlib.util.module_from_spec(_BASE_SPEC)
_BASE_SPEC.loader.exec_module(_BASE_MOD)

SCALE_MODES = ("filtered", "crop128")
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)

TRANSFORMER_16K_NAME = "transformer_scale16k_t1.0_seed100.fasta"
LSTM_16K_NAME = "lstm_scale16k_t1.0_seed100.fasta"
MANIFEST_16K_NAME = "o3_splits_16k.json"

DEFAULT_SAMPLES_DIR = Path("/content/drive/MyDrive/SeqGuard_O3/samples_16k")
DEFAULT_CKPT_1K_ROOT = Path("/content/drive/MyDrive/SeqGuard_O3/checkpoints")
DEFAULT_CKPT_OUT_DIR = Path("/content/drive/MyDrive/SeqGuard_O3/checkpoints_16k")
DEFAULT_OUT_JSON = Path("data/processed/o3/scale16k_val.json")

BASELINES_1K_JSON = Path("data/processed/o3/baselines_val.json")
CNN_1K_JSON = Path("data/processed/o3/cnn_val.json")
ESM2_1K_JSON = Path("data/processed/o3/esm2_val.json")


def _load_esm_module():
    """Lazy-load `src/10_o3_esm_probe.py` so `--dry-run` works without torch."""
    spec = importlib.util.spec_from_file_location(
        "o3_esm_probe_mod", Path(__file__).parent / "10_o3_esm_probe.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_pooled_16k_dataset(
    samples_dir: str | Path,
    split: str,
    length_mode: str = "filtered",
    seed: int = 0,
    epoch: int = 0,
    shuffle: bool = True,
) -> dict:
    """Load strict 1:1 balanced Real vs. Pooled-16k-AI dataset (`train` or `val` only)."""
    if split == "test":
        raise PermissionError(
            "split='test' is locked during development and model scaling."
        )
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")
    if length_mode not in SCALE_MODES:
        raise ValueError(f"length_mode must be one of {SCALE_MODES}, got {length_mode!r}")

    samples_dir = Path(samples_dir)
    t_path = samples_dir / TRANSFORMER_16K_NAME
    l_path = samples_dir / LSTM_16K_NAME
    manifest_path = samples_dir / MANIFEST_16K_NAME

    for p in (t_path, l_path):
        if not p.exists():
            raise FileNotFoundError(f"16k sample FASTA not found: {p}")

    t_seqs = read_fasta_sequences(t_path)
    l_seqs = read_fasta_sequences(l_path)
    if len(t_seqs) != len(l_seqs):
        raise ValueError(
            f"Expected equal sample counts for Transformer ({len(t_seqs)}) and LSTM ({len(l_seqs)})"
        )
    n_per_gen = len(t_seqs)
    manifest = build_or_load_split_manifest(
        path=manifest_path, n_samples=n_per_gen, train_frac=0.70, val_frac=0.15, seed=42
    )
    idx = get_ai_split_indices(n_per_gen, split=split, manifest=manifest)
    raw_ai = [t_seqs[i] for i in idx] + [l_seqs[i] for i in idx]
    ai_seqs = apply_length_mode(raw_ai, length_mode=length_mode)

    real_pool = load_real_sequences(split, length_mode=length_mode)
    if len(ai_seqs) > len(real_pool):
        raise RuntimeError(
            f"1:1 balance violated in {split}/{length_mode}: "
            f"ai={len(ai_seqs)} > real_pool={len(real_pool)}"
        )

    draw_epoch = int(epoch) if split == "train" else 0
    rng = np.random.default_rng(
        _stable_subseed("scale16k_real", split, length_mode, seed, draw_epoch)
    )
    chosen = rng.choice(len(real_pool), size=len(ai_seqs), replace=False)
    real_seqs = [real_pool[int(i)] for i in sorted(chosen)]

    sequences = real_seqs + ai_seqs
    labels = np.array([0] * len(real_seqs) + [1] * len(ai_seqs), dtype=np.int64)

    if shuffle and len(sequences) > 1:
        shuf_epoch = int(epoch) if split == "train" else 0
        rng_shuf = np.random.default_rng(
            _stable_subseed("scale16k_shuf", split, length_mode, seed, shuf_epoch)
        )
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


def _eval_with_ci(y_true: np.ndarray, probs: np.ndarray, threshold: float, n_boot: int, seed: int) -> dict:
    m = compute_binary_metrics(y_true, probs, threshold=threshold)
    m["bootstrap_ci"] = bootstrap_ci(
        y_true,
        probs,
        metric_names=("auroc", "accuracy", "f1", "ece", "brier_score"),
        n_boot=n_boot,
        seed=seed,
    )
    return m


def _fmt_ci(ci_dict: dict) -> str:
    return f"{ci_dict['point']:.3f} [{ci_dict['ci_low']:.3f}, {ci_dict['ci_high']:.3f}]"


def _load_1k_headline_ref() -> dict:
    """Read original `1k/gen` validation headline metrics & tuned LogReg C from saved JSONs."""
    refs: dict[str, dict] = {mode: {} for mode in SCALE_MODES}

    if BASELINES_1K_JSON.exists():
        d = json.loads(BASELINES_1K_JSON.read_text(encoding="utf-8"))
        sr = d["seed_results"][next(iter(d["seed_results"]))]
        for mode in SCALE_MODES:
            cfg = sr.get(f"pooled__{mode}")
            if cfg:
                lr = cfg["models"]["logreg_1_2mer"]
                lr_val = lr["val"]
                refs[mode]["logreg_1_2mer"] = {
                    "best_C": float(lr["best_C"]),
                    "orig_1k_val_auroc": float(lr_val["auroc"]),
                    "orig_1k_val_acc": float(lr_val["accuracy"]),
                    "orig_1k_val_ece": float(lr_val["ece"]),
                }

    if CNN_1K_JSON.exists():
        d = json.loads(CNN_1K_JSON.read_text(encoding="utf-8"))
        sr = d["seed_results"][next(iter(d["seed_results"]))]
        for mode in SCALE_MODES:
            cfg = sr.get(f"pooled__{mode}")
            if cfg:
                cal = cfg["val_calibrated"]
                refs[mode]["cnn_multiscale"] = {
                    "orig_1k_val_auroc": float(cal["auroc"]),
                    "orig_1k_val_acc": float(cal["accuracy"]),
                    "orig_1k_val_ece": float(cal["ece"]),
                }

    if ESM2_1K_JSON.exists():
        d = json.loads(ESM2_1K_JSON.read_text(encoding="utf-8"))
        sr = d["seed_results"][next(iter(d["seed_results"]))]
        for mode in SCALE_MODES:
            cfg = sr.get(f"pooled__{mode}")
            if cfg:
                for head in ("linear", "mlp"):
                    cal = cfg[head]["val_calibrated"]
                    refs[mode][f"esm2_{head}"] = {
                        "orig_1k_val_auroc": float(cal["auroc"]),
                        "orig_1k_val_acc": float(cal["accuracy"]),
                        "orig_1k_val_ece": float(cal["ece"]),
                    }
    return refs


def _fit_logreg_16k(
    tr_seqs: list[str],
    y_tr: np.ndarray,
    va_seqs: list[str],
    y_va: np.ndarray,
    seed: int,
    n_boot: int,
    save_path: Path,
) -> dict:
    """Fit & temperature-calibrate 1+2-mer LogReg on 16k+16k features."""
    t0 = time.perf_counter()
    X_tr = _BASE_MOD.extract_kmer_features(tr_seqs, include_dimers=True)
    X_va = _BASE_MOD.extract_kmer_features(va_seqs, include_dimers=True)

    best_pipe = None
    best_c = None
    best_logits = None
    best_key = None
    for c in C_GRID:
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=float(c), max_iter=2000, random_state=int(seed), solver="lbfgs"),
        )
        pipe.fit(X_tr, y_tr)
        val_logits = pipe.decision_function(X_va)
        val_probs = sigmoid(val_logits)
        m = compute_binary_metrics(y_va, val_probs)
        key = (round(float(m["auroc"]), 12), -float(m["brier_score"]))
        if best_key is None or key > best_key:
            best_key = key
            best_pipe = pipe
            best_c = float(c)
            best_logits = val_logits

    temp = fit_temperature_scaling(best_logits, y_va)
    cal_probs = apply_temperature_scaling(best_logits, temp)
    thr_fpr5 = find_threshold_at_fpr(y_va, cal_probs, target_fpr=0.05)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": best_pipe, "temperature": float(temp), "threshold_fpr5": float(thr_fpr5), "best_C": best_c},
        save_path,
    )

    return {
        "best_C": best_c,
        "temperature": float(temp),
        "threshold_fpr5": float(thr_fpr5),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "artifact": str(save_path),
        "val_probs": cal_probs,
        "val_raw": _eval_with_ci(y_va, sigmoid(best_logits), threshold=0.5, n_boot=n_boot, seed=seed),
        "val_calibrated": _eval_with_ci(y_va, cal_probs, threshold=0.5, n_boot=n_boot, seed=seed),
        "X_va_kmer": X_va,
    }


def _train_cnn_16k(
    samples_dir: Path,
    length_mode: str,
    va_seqs: list[str],
    y_va: np.ndarray,
    ckpt_path: Path,
    epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
    n_boot: int,
    device,
    force: bool = False,
) -> dict:
    """Train, early-stop, and calibrate Option A MultiScale1DCNN on 16k+16k."""
    import torch
    import torch.nn as nn
    from o3_models import (
        MultiScale1DCNN,
        count_parameters,
        encode_sequences_batch,
        load_detector,
        save_detector,
    )

    t0 = time.perf_counter()
    seed_everything(seed)
    tok = Tokenizer("residue")

    def _predict_cnn_logits(m, seqs: list[str], bsz: int = 128) -> np.ndarray:
        m.eval()
        outs = []
        with torch.no_grad():
            for start in range(0, len(seqs), bsz):
                ids = encode_sequences_batch(seqs[start : start + bsz], tok).to(device)
                outs.append(m(ids).detach().cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float64)

    if ckpt_path.exists() and not force:
        best_model, _, ckpt = load_detector(ckpt_path, map_location=str(device))
        extra = ckpt.get("extra", {})
        if extra.get("temperature") is not None:
            best_model = best_model.to(device)
            temp = float(extra["temperature"])
            thr_fpr5 = float(extra.get("threshold_fpr5", 0.5))
            raw_logits = _predict_cnn_logits(best_model, va_seqs)
            raw_probs = sigmoid(raw_logits)
            cal_probs = apply_temperature_scaling(raw_logits, temp)
            history = list(extra.get("history", []))
            print(
                f"\n[pooled-16k | {length_mode}] [resume] loaded existing calibrated CNN from {ckpt_path} "
                f"(best_ep={extra.get('best_epoch', -1)}, T={temp:.3f})",
                flush=True,
            )
            return {
                "n_params": int(count_parameters(best_model)),
                "best_epoch": int(extra.get("best_epoch", -1)),
                "epochs_run": len(history),
                "temperature": temp,
                "threshold_fpr5": thr_fpr5,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "artifact": str(ckpt_path),
                "val_probs": cal_probs,
                "val_raw": _eval_with_ci(y_va, raw_probs, threshold=0.5, n_boot=n_boot, seed=seed),
                "val_calibrated": _eval_with_ci(y_va, cal_probs, threshold=0.5, n_boot=n_boot, seed=seed),
                "history": history,
            }

    model = MultiScale1DCNN(vocab_size=len(tok), pad_id=tok.stoi[PAD]).to(device)
    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)
    criterion = nn.BCEWithLogitsLoss()

    best_key = None
    best_epoch = -1
    no_improve = 0
    history = []

    print(
        f"\n[pooled-16k | {length_mode}] training MultiScale1DCNN ({n_params:,} params) on {device} ...",
        flush=True,
    )
    for ep in range(epochs):
        tr_ds = load_pooled_16k_dataset(
            samples_dir, split="train", length_mode=length_mode, seed=seed, epoch=ep, shuffle=True
        )
        tr_seqs = tr_ds["sequences"]
        y_tr = tr_ds["labels"]

        model.train()
        rng = np.random.default_rng(seed * 1000 + ep)
        order = rng.permutation(len(tr_seqs))
        ep_loss_sum = 0.0
        n_seen = 0

        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            batch_seqs = [tr_seqs[int(i)] for i in batch_idx]
            yb = torch.tensor(y_tr[batch_idx], dtype=torch.float32, device=device)
            xb = encode_sequences_batch(batch_seqs, tok).to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            ep_loss_sum += float(loss.item()) * len(batch_idx)
            n_seen += len(batch_idx)

        scheduler.step()
        train_loss = ep_loss_sum / max(1, n_seen)
        val_logits = _predict_cnn_logits(model, va_seqs)
        val_probs = sigmoid(val_logits)
        val_loss = float(
            nn.functional.binary_cross_entropy_with_logits(
                torch.tensor(val_logits, dtype=torch.float64),
                torch.tensor(y_va, dtype=torch.float64),
            ).item()
        )
        val_m = compute_binary_metrics(y_va, val_probs)
        val_auroc = float(val_m["auroc"])
        history.append({
            "epoch": ep + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auroc": val_auroc,
            "val_acc": float(val_m["accuracy"]),
        })

        key = (round(val_auroc, 6), -val_loss)
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = ep + 1
            no_improve = 0
            save_detector(
                ckpt_path,
                model,
                extra={
                    "generator": "pooled_scale16k",
                    "length_mode": length_mode,
                    "seed": int(seed),
                    "best_epoch": best_epoch,
                    "val_auroc": val_auroc,
                },
            )
        else:
            no_improve += 1

        if (ep + 1) % 5 == 0 or no_improve == 0:
            print(
                f"  ep {ep + 1:2d}/{epochs}  train_loss={train_loss:.4f}  "
                f"val_loss={val_loss:.4f}  val_auroc={val_auroc:.4f}"
                + ("  [best]" if no_improve == 0 else ""),
                flush=True,
            )

        if no_improve >= patience:
            print(f"  early stopping at epoch {ep + 1} (best epoch {best_epoch})", flush=True)
            break

    best_model, _, _ = load_detector(ckpt_path, map_location=str(device))
    best_model = best_model.to(device)
    raw_logits = _predict_cnn_logits(best_model, va_seqs)
    raw_probs = sigmoid(raw_logits)
    temp = fit_temperature_scaling(raw_logits, y_va)
    cal_probs = apply_temperature_scaling(raw_logits, temp)
    thr_fpr5 = find_threshold_at_fpr(y_va, cal_probs, target_fpr=0.05)

    save_detector(
        ckpt_path,
        best_model,
        extra={
            "generator": "pooled_scale16k",
            "length_mode": length_mode,
            "seed": int(seed),
            "best_epoch": best_epoch,
            "temperature": float(temp),
            "threshold_fpr5": float(thr_fpr5),
            "history": history,
        },
    )

    return {
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "epochs_run": len(history),
        "temperature": float(temp),
        "threshold_fpr5": float(thr_fpr5),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "artifact": str(ckpt_path),
        "val_probs": cal_probs,
        "val_raw": _eval_with_ci(y_va, raw_probs, threshold=0.5, n_boot=n_boot, seed=seed),
        "val_calibrated": _eval_with_ci(y_va, cal_probs, threshold=0.5, n_boot=n_boot, seed=seed),
        "history": history,
    }


def _score_1k_baselines_and_ckpts(
    mode: str,
    va_seqs_16k: list[str],
    X_va_kmer: np.ndarray,
    X_va_esm: np.ndarray,
    ckpt_1k_root: Path,
    refs_1k: dict,
    seed: int,
    device,
    esm_mod,
) -> dict[str, np.ndarray | None]:
    """Score the already-trained 1k/gen models on the exact same 16k validation split."""
    import torch
    from o3_models import encode_sequences_batch, load_detector

    scores: dict[str, np.ndarray | None] = {}

    # 1. LogReg 1+2-mer (refit deterministically on exact 1k pooled train epoch=0)
    tr_1k = load_o3_dataset("pooled", "train", length_mode=mode, real_ratio=1.0, seed=seed, epoch=0)
    X_tr_1k = _BASE_MOD.extract_kmer_features(tr_1k["sequences"], include_dimers=True)
    c_1k = refs_1k.get(mode, {}).get("logreg_1_2mer", {}).get("best_C", 1.0)
    lr_pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=float(c_1k), max_iter=2000, random_state=int(seed), solver="lbfgs"),
    )
    lr_pipe.fit(X_tr_1k, tr_1k["labels"])
    scores["logreg_1_2mer"] = lr_pipe.predict_proba(X_va_kmer)[:, 1]

    # 2. 1k Multi-Scale 1D-CNN checkpoint
    cnn_ckpt = Path(ckpt_1k_root) / f"cnn_pooled_{mode}_seed{seed}" / "best.pt"
    if cnn_ckpt.exists():
        cnn_model, tok, ckpt = load_detector(cnn_ckpt, map_location=str(device))
        cnn_model = cnn_model.to(device)
        cnn_model.eval()
        temp = float(ckpt["extra"].get("temperature", 1.0))
        outs = []
        with torch.no_grad():
            for start in range(0, len(va_seqs_16k), 128):
                ids = encode_sequences_batch(va_seqs_16k[start : start + 128], tok).to(device)
                outs.append(cnn_model(ids).detach().cpu().numpy())
        scores["cnn_multiscale"] = apply_temperature_scaling(np.concatenate(outs, axis=0), temp)
    else:
        print(f"  [warn] 1k CNN checkpoint not found: {cnn_ckpt}", flush=True)
        scores["cnn_multiscale"] = None

    # 3. 1k ESM-2 Linear probe
    lin_ckpt = Path(ckpt_1k_root) / f"esm2_linear_pooled_{mode}_seed{seed}.joblib"
    if lin_ckpt.exists():
        art = joblib.load(lin_ckpt)
        logits = art["pipeline"].decision_function(X_va_esm)
        scores["esm2_linear"] = apply_temperature_scaling(logits, float(art.get("temperature", 1.0)))
    else:
        print(f"  [warn] 1k ESM-2 Linear probe not found: {lin_ckpt}", flush=True)
        scores["esm2_linear"] = None

    # 4. 1k ESM-2 MLP probe
    mlp_ckpt = Path(ckpt_1k_root) / f"esm2_mlp_pooled_{mode}_seed{seed}" / "best.pt"
    if mlp_ckpt.exists():
        ckpt = torch.load(mlp_ckpt, map_location=device, weights_only=False)
        probe = esm_mod.MLPProbe(in_dim=int(ckpt["in_dim"]), hidden=128, dropout=0.3).to(device)
        probe.load_state_dict(ckpt["model_state"])
        probe.eval()
        mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
        scale = np.where(np.asarray(ckpt["scaler_scale"], dtype=np.float32) == 0, 1.0, ckpt["scaler_scale"])
        Z = ((X_va_esm - mean) / scale).astype(np.float32)
        with torch.no_grad():
            logits = probe(torch.from_numpy(Z).to(device)).detach().cpu().numpy().astype(np.float64)
        scores["esm2_mlp"] = apply_temperature_scaling(logits, float(ckpt.get("temperature", 1.0)))
    else:
        print(f"  [warn] 1k ESM-2 MLP checkpoint not found: {mlp_ckpt}", flush=True)
        scores["esm2_mlp"] = None

    return scores


def run_scaling_suite(
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    ckpt_1k_root: Path = DEFAULT_CKPT_1K_ROOT,
    ckpt_out_dir: Path = DEFAULT_CKPT_OUT_DIR,
    out_json: Path = DEFAULT_OUT_JSON,
    seed: int = 0,
    cnn_epochs: int = 20,
    cnn_patience: int = 6,
    cnn_batch_size: int = 64,
    esm_batch_size: int = 64,
    n_boot: int = 1000,
    force: bool = False,
) -> dict:
    """Run 16k+16k training + validation across pooled filtered and crop128."""
    import torch
    from o3_models import run_self_tests as run_cnn_selftests

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 16k+16k scaling suite on {device} (samples={samples_dir}) ...", flush=True)

    run_cnn_selftests()

    esm_mod = _load_esm_module()
    extractor = esm_mod.ESM2FeatureExtractor(esm_mod.ESM_MODEL_NAME, device=device)
    esm_mod.run_extractor_selftest(extractor)

    ckpt_out_dir = Path(ckpt_out_dir)
    ckpt_out_dir.mkdir(parents=True, exist_ok=True)
    cache_16k = ckpt_out_dir / "esm2_8m_cache_16k.npz"
    cache_1k = Path(ckpt_1k_root) / "esm2_8m_cache.npz"
    if cache_16k.exists():
        cache = esm_mod._load_cache(cache_16k)
        print(f"Loaded {len(cache):,} cached ESM-2 embeddings from {cache_16k}", flush=True)
    elif cache_1k.exists():
        cache = esm_mod._load_cache(cache_1k)
        print(f"Seeded {len(cache):,} cached ESM-2 embeddings from {cache_1k}", flush=True)
    else:
        cache = {}

    # Load all datasets once and batch-encode unique strings with ESM-2
    datasets: dict[str, tuple[dict, dict]] = {}
    all_seqs: list[str] = []
    for mode in SCALE_MODES:
        tr0 = load_pooled_16k_dataset(
            samples_dir, split="train", length_mode=mode, seed=seed, epoch=0, shuffle=True
        )
        va = load_pooled_16k_dataset(
            samples_dir, split="val", length_mode=mode, seed=seed, epoch=0, shuffle=True
        )
        datasets[mode] = (tr0, va)
        all_seqs.extend(tr0["sequences"])
        all_seqs.extend(va["sequences"])

    print(f"Encoding unique sequences with ESM-2 across both modes (entries={len(all_seqs):,}) ...", flush=True)
    extractor.encode_sequences(all_seqs, batch_size=esm_batch_size, cache=cache, show_progress=True)
    esm_mod._save_cache(cache_16k, cache)
    print(f"Saved ESM-2 cache ({len(cache):,} unique sequences) -> {cache_16k}\n", flush=True)

    refs_1k = _load_1k_headline_ref()
    runs_out: dict[str, dict] = {}
    ladder_rows: list[dict] = []
    scaling_rows: list[dict] = []

    for mode in SCALE_MODES:
        tr0, va = datasets[mode]
        tr_seqs, y_tr = tr0["sequences"], tr0["labels"]
        va_seqs, y_va = va["sequences"], va["labels"]
        print(
            f"\n=== MODE: pooled + {mode} | train n={len(y_tr):,} (1:1) | val n={len(y_va):,} (1:1) ===",
            flush=True,
        )

        # 1. LogReg 1+2-mer
        lr_res = _fit_logreg_16k(
            tr_seqs,
            y_tr,
            va_seqs,
            y_va,
            seed=seed,
            n_boot=n_boot,
            save_path=ckpt_out_dir / f"logreg_pooled_{mode}_scale16k_seed{seed}.joblib",
        )
        lr_probs = lr_res.pop("val_probs")
        X_va_kmer = lr_res.pop("X_va_kmer")

        # 2. Multi-Scale 1D-CNN
        cnn_res = _train_cnn_16k(
            samples_dir=samples_dir,
            length_mode=mode,
            va_seqs=va_seqs,
            y_va=y_va,
            ckpt_path=ckpt_out_dir / f"cnn_pooled_{mode}_scale16k_seed{seed}" / "best.pt",
            epochs=cnn_epochs,
            patience=cnn_patience,
            batch_size=cnn_batch_size,
            seed=seed,
            n_boot=n_boot,
            device=device,
            force=force,
        )
        cnn_probs = cnn_res.pop("val_probs")

        # 3. Frozen ESM-2 (Linear + MLP)
        X_tr_esm = extractor.encode_sequences(tr_seqs, cache=cache, show_progress=False)
        X_va_esm = extractor.encode_sequences(va_seqs, cache=cache, show_progress=False)

        lin_raw = esm_mod._fit_linear_probe(
            X_tr_esm,
            y_tr,
            X_va_esm,
            y_va,
            seed=seed,
            n_boot=n_boot,
            save_path=ckpt_out_dir / f"esm2_linear_pooled_{mode}_scale16k_seed{seed}.joblib",
        )
        lin_probs = lin_raw.pop("val_probs")
        lin_raw.pop("pipe", None)

        mlp_raw = esm_mod._fit_mlp_probe(
            X_tr_esm,
            y_tr,
            X_va_esm,
            y_va,
            seed=seed,
            n_boot=n_boot,
            ckpt_path=ckpt_out_dir / f"esm2_mlp_pooled_{mode}_scale16k_seed{seed}" / "best.pt",
            device=device,
            epochs=40,
            patience=10,
            batch_size=256,
        )
        mlp_probs = mlp_raw.pop("val_probs")
        mlp_raw.pop("model", None)
        mlp_raw.pop("scaler", None)

        # Within-16k model ladder paired comparisons
        within_cmp = {
            "cnn_vs_logreg": compare_models_paired(y_va, lr_probs, cnn_probs, n_boot=n_boot, seed=seed),
            "esm2_mlp_vs_cnn": compare_models_paired(y_va, cnn_probs, mlp_probs, n_boot=n_boot, seed=seed),
            "esm2_mlp_vs_logreg": compare_models_paired(y_va, lr_probs, mlp_probs, n_boot=n_boot, seed=seed),
        }

        # Controlled 1k-trained vs 16k-trained paired comparison on the exact same 16k val split
        scores_1k = _score_1k_baselines_and_ckpts(
            mode=mode,
            va_seqs_16k=va_seqs,
            X_va_kmer=X_va_kmer,
            X_va_esm=X_va_esm,
            ckpt_1k_root=ckpt_1k_root,
            refs_1k=refs_1k,
            seed=seed,
            device=device,
            esm_mod=esm_mod,
        )

        probs_16k_map = {
            "logreg_1_2mer": lr_probs,
            "cnn_multiscale": cnn_probs,
            "esm2_linear": lin_probs,
            "esm2_mlp": mlp_probs,
        }
        models_16k_res = {
            "logreg_1_2mer": lr_res,
            "cnn_multiscale": cnn_res,
            "esm2_linear": lin_raw,
            "esm2_mlp": mlp_raw,
        }

        scaling_cmp = {}
        for m_name, m_label in (
            ("logreg_1_2mer", "LogReg 1+2-mer"),
            ("cnn_multiscale", "1D-CNN (191K)"),
            ("esm2_linear", "ESM-2 Linear"),
            ("esm2_mlp", "ESM-2 MLP"),
        ):
            cal_16 = models_16k_res[m_name]["val_calibrated"]
            tpr5 = cal_16["tpr_at_target_fpr"]
            ladder_rows.append({
                "mode": mode,
                "model": m_label,
                "auroc_ci": _fmt_ci(cal_16["bootstrap_ci"]["auroc"]),
                "acc": f"{cal_16['accuracy']:.3f}",
                "f1": f"{cal_16['f1']:.3f}",
                "ece": f"{cal_16['ece']:.3f}",
                "tpr5": f"{tpr5:.3f}" if tpr5 is not None else "n/a",
            })

            orig_1k = refs_1k.get(mode, {}).get(m_name, {}).get("orig_1k_val_auroc")
            p1k = scores_1k.get(m_name)
            p16 = probs_16k_map[m_name]
            if p1k is not None:
                m_1k_on_16 = _eval_with_ci(y_va, p1k, threshold=0.5, n_boot=n_boot, seed=seed)
                paired = compare_models_paired(y_va, p1k, p16, n_boot=n_boot, seed=seed)
                scaling_cmp[m_name] = {
                    "orig_1k_val_auroc": orig_1k,
                    "model_1k_on_16k_val": m_1k_on_16,
                    "paired_16k_vs_1k": paired,
                }
                scaling_rows.append({
                    "mode": mode,
                    "model": m_label,
                    "orig_1k": f"{orig_1k:.3f}" if orig_1k is not None else "n/a",
                    "m1k_16val": _fmt_ci(m_1k_on_16["bootstrap_ci"]["auroc"]),
                    "m16k_16val": _fmt_ci(cal_16["bootstrap_ci"]["auroc"]),
                    "delta": f"{paired['delta_auroc']:+.3f} [{paired['delta_auroc_ci_low']:+.3f}, {paired['delta_auroc_ci_high']:+.3f}]",
                    "pval": f"{paired['auroc_p_value']:.4f}",
                })
            else:
                scaling_cmp[m_name] = {
                    "orig_1k_val_auroc": orig_1k,
                    "model_1k_on_16k_val": None,
                    "paired_16k_vs_1k": None,
                }
                scaling_rows.append({
                    "mode": mode,
                    "model": m_label,
                    "orig_1k": f"{orig_1k:.3f}" if orig_1k is not None else "n/a",
                    "m1k_16val": "missing ckpt",
                    "m16k_16val": _fmt_ci(cal_16["bootstrap_ci"]["auroc"]),
                    "delta": "n/a",
                    "pval": "n/a",
                })

        runs_out[f"pooled__{mode}"] = {
            "generator": "pooled_scale16k",
            "length_mode": mode,
            "n_train": int(len(y_tr)),
            "n_val": int(len(y_va)),
            "n_real_train_pool": int(tr0["n_real_pool"]),
            "n_real_val_pool": int(va["n_real_pool"]),
            "models": models_16k_res,
            "within_16k_comparisons": within_cmp,
            "scaling_1k_vs_16k": scaling_cmp,
        }

    headline_map = {"seed": seed}
    for mode in SCALE_MODES:
        ms = runs_out[f"pooled__{mode}"]["models"]
        for m_name in ("logreg_1_2mer", "cnn_multiscale", "esm2_linear", "esm2_mlp"):
            headline_map[f"{mode}_{m_name}_auroc"] = ms[m_name]["val_calibrated"]["auroc"]
    summary = aggregate_seeds({seed: headline_map})

    meta = {
        "samples_dir": str(samples_dir),
        "n_per_generator": 16000,
        "split_scheme": "70/15/15 (o3_splits_16k.json)",
        "real_ai_ratio": "1:1",
        "seed": int(seed),
        "n_boot": int(n_boot),
        "device": str(device),
        "split_evaluated": "val_only",
        "note": "test.fasta remained strictly locked throughout the 16k+16k scaling evaluation.",
    }

    save_eval_record(
        out_path=out_json,
        experiment="scale16k_val",
        track="O3",
        metadata=meta,
        seed_results={str(seed): runs_out},
        summary=summary,
        comparisons={},
    )
    backup_json = ckpt_out_dir / Path(out_json).name
    if backup_json.resolve() != Path(out_json).resolve():
        save_eval_record(
            out_path=backup_json,
            experiment="scale16k_val",
            track="O3",
            metadata=meta,
            seed_results={str(seed): runs_out},
            summary=summary,
            comparisons={},
        )

    print("\n### 16k + 16k Model Ladder (`val`)\n")
    print(format_markdown_table(
        ladder_rows,
        [
            ("mode", "Mode"),
            ("model", "Model"),
            ("auroc_ci", "AUROC [95% CI]"),
            ("acc", "Acc"),
            ("f1", "F1"),
            ("ece", "ECE"),
            ("tpr5", "TPR@5%FPR"),
        ],
    ))

    print("\n### Data-Scaling Effect (`1k/gen` vs. `16k/gen` on Exact Same `16k` Val Set)\n")
    print(format_markdown_table(
        scaling_rows,
        [
            ("mode", "Mode"),
            ("model", "Model"),
            ("orig_1k", "Orig 1k Val"),
            ("m1k_16val", "1k-Model -> 16k Val"),
            ("m16k_16val", "16k-Model -> 16k Val"),
            ("delta", "Delta AUROC [95% CI]"),
            ("pval", "Paired p"),
        ],
    ))
    print(f"\nsaved {out_json} (backup: {backup_json})")
    return runs_out


def _run_dry_run() -> None:
    """Pure-Python verification of imports, 1k references, and 16k 1:1 loader logic."""
    print("running 10b_o3_scale16k dry-run self-tests (no PyTorch)...\n")

    # 1. Check k-mer extractor & 1k ref reader
    x = _BASE_MOD.extract_kmer_features(["MKVLATGSPL", "ACDEFGHIKLMNPQRSTVWY"])
    assert x.shape == (2, 420), f"expected (2, 420), got {x.shape}"
    refs = _load_1k_headline_ref()
    print(f"  [ok] k-mer shape {x.shape}; loaded 1k refs for modes: { {k: list(v) for k, v in refs.items()} }")

    # 2. Check load_pooled_16k_dataset on synthetic FASTAs cleanly (train/val + test lock)
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        seqs_t = ["M" + "ACDEFGHIKLMNPQRSTVWY" * 8 for _ in range(200)]
        seqs_l = ["M" + "VWYACDEFGHIKLMNPQRST" * 9 for _ in range(200)]
        for fname, seqs in ((TRANSFORMER_16K_NAME, seqs_t), (LSTM_16K_NAME, seqs_l)):
            with open(tdir / fname, "w", encoding="utf-8", newline="\n") as fh:
                for i, s in enumerate(seqs, 1):
                    fh.write(f">syn_{i:04d}\n{s}\n")

        try:
            load_pooled_16k_dataset(tdir, "test", "filtered")
            raise AssertionError("expected PermissionError on split='test'")
        except PermissionError:
            pass

        for mode in SCALE_MODES:
            tr0 = load_pooled_16k_dataset(tdir, "train", mode, seed=0, epoch=0, shuffle=False)
            tr1 = load_pooled_16k_dataset(tdir, "train", mode, seed=0, epoch=1, shuffle=False)
            va0 = load_pooled_16k_dataset(tdir, "val", mode, seed=0, epoch=0, shuffle=False)
            va1 = load_pooled_16k_dataset(tdir, "val", mode, seed=0, epoch=1, shuffle=False)
            assert len(tr0["real_sequences"]) == len(tr0["ai_sequences"]) == 280
            assert len(va0["real_sequences"]) == len(va0["ai_sequences"]) == 60
            assert tr0["real_sequences"] != tr1["real_sequences"], "train Real did not refresh per epoch"
            assert va0["real_sequences"] == va1["real_sequences"], "val Real changed across epochs"
            if mode == "crop128":
                assert all(len(s) == 128 for s in tr0["sequences"] + va0["sequences"])
            else:
                assert all(50 <= len(s) <= 499 for s in tr0["sequences"] + va0["sequences"])

    print("  [ok] load_pooled_16k_dataset verified (test guard, 1:1 ratio, epoch refresh, filtered & crop128)")

    # 3. Check paired comparison + metric table key formatting cleanly
    rng_syn = np.random.default_rng(0)
    y_syn = np.array([0] * 40 + [1] * 40, dtype=np.int64)
    p_a = np.clip(0.35 + 0.3 * y_syn + rng_syn.normal(0, 0.12, size=80), 0.01, 0.99)
    p_b = np.clip(0.25 + 0.5 * y_syn + rng_syn.normal(0, 0.10, size=80), 0.01, 0.99)
    ev = _eval_with_ci(y_syn, p_b, threshold=0.5, n_boot=20, seed=0)
    pr = compare_models_paired(y_syn, p_a, p_b, n_boot=20, seed=0)
    _ = f"{ev['tpr_at_target_fpr']:.3f} | {_fmt_ci(ev['bootstrap_ci']['auroc'])}"
    _ = f"{pr['delta_auroc']:+.3f} [{pr['delta_auroc_ci_low']:+.3f}, {pr['delta_auroc_ci_high']:+.3f}] p={pr['auroc_p_value']:.4f}"
    print("  [ok] paired comparison and summary table key formatting verified")
    print("\nall 10b_o3_scale16k dry-run tests passed")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 16k+16k data-scaling experiment across LogReg, 1D-CNN, and ESM-2")
    ap.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    ap.add_argument("--ckpt-1k-root", type=Path, default=DEFAULT_CKPT_1K_ROOT)
    ap.add_argument("--ckpt-out-dir", type=Path, default=DEFAULT_CKPT_OUT_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cnn-epochs", type=int, default=20)
    ap.add_argument("--cnn-patience", type=int, default=6)
    ap.add_argument("--cnn-batch-size", type=int, default=64)
    ap.add_argument("--esm-batch-size", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--force", action="store_true", help="retrain CNN checkpoints even if already saved")
    ap.add_argument("--dry-run", action="store_true", help="run pure-Python self-tests without torch")
    args = ap.parse_args()

    if args.dry_run:
        _run_dry_run()
        return

    run_scaling_suite(
        samples_dir=args.samples_dir,
        ckpt_1k_root=args.ckpt_1k_root,
        ckpt_out_dir=args.ckpt_out_dir,
        out_json=args.out_json,
        seed=args.seed,
        cnn_epochs=args.cnn_epochs,
        cnn_patience=args.cnn_patience,
        cnn_batch_size=args.cnn_batch_size,
        esm_batch_size=args.esm_batch_size,
        n_boot=args.n_boot,
        force=args.force,
    )


if __name__ == "__main__":
    main()
