"""
SeqGuard - Frozen ESM-2 (8M) Transfer-Learning Provenance Detector.

Extracts frozen per-residue representations from Meta's pretrained
`facebook/esm2_t6_8M_UR50D` (6 layers, 8M params, d=320) via HuggingFace
`transformers`, masking out <cls>, <eos>, and <pad> tokens so only real
amino-acid positions contribute to Masked Mean + Masked Std pooling (640-d).

Trains and validates two lightweight probes strictly on `train` and `val`
(`test.fasta` remains locked until final evaluation):
  1. Linear Probe : StandardScaler + L2 LogisticRegression (C tuned on val)
  2. MLP Probe    : StandardScaler + Linear(640->128) + LN + GELU + Dropout(0.3) -> 1

Evaluates the exact same 5 configurations as the Multi-Scale 1D-CNN, logs
calibration (ECE/Brier before & after temperature scaling), 95% bootstrap CIs,
paired significance tests vs. LogReg (and vs. 1D-CNN when checkpoints exist in
--ckpt-root), and Transformer <-> LSTM cross-generator transfer.

Run on Colab GPU (~2-3 minutes total):
    python src/10_o3_esm_probe.py --run-suite --ckpt-root /content/drive/MyDrive/SeqGuard_O3/checkpoints
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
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
from o3_data import LENGTH_MODES, load_o3_dataset
from o3_models import encode_sequences_batch, load_detector as load_cnn_detector
from tokenizer import Tokenizer

# Import Step 4(a)'s k-mer extractor for exact paired comparison vs LogReg
_BASE_SPEC = importlib.util.spec_from_file_location(
    "o3_baselines_mod", Path(__file__).parent / "08_o3_baselines.py"
)
_BASE_MOD = importlib.util.module_from_spec(_BASE_SPEC)
_BASE_SPEC.loader.exec_module(_BASE_MOD)

ESM_MODEL_NAME = "facebook/esm2_t6_8M_UR50D"
ESM_DIM = 320
FEAT_DIM = ESM_DIM * 2  # mean (320) + std (320)

SUITE_RUNS = (
    ("pooled", "filtered"),
    ("transformer", "filtered"),
    ("lstm", "filtered"),
    ("pooled", "raw"),
    ("pooled", "crop128"),
)

C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
BASELINES_VAL = Path("data/processed/o3/baselines_val.json")
CNN_VAL = Path("data/processed/o3/cnn_val.json")
DEFAULT_OUT_JSON = Path("data/processed/o3/esm2_val.json")
DEFAULT_CKPT_ROOT = Path("models/o3")


def _seq_hash(seq: str) -> str:
    return hashlib.sha256(seq.encode("ascii")).hexdigest()[:24]


class ESM2FeatureExtractor:
    """Frozen ESM-2 (8M) encoder producing 640-d length-invariant (mean+std) vectors."""

    def __init__(self, model_name: str = ESM_MODEL_NAME, device: torch.device | None = None) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.cls_id = self.tokenizer.cls_token_id
        self.eos_id = self.tokenizer.eos_token_id
        self.pad_id = self.tokenizer.pad_token_id

    @torch.no_grad()
    def encode_batch(self, sequences: list[str], use_amp: bool = True) -> np.ndarray:
        """Encode a single batch into (B, 640) [mean, std] float32 embeddings."""
        enc = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=True,
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        # Keep ONLY real amino-acid positions (exclude <cls>, <eos>, and <pad>)
        residue_mask = attention_mask.bool()
        if self.cls_id is not None:
            residue_mask = residue_mask & (input_ids != self.cls_id)
        if self.eos_id is not None:
            residue_mask = residue_mask & (input_ids != self.eos_id)
        if self.pad_id is not None:
            residue_mask = residue_mask & (input_ids != self.pad_id)

        amp_enabled = use_amp and (self.device.type == "cuda")
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            hidden = out.last_hidden_state.float()  # (B, L, 320)

        m = residue_mask.unsqueeze(-1).float()       # (B, L, 1)
        counts = m.sum(dim=1).clamp(min=1.0)         # (B, 1)
        mean = (hidden * m).sum(dim=1) / counts      # (B, 320)
        sq_diff = ((hidden - mean.unsqueeze(1)) ** 2) * m
        std = torch.sqrt(sq_diff.sum(dim=1) / counts + 1e-6)  # (B, 320)
        return torch.cat([mean, std], dim=1).cpu().numpy().astype(np.float32)

    def encode_sequences(
        self,
        sequences: list[str],
        batch_size: int = 32,
        cache: dict[str, np.ndarray] | None = None,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Encode arbitrary sequences with deduplication, length-sorting & optional cache."""
        if cache is None:
            cache = {}

        missing_map: dict[str, str] = {}
        for seq in sequences:
            h = _seq_hash(seq)
            if h not in cache and h not in missing_map:
                missing_map[h] = seq

        if missing_map:
            # Sort by length to minimize <pad> tokens inside batches
            items = sorted(missing_map.items(), key=lambda kv: len(kv[1]))
            t0 = time.perf_counter()
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                feats = self.encode_batch([s for _, s in chunk], use_amp=True)
                for (h, _), vec in zip(chunk, feats):
                    cache[h] = vec
                if show_progress and (
                    (start // batch_size + 1) % 25 == 0 or start + batch_size >= len(items)
                ):
                    done = min(start + batch_size, len(items))
                    print(
                        f"  encoded {done:,}/{len(items):,} unique sequences "
                        f"({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

        return np.vstack([cache[_seq_hash(s)] for s in sequences]).astype(np.float32)


def run_extractor_selftest(extractor: ESM2FeatureExtractor) -> None:
    """Verify ESM-2 output shape, finiteness, and batch padding invariance."""
    print("running ESM-2 feature extractor self-tests...", flush=True)
    probe_short = "MKVLATGSPLACDEFGHIKLMNPQRSTVWY"
    probe_long = "ACDEFGHIKLMNPQRSTVWY" * 18

    # Evaluate in fp32 (use_amp=False) to verify strict mathematical padding invariance
    f_single = extractor.encode_batch([probe_short], use_amp=False)
    f_mixed = extractor.encode_batch([probe_short, probe_long], use_amp=False)
    assert f_single.shape == (1, FEAT_DIM) and f_mixed.shape == (2, FEAT_DIM)
    assert np.isfinite(f_mixed).all(), "ESM-2 produced non-finite features"
    max_diff = float(np.max(np.abs(f_single[0] - f_mixed[0])))
    assert max_diff < 1e-4, f"ESM-2 padding invariance failed: max_diff={max_diff}"
    print(f"  [ok] shape (N, {FEAT_DIM}), finite, batch padding invariance max_diff={max_diff:.2e}\n", flush=True)


class MLPProbe(nn.Module):
    """Lightweight regularized MLP head over standardized 640-d ESM-2 embeddings."""

    def __init__(self, in_dim: int = FEAT_DIM, hidden: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _load_cache(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    data = np.load(path, allow_pickle=False)
    keys = data["keys"]
    vecs = data["vecs"]
    return {str(k): vecs[i] for i, k in enumerate(keys)}


def _save_cache(path: Path, cache: dict[str, np.ndarray]) -> None:
    if not cache:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = np.array(list(cache.keys()), dtype="<U24")
    vecs = np.vstack([cache[k] for k in keys]).astype(np.float32)
    np.savez_compressed(path, keys=keys, vecs=vecs)


def _eval_with_ci(y_true: np.ndarray, probs: np.ndarray, n_boot: int, seed: int) -> dict:
    m = compute_binary_metrics(y_true, probs)
    m["bootstrap_ci"] = bootstrap_ci(
        y_true,
        probs,
        metric_names=("auroc", "accuracy", "f1", "ece", "brier_score"),
        n_boot=n_boot,
        seed=seed,
    )
    return m


def _load_best_logreg_c() -> dict[str, float]:
    if not BASELINES_VAL.exists():
        return {}
    data = json.loads(BASELINES_VAL.read_text(encoding="utf-8"))
    seed_key = next(iter(data["seed_results"]))
    return {
        k: float(v["models"]["logreg_1_2mer"]["best_C"])
        for k, v in data["seed_results"][seed_key].items()
    }


def _load_cnn_val_auroc_map() -> dict[str, float]:
    if not CNN_VAL.exists():
        return {}
    data = json.loads(CNN_VAL.read_text(encoding="utf-8"))
    seed_key = next(iter(data["seed_results"]))
    return {
        k: float(v["val_calibrated"]["auroc"])
        for k, v in data["seed_results"][seed_key].items()
    }


def _fit_linear_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
    n_boot: int,
    save_path: Path,
):
    """Fit StandardScaler + L2 LogReg on frozen ESM-2 features, tune C & temp on val."""
    best_pipe = None
    best_c = None
    best_logits = None
    best_key = None
    sweep = []

    for c in C_GRID:
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=float(c), max_iter=3000, random_state=int(seed), solver="lbfgs"),
        )
        pipe.fit(X_tr, y_tr)
        val_logits = pipe.decision_function(X_va)
        val_probs = sigmoid(val_logits)
        m = compute_binary_metrics(y_va, val_probs)
        sweep.append({"C": float(c), "auroc": m["auroc"], "brier_score": m["brier_score"], "ece": m["ece"]})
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
    joblib.dump({"pipeline": best_pipe, "temperature": float(temp), "threshold_fpr5": float(thr_fpr5), "best_C": best_c}, save_path)

    return {
        "pipe": best_pipe,
        "best_C": best_c,
        "temperature": float(temp),
        "threshold_fpr5": float(thr_fpr5),
        "val_probs": cal_probs,
        "val_raw": _eval_with_ci(y_va, sigmoid(best_logits), n_boot=n_boot, seed=seed),
        "val_calibrated": _eval_with_ci(y_va, cal_probs, n_boot=n_boot, seed=seed),
        "c_sweep": sweep,
        "artifact": str(save_path),
    }


def _fit_mlp_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
    n_boot: int,
    ckpt_path: Path,
    device: torch.device,
    epochs: int = 40,
    patience: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
):
    """Fit Standardized Compact MLP Probe on frozen 640-d ESM-2 embeddings."""
    seed_everything(seed)
    scaler = StandardScaler()
    Z_tr = scaler.fit_transform(X_tr).astype(np.float32)
    Z_va = scaler.transform(X_va).astype(np.float32)

    X_tr_t = torch.from_numpy(Z_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    X_va_t = torch.from_numpy(Z_va).to(device)

    model = MLPProbe(in_dim=X_tr.shape[1], hidden=128, dropout=0.3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.BCEWithLogitsLoss()

    best_key = None
    best_state = None
    best_epoch = -1
    no_improve = 0

    for ep in range(epochs):
        model.train()
        rng = np.random.default_rng(seed * 1000 + ep)
        perm = rng.permutation(len(Z_tr))
        for start in range(0, len(perm), batch_size):
            idx = torch.from_numpy(perm[start : start + batch_size]).to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(X_tr_t[idx])
            loss = crit(logits, y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(X_va_t).detach().cpu().numpy().astype(np.float64)
            va_loss = float(
                nn.functional.binary_cross_entropy_with_logits(
                    torch.tensor(va_logits), torch.tensor(y_va, dtype=torch.float64)
                ).item()
            )
        va_auroc = float(compute_binary_metrics(y_va, sigmoid(va_logits))["auroc"])
        key = (round(va_auroc, 6), -va_loss)
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        raw_logits = model(X_va_t).detach().cpu().numpy().astype(np.float64)

    temp = fit_temperature_scaling(raw_logits, y_va)
    cal_probs = apply_temperature_scaling(raw_logits, temp)
    thr_fpr5 = find_threshold_at_fpr(y_va, cal_probs, target_fpr=0.05)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "esm2_mlp_probe",
            "esm_model": ESM_MODEL_NAME,
            "in_dim": int(X_tr.shape[1]),
            "scaler_mean": scaler.mean_.astype(np.float32),
            "scaler_scale": scaler.scale_.astype(np.float32),
            "model_state": best_state,
            "temperature": float(temp),
            "threshold_fpr5": float(thr_fpr5),
            "best_epoch": int(best_epoch),
        },
        ckpt_path,
    )

    return {
        "model": model,
        "scaler": scaler,
        "best_epoch": int(best_epoch),
        "temperature": float(temp),
        "threshold_fpr5": float(thr_fpr5),
        "val_probs": cal_probs,
        "val_raw": _eval_with_ci(y_va, sigmoid(raw_logits), n_boot=n_boot, seed=seed),
        "val_calibrated": _eval_with_ci(y_va, cal_probs, n_boot=n_boot, seed=seed),
        "artifact": str(ckpt_path),
    }


def _reference_logreg_probs(
    generator: str, length_mode: str, val_seqs: list[str], seed: int, best_c_map: dict[str, float]
) -> tuple[np.ndarray, float]:
    tr0 = load_o3_dataset(generator, "train", length_mode=length_mode, real_ratio=1.0, seed=seed, epoch=0)
    X_tr = _BASE_MOD.extract_kmer_features(tr0["sequences"], include_dimers=True)
    X_va = _BASE_MOD.extract_kmer_features(val_seqs, include_dimers=True)
    c_val = best_c_map.get(f"{generator}__{length_mode}", 1.0)
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_val, max_iter=2000, random_state=seed, solver="lbfgs"),
    )
    pipe.fit(X_tr, tr0["labels"])
    return pipe.predict_proba(X_va)[:, 1], c_val


@torch.no_grad()
def _score_cnn_if_available(
    ckpt_root: Path, generator: str, length_mode: str, val_seqs: list[str], seed: int, device: torch.device
) -> np.ndarray | None:
    ckpt_path = Path(ckpt_root) / f"cnn_{generator}_{length_mode}_seed{seed}" / "best.pt"
    if not ckpt_path.exists():
        return None
    model, tok, ckpt = load_cnn_detector(ckpt_path, map_location=str(device))
    model = model.to(device)
    temp = float(ckpt["extra"].get("temperature", 1.0))
    outs = []
    for start in range(0, len(val_seqs), 64):
        ids = encode_sequences_batch(val_seqs[start : start + 64], tok).to(device)
        outs.append(model(ids).detach().cpu().numpy())
    logits = np.concatenate(outs, axis=0).astype(np.float64)
    return apply_temperature_scaling(logits, temp)


def _fmt_ci(ci_dict: dict) -> str:
    return f"{ci_dict['point']:.3f} [{ci_dict['ci_low']:.3f}, {ci_dict['ci_high']:.3f}]"


def run_suite(
    ckpt_root: Path = DEFAULT_CKPT_ROOT,
    out_json: Path = DEFAULT_OUT_JSON,
    batch_size: int = 32,
    seed: int = 0,
    n_boot: int = 1000,
) -> dict:
    """Extract frozen ESM-2 (8M) features once and evaluate all 5 suite configs."""
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"loading {ESM_MODEL_NAME} on {device} ...", flush=True)
    extractor = ESM2FeatureExtractor(ESM_MODEL_NAME, device=device)
    run_extractor_selftest(extractor)

    cache_path = Path(ckpt_root) / "esm2_8m_cache.npz"
    cache = _load_cache(cache_path)
    if cache:
        print(f"loaded {len(cache):,} cached ESM-2 embeddings from {cache_path}", flush=True)

    # Pre-load all 5 train+val splits and deduplicate feature extraction
    splits_data = {}
    all_seqs = []
    for gen, mode in SUITE_RUNS:
        tr = load_o3_dataset(gen, "train", length_mode=mode, real_ratio=1.0, seed=seed, epoch=0, shuffle=True)
        va = load_o3_dataset(gen, "val", length_mode=mode, real_ratio=1.0, seed=seed, shuffle=True)
        splits_data[(gen, mode)] = (tr, va)
        all_seqs.extend(tr["sequences"])
        all_seqs.extend(va["sequences"])

    print(f"encoding unique sequences across 5 runs (total entries={len(all_seqs):,}) ...", flush=True)
    extractor.encode_sequences(all_seqs, batch_size=batch_size, cache=cache, show_progress=True)
    _save_cache(cache_path, cache)
    print(f"saved embedding cache ({len(cache):,} unique seqs) -> {cache_path}\n", flush=True)

    best_c_map = _load_best_logreg_c()
    cnn_auroc_map = _load_cnn_val_auroc_map()

    runs_out = {}
    table_rows = []
    filtered_probes = {}

    for gen, mode in SUITE_RUNS:
        tr, va = splits_data[(gen, mode)]
        X_tr = extractor.encode_sequences(tr["sequences"], cache=cache, show_progress=False)
        X_va = extractor.encode_sequences(va["sequences"], cache=cache, show_progress=False)
        y_tr, y_va = tr["labels"], va["labels"]

        lin_path = Path(ckpt_root) / f"esm2_linear_{gen}_{mode}_seed{seed}.joblib"
        mlp_path = Path(ckpt_root) / f"esm2_mlp_{gen}_{mode}_seed{seed}" / "best.pt"

        lin = _fit_linear_probe(X_tr, y_tr, X_va, y_va, seed=seed, n_boot=n_boot, save_path=lin_path)
        mlp = _fit_mlp_probe(X_tr, y_tr, X_va, y_va, seed=seed, n_boot=n_boot, ckpt_path=mlp_path, device=device)

        # Also check 320-d mean-only Linear Probe as a clean pooling ablation
        lin_mean = _fit_linear_probe(
            X_tr[:, :ESM_DIM], y_tr, X_va[:, :ESM_DIM], y_va, seed=seed, n_boot=200,
            save_path=Path(ckpt_root) / f"esm2_linear_mean320_{gen}_{mode}_seed{seed}.joblib",
        )

        best_head = "mlp" if mlp["val_calibrated"]["auroc"] > lin["val_calibrated"]["auroc"] else "linear"
        best_res = mlp if best_head == "mlp" else lin

        lr_probs, lr_c = _reference_logreg_probs(gen, mode, va["sequences"], seed=seed, best_c_map=best_c_map)
        cmp_vs_lr = compare_models_paired(y_va, lr_probs, best_res["val_probs"], n_boot=max(n_boot, 1000), seed=seed)

        cnn_probs = _score_cnn_if_available(ckpt_root, gen, mode, va["sequences"], seed=seed, device=device)
        cmp_vs_cnn = (
            compare_models_paired(y_va, cnn_probs, best_res["val_probs"], n_boot=max(n_boot, 1000), seed=seed)
            if cnn_probs is not None else None
        )
        cnn_auroc_val = (
            float(compute_binary_metrics(y_va, cnn_probs)["auroc"])
            if cnn_probs is not None else cnn_auroc_map.get(f"{gen}__{mode}")
        )

        if mode == "filtered" and gen in ("transformer", "lstm"):
            filtered_probes[gen] = {"linear": lin, "mlp": mlp, "X_va": X_va, "y_va": y_va}

        key = f"{gen}__{mode}"
        runs_out[key] = {
            "generator": gen,
            "length_mode": mode,
            "n_train": int(len(y_tr)),
            "n_val": int(len(y_va)),
            "best_head": best_head,
            "linear_mean320_auroc": float(lin_mean["val_calibrated"]["auroc"]),
            "linear": {
                "best_C": lin["best_C"],
                "temperature": lin["temperature"],
                "threshold_fpr5": lin["threshold_fpr5"],
                "artifact": lin["artifact"],
                "val_raw": lin["val_raw"],
                "val_calibrated": lin["val_calibrated"],
            },
            "mlp": {
                "best_epoch": mlp["best_epoch"],
                "temperature": mlp["temperature"],
                "threshold_fpr5": mlp["threshold_fpr5"],
                "artifact": mlp["artifact"],
                "val_raw": mlp["val_raw"],
                "val_calibrated": mlp["val_calibrated"],
            },
            "cnn_ref_auroc": cnn_auroc_val,
            "logreg_ref_auroc": float(compute_binary_metrics(y_va, lr_probs)["auroc"]),
            "best_esm2_vs_logreg": cmp_vs_lr,
            "best_esm2_vs_cnn": cmp_vs_cnn,
        }

        best_cal = best_res["val_calibrated"]
        table_rows.append({
            "gen": gen,
            "mode": mode,
            "lr": f"{runs_out[key]['logreg_ref_auroc']:.3f}",
            "cnn": f"{cnn_auroc_val:.3f}" if cnn_auroc_val is not None else "n/a",
            "esm_lin": f"{lin['val_calibrated']['auroc']:.3f}",
            "esm_mlp": f"{mlp['val_calibrated']['auroc']:.3f}",
            "best_ci": f"{best_head}: {_fmt_ci(best_cal['bootstrap_ci']['auroc'])}",
            "acc": f"{best_cal['accuracy']:.3f}",
            "ece": f"{best_cal['ece']:.3f}",
            "p_cnn": f"{cmp_vs_cnn['auroc_p_value']:.4f}" if cmp_vs_cnn else f"lr:{cmp_vs_lr['auroc_p_value']:.4f}",
        })

    # Cross-Generator Validation Preview (`filtered`, Transformer <-> LSTM)
    cross_out = {}
    cross_rows = [
        {"model": "LogReg 1+2m", "transfer": "transformer -> lstm", "auroc_ci": "0.517 [0.448, 0.582]", "acc": "0.524"},
        {"model": "1D-CNN", "transfer": "transformer -> lstm", "auroc_ci": "0.542 [0.481, 0.612]", "acc": "0.497"},
        {"model": "LogReg 1+2m", "transfer": "lstm -> transformer", "auroc_ci": "0.503 [0.437, 0.566]", "acc": "0.513"},
        {"model": "1D-CNN", "transfer": "lstm -> transformer", "auroc_ci": "0.477 [0.414, 0.539]", "acc": "0.507"},
    ]
    for src_gen, tgt_gen in (("transformer", "lstm"), ("lstm", "transformer")):
        X_tgt = filtered_probes[tgt_gen]["X_va"]
        y_tgt = filtered_probes[tgt_gen]["y_va"]

        # Linear transfer
        lin_src = filtered_probes[src_gen]["linear"]
        lin_logits = lin_src["pipe"].decision_function(X_tgt)
        lin_probs = apply_temperature_scaling(lin_logits, lin_src["temperature"])
        m_lin = _eval_with_ci(y_tgt, lin_probs, n_boot=n_boot, seed=seed)

        # MLP transfer
        mlp_src = filtered_probes[src_gen]["mlp"]
        Z_tgt = torch.from_numpy(mlp_src["scaler"].transform(X_tgt).astype(np.float32)).to(device)
        mlp_src["model"].eval()
        with torch.no_grad():
            mlp_logits = mlp_src["model"](Z_tgt).detach().cpu().numpy().astype(np.float64)
        mlp_probs = apply_temperature_scaling(mlp_logits, mlp_src["temperature"])
        m_mlp = _eval_with_ci(y_tgt, mlp_probs, n_boot=n_boot, seed=seed)

        pair_key = f"{src_gen}_to_{tgt_gen}"
        cross_out[pair_key] = {"linear": m_lin, "mlp": m_mlp}
        cross_rows.append({
            "model": "ESM-2 Linear",
            "transfer": f"{src_gen} -> {tgt_gen}",
            "auroc_ci": _fmt_ci(m_lin["bootstrap_ci"]["auroc"]),
            "acc": f"{m_lin['accuracy']:.3f}",
        })
        cross_rows.append({
            "model": "ESM-2 MLP",
            "transfer": f"{src_gen} -> {tgt_gen}",
            "auroc_ci": _fmt_ci(m_mlp["bootstrap_ci"]["auroc"]),
            "acc": f"{m_mlp['accuracy']:.3f}",
        })

    headline_map = {"seed": seed}
    for gen, mode in SUITE_RUNS:
        k = f"{gen}__{mode}"
        bh = runs_out[k]["best_head"]
        headline_map[f"{k}_auroc"] = runs_out[k][bh]["val_calibrated"]["auroc"]
    summary = aggregate_seeds({seed: headline_map})

    meta = {
        "esm_model": ESM_MODEL_NAME,
        "pooling": "masked_mean_plus_std_640d",
        "seed": int(seed),
        "n_boot": int(n_boot),
        "device": str(device),
        "split_evaluated": "val_only",
        "note": "test.fasta remained locked throughout ESM-2 probe evaluation.",
    }

    save_eval_record(
        out_path=out_json,
        experiment="esm2_transfer_val",
        track="O3",
        metadata=meta,
        seed_results={str(seed): runs_out},
        summary=summary,
        comparisons={"cross_generator_filtered_val": cross_out},
    )
    backup_json = Path(ckpt_root) / Path(out_json).name
    if backup_json.resolve() != Path(out_json).resolve():
        save_eval_record(
            out_path=backup_json,
            experiment="esm2_transfer_val",
            track="O3",
            metadata=meta,
            seed_results={str(seed): runs_out},
            summary=summary,
            comparisons={"cross_generator_filtered_val": cross_out},
        )

    print("\n### Frozen ESM-2 (8M) vs 1D-CNN vs LogReg (`val`)\n")
    print(format_markdown_table(
        table_rows,
        [
            ("gen", "Generator"),
            ("mode", "Mode"),
            ("lr", "LogReg"),
            ("cnn", "1D-CNN"),
            ("esm_lin", "ESM2 Lin"),
            ("esm_mlp", "ESM2 MLP"),
            ("best_ci", "Best ESM-2 [95% CI]"),
            ("acc", "Acc"),
            ("ece", "ECE"),
            ("p_cnn", "p vs CNN"),
        ],
    ))

    print("\n### Cross-Generator Validation Preview (`filtered`)\n")
    print(format_markdown_table(
        cross_rows,
        [
            ("model", "Model"),
            ("transfer", "Train -> Val"),
            ("auroc_ci", "AUROC [95% CI]"),
            ("acc", "Acc"),
        ],
    ))
    print(f"\nsaved {out_json}")
    return runs_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Frozen ESM-2 (8M) Transfer-Learning Provenance Detector")
    ap.add_argument("--run-suite", action="store_true", help="Run all 5 planned ESM-2 configs")
    ap.add_argument("--ckpt-root", type=Path, default=DEFAULT_CKPT_ROOT)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    run_suite(
        ckpt_root=args.ckpt_root,
        out_json=args.out_json,
        batch_size=args.batch_size,
        seed=args.seed,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
