"""
SeqGuard - Locked Test Block 3: Bidirectional Cross-Generator Generalization.

Tests whether provenance detectors trained on one generator family catch unseen
samples from a completely different generator family on locked `test.fasta`
(`filtered`, 50 <= len <= 499) with zero test-set threshold tuning:

  Arm 1 (A -> A & A -> B Zero-Shot):
    Uses the frozen `16k + 16k` Generator A suite (`checkpoints_16k/`) on
    locked `16k` A `test` and Person 2's Baseline Diffusion B `test` slice.
  Arm 2 (Train on B -> Evaluate B -> B & Reverse Zero-Shot B -> A):
    Trains LogReg `1+2-mer`, `1D-CNN (191K)`, `ESM-2 Linear`, and `ESM-2 MLP`
    strictly on Baseline Diffusion B `train`/`val` (70/15/15 split), freezes B
    `val` temperatures & 5%-FPR cutoffs, and evaluates on BOTH Diffusion B `test`
    (`B -> B`) and Generator A `test` (`B -> A`, plus `B -> Transformer` &
    `B -> LSTM` breakdown).
  Arm 3 (Within-A Locked-Test Transfer: Transformer <-> LSTM):
    Reuses saved single-generator `1k` checkpoints (`checkpoints/`) and evaluates
    all 4 pairs (`T -> T`, `T -> L`, `L -> T`, `L -> L`) on the completely
    unseen `16k` (`seed=100`) locked test splits.
  Arm 4 (Optional Stress Test: `--gen-b-finetuned`):
    If a Fine-Tuned Diffusion B FASTA is supplied, evaluates zero-shot
    `A -> FtB` and `B -> FtB` paired 1:1 with `test.fasta`.

Works seamlessly for ANY Generator B sample count N (`1,000`, `5,000`, `10,000`+).

Local pure-Python dry-run check (no PyTorch required):
    python src/11c_o3_crossgen.py --dry-run

Full Colab GPU run (once Person 2 shares Baseline Diffusion FASTA):
    python src/11c_o3_crossgen.py --gen-b-baseline /path/to/diffusion.fasta
"""

from __future__ import annotations

import argparse
import importlib.util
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


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_BASE_MOD = _load_module("o3_baselines_mod", "08_o3_baselines.py")
_SCALE_MOD = _load_module("o3_scale_mod", "10b_o3_scale16k.py")
_EVAL_MOD = _load_module("o3_eval_mod", "11_o3_evaluate.py")

MODELS_ORDER = ("logreg_1_2mer", "cnn_multiscale", "esm2_linear", "esm2_mlp")
MODEL_LABELS = {
    "logreg_1_2mer": "LogReg 1+2-mer",
    "cnn_multiscale": "1D-CNN (191K)",
    "esm2_linear": "ESM-2 Linear",
    "esm2_mlp": "ESM-2 MLP",
}
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)

DEFAULT_SAMPLES_16K_DIR = Path("/content/drive/MyDrive/SeqGuard_O3/samples_16k")
DEFAULT_CKPT_1K_ROOT = Path("/content/drive/MyDrive/SeqGuard_O3/checkpoints")
DEFAULT_CKPT_16K_DIR = Path("/content/drive/MyDrive/SeqGuard_O3/checkpoints_16k")
DEFAULT_CKPT_OUT_DIR = Path("/content/drive/MyDrive/SeqGuard_O3/checkpoints_gen_b")
DEFAULT_OUT_JSON = Path("data/processed/o3/test_block3_crossgen.json")


def _pair_real_1to1(
    ai_seqs: list[str],
    split: str,
    tag: str,
    seed: int = 0,
    epoch: int = 0,
    shuffle: bool = True,
) -> dict:
    """Pair AI sequences strictly 1:1 with frozen Real proteins (`train`/`val`/`test`)."""
    allow_test = (split == "test")
    real_pool = load_real_sequences(split, length_mode="filtered", allow_test=allow_test)
    if not ai_seqs:
        raise ValueError(f"Zero surviving `filtered` AI sequences for {tag} ({split})")

    ai_sub = list(ai_seqs)
    if len(ai_sub) > len(real_pool):
        rng_cap = np.random.default_rng(_stable_subseed("cap_ai", tag, split, seed))
        keep_idx = sorted(rng_cap.choice(len(ai_sub), size=len(real_pool), replace=False).tolist())
        ai_sub = [ai_sub[i] for i in keep_idx]

    draw_ep = int(epoch) if split == "train" else 0
    rng_r = np.random.default_rng(_stable_subseed("crossgen_real", tag, split, seed, draw_ep))
    r_idx = sorted(rng_r.choice(len(real_pool), size=len(ai_sub), replace=False).tolist())
    real_seqs = [real_pool[i] for i in r_idx]

    sequences = real_seqs + ai_sub
    labels = np.array([0] * len(real_seqs) + [1] * len(ai_sub), dtype=np.int64)
    if shuffle and len(sequences) > 1:
        shuf_ep = int(epoch) if split == "train" else 0
        rng_s = np.random.default_rng(_stable_subseed("crossgen_shuf", tag, split, seed, shuf_ep))
        perm = rng_s.permutation(len(sequences))
        sequences = [sequences[int(i)] for i in perm]
        labels = labels[perm]

    return {
        "sequences": sequences,
        "labels": labels,
        "real_sequences": real_seqs,
        "ai_sequences": ai_sub,
        "n_real_pool": len(real_pool),
    }


def load_gen_b_split(
    fasta_path: str | Path,
    split: str,
    manifest_dir: Path,
    seed: int = 0,
    epoch: int = 0,
    shuffle: bool = True,
) -> dict:
    """Load `filtered` Generator B (`70/15/15`) paired strictly 1:1 with Real split."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be train/val/test, got {split!r}")
    all_seqs = read_fasta_sequences(fasta_path)
    n_total = len(all_seqs)
    manifest_path = Path(manifest_dir) / f"o3_splits_gen_b_n{n_total}.json"
    manifest = build_or_load_split_manifest(
        path=manifest_path, n_samples=n_total, train_frac=0.70, val_frac=0.15, seed=42
    )
    idx = get_ai_split_indices(n_total, split=split, manifest=manifest)
    ai_filt = apply_length_mode([all_seqs[i] for i in idx], length_mode="filtered")
    ds = _pair_real_1to1(ai_filt, split=split, tag="gen_b_baseline", seed=seed, epoch=epoch, shuffle=shuffle)
    ds["n_raw_total"] = n_total
    ds["n_raw_split"] = len(idx)
    return ds


def load_single_arch_16k_test(
    samples_16k_dir: str | Path,
    arch: str,
    seed: int = 0,
    shuffle: bool = True,
) -> dict:
    """Load unseen `16k` `test` split for a single Generator A architecture (`transformer`/`lstm`)."""
    if arch not in ("transformer", "lstm"):
        raise ValueError(f"arch must be transformer/lstm, got {arch!r}")
    sdir = Path(samples_16k_dir)
    fname = _SCALE_MOD.TRANSFORMER_16K_NAME if arch == "transformer" else _SCALE_MOD.LSTM_16K_NAME
    seqs = read_fasta_sequences(sdir / fname)
    manifest = build_or_load_split_manifest(
        path=sdir / _SCALE_MOD.MANIFEST_16K_NAME,
        n_samples=len(seqs),
        train_frac=0.70,
        val_frac=0.15,
        seed=42,
    )
    idx = get_ai_split_indices(len(seqs), split="test", manifest=manifest)
    ai_filt = apply_length_mode([seqs[i] for i in idx], length_mode="filtered")
    return _pair_real_1to1(ai_filt, split="test", tag=f"gen_a_{arch}_test", seed=seed, shuffle=shuffle)


def load_external_test_fasta(fasta_path: str | Path, tag: str, seed: int = 0, shuffle: bool = True) -> dict:
    """Load a full external FASTA (e.g., optional Fine-Tuned Diffusion) paired 1:1 on `test.fasta`."""
    all_seqs = read_fasta_sequences(fasta_path)
    ai_filt = apply_length_mode(all_seqs, length_mode="filtered")
    ds = _pair_real_1to1(ai_filt, split="test", tag=tag, seed=seed, shuffle=shuffle)
    ds["n_raw_total"] = len(all_seqs)
    return ds


def _fmt_ci(ci_dict: dict) -> str:
    return f"{ci_dict['point']:.3f} [{ci_dict['ci_low']:.3f}, {ci_dict['ci_high']:.3f}]"


class _BundleScorer:
    """Lightweight scorer wrapping the 4 trained models (LogReg, CNN, ESM-2 Lin/MLP) for one source."""

    def __init__(
        self,
        lr_art: dict,
        cnn_model,
        cnn_temp: float,
        cnn_thr5: float,
        esm_lin_art: dict,
        esm_mlp_model,
        esm_mlp_mean: np.ndarray,
        esm_mlp_scale: np.ndarray,
        esm_mlp_temp: float,
        esm_mlp_thr5: float,
        extractor,
        esm_cache: dict,
        device,
        encode_cnn_fn,
    ) -> None:
        self.lr_art = lr_art
        self.cnn_model = cnn_model
        self.cnn_temp = float(cnn_temp)
        self.cnn_thr5 = float(cnn_thr5)
        self.esm_lin_art = esm_lin_art
        self.esm_mlp_model = esm_mlp_model
        self.esm_mlp_mean = esm_mlp_mean
        self.esm_mlp_scale = esm_mlp_scale
        self.esm_mlp_temp = float(esm_mlp_temp)
        self.esm_mlp_thr5 = float(esm_mlp_thr5)
        self.extractor = extractor
        self.esm_cache = esm_cache
        self.device = device
        self.tok = Tokenizer("residue")
        self._encode_cnn_fn = encode_cnn_fn

    def score_all(self, seqs: list[str], esm_batch_size: int = 64) -> dict[str, tuple[np.ndarray, float, float]]:
        """Return `{model_key: (probs, thr5, temp)}` on `seqs`."""
        import torch

        X_kmer = _BASE_MOD.extract_kmer_features(seqs, include_dimers=True)
        lr_t = float(self.lr_art.get("temperature", 1.0))
        lr_probs = apply_temperature_scaling(self.lr_art["pipeline"].decision_function(X_kmer), lr_t)
        lr_thr5 = float(self.lr_art["threshold_fpr5"])

        outs = []
        self.cnn_model.eval()
        with torch.no_grad():
            for start in range(0, len(seqs), 128):
                ids = self._encode_cnn_fn(seqs[start : start + 128], self.tok).to(self.device)
                outs.append(self.cnn_model(ids).detach().cpu().numpy())
        cnn_probs = apply_temperature_scaling(np.concatenate(outs, axis=0).astype(np.float64), self.cnn_temp)

        X_esm = self.extractor.encode_sequences(
            seqs, batch_size=esm_batch_size, cache=self.esm_cache, show_progress=False
        )
        lin_t = float(self.esm_lin_art.get("temperature", 1.0))
        lin_probs = apply_temperature_scaling(self.esm_lin_art["pipeline"].decision_function(X_esm), lin_t)
        lin_thr5 = float(self.esm_lin_art["threshold_fpr5"])

        Z = ((X_esm - self.esm_mlp_mean) / self.esm_mlp_scale).astype(np.float32)
        m_outs = []
        self.esm_mlp_model.eval()
        with torch.no_grad():
            for start in range(0, len(Z), 1024):
                xb = torch.from_numpy(Z[start : start + 1024]).to(self.device)
                m_outs.append(self.esm_mlp_model(xb).detach().cpu().numpy())
        mlp_probs = apply_temperature_scaling(np.concatenate(m_outs, axis=0).astype(np.float64), self.esm_mlp_temp)

        return {
            "logreg_1_2mer": (lr_probs, lr_thr5, lr_t),
            "cnn_multiscale": (cnn_probs, self.cnn_thr5, self.cnn_temp),
            "esm2_linear": (lin_probs, lin_thr5, lin_t),
            "esm2_mlp": (mlp_probs, self.esm_mlp_thr5, self.esm_mlp_temp),
        }


def _evaluate_bundle_on_dataset(
    bundle: _BundleScorer,
    ds: dict,
    n_boot: int,
    seed: int,
    esm_batch_size: int = 64,
) -> tuple[dict, dict[str, np.ndarray]]:
    y_te = ds["labels"]
    scored = bundle.score_all(ds["sequences"], esm_batch_size=esm_batch_size)
    models_res: dict[str, dict] = {}
    probs_map: dict[str, np.ndarray] = {}
    for m_key in MODELS_ORDER:
        yp, thr5, temp = scored[m_key]
        probs_map[m_key] = yp
        models_res[m_key] = _EVAL_MOD._evaluate_block1_model(
            y_te, yp, val_thr_fpr5=thr5, val_temp=temp, n_boot=n_boot, seed=seed
        )
    paired = {
        "cnn_vs_logreg": compare_models_paired(y_te, probs_map["logreg_1_2mer"], probs_map["cnn_multiscale"], n_boot=n_boot, seed=seed),
        "esm2_mlp_vs_cnn": compare_models_paired(y_te, probs_map["cnn_multiscale"], probs_map["esm2_mlp"], n_boot=n_boot, seed=seed),
        "esm2_mlp_vs_logreg": compare_models_paired(y_te, probs_map["logreg_1_2mer"], probs_map["esm2_mlp"], n_boot=n_boot, seed=seed),
    }
    return {
        "n_test": int(len(y_te)),
        "n_real": int(len(ds["real_sequences"])),
        "n_ai": int(len(ds["ai_sequences"])),
        "models": models_res,
        "paired_comparisons": paired,
    }, probs_map


def _train_gen_b_bundle(
    gen_b_fasta: Path,
    ckpt_out_dir: Path,
    extractor,
    esm_mod,
    esm_cache: dict,
    device,
    seed: int,
    cnn_epochs: int,
    cnn_patience: int,
    cnn_batch_size: int,
    esm_batch_size: int,
    force: bool = False,
) -> tuple[_BundleScorer, dict]:
    """Train LogReg, 1D-CNN, ESM-2 Linear & ESM-2 MLP strictly on Generator B train/val."""
    import torch
    import torch.nn as nn
    from o3_models import (
        MultiScale1DCNN,
        count_parameters,
        encode_sequences_batch,
        load_detector,
        save_detector,
    )

    ckpt_out_dir.mkdir(parents=True, exist_ok=True)
    tr0 = load_gen_b_split(gen_b_fasta, "train", manifest_dir=ckpt_out_dir, seed=seed, epoch=0, shuffle=True)
    va = load_gen_b_split(gen_b_fasta, "val", manifest_dir=ckpt_out_dir, seed=seed, epoch=0, shuffle=True)
    tr_seqs, y_tr = tr0["sequences"], tr0["labels"]
    va_seqs, y_va = va["sequences"], va["labels"]
    print(
        f"\n[Generator B Training] total={tr0['n_raw_total']:,} | "
        f"train={len(y_tr):,} (1:1) | val={len(y_va):,} (1:1)",
        flush=True,
    )

    # 1. LogReg 1+2-mer
    lr_path = ckpt_out_dir / f"logreg_gen_b_filtered_seed{seed}.joblib"
    lr_res = _SCALE_MOD._fit_logreg_16k(tr_seqs, y_tr, va_seqs, y_va, seed=seed, n_boot=200, save_path=lr_path)
    lr_art = joblib.load(lr_path)

    # 2. 1D-CNN (resume if already trained unless --force)
    tok = Tokenizer("residue")
    cnn_path = ckpt_out_dir / f"cnn_gen_b_filtered_seed{seed}" / "best.pt"
    if cnn_path.exists() and not force:
        cnn_model, _, cnn_ckpt = load_detector(cnn_path, map_location=str(device))
        extra = cnn_ckpt.get("extra", {})
        if extra.get("temperature") is not None:
            cnn_model = cnn_model.to(device)
            cnn_temp = float(extra["temperature"])
            cnn_thr5 = float(extra.get("threshold_fpr5", 0.5))
            print(f"  [resume] loaded Generator B CNN from {cnn_path}", flush=True)
        else:
            cnn_model = None
    else:
        cnn_model = None

    if cnn_model is None:
        seed_everything(seed)
        model = MultiScale1DCNN(vocab_size=len(tok), pad_id=tok.stoi[PAD]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cnn_epochs), eta_min=1e-5)
        criterion = nn.BCEWithLogitsLoss()

        def _pred_logits(m, s_list: list[str]) -> np.ndarray:
            m.eval()
            outs = []
            with torch.no_grad():
                for st in range(0, len(s_list), 128):
                    ids = encode_sequences_batch(s_list[st : st + 128], tok).to(device)
                    outs.append(m(ids).detach().cpu().numpy())
            return np.concatenate(outs, axis=0).astype(np.float64)

        best_key, best_ep, no_imp = None, -1, 0
        print(f"  training 1D-CNN ({count_parameters(model):,} params) on Generator B ...", flush=True)
        for ep in range(cnn_epochs):
            tr_ep = load_gen_b_split(gen_b_fasta, "train", manifest_dir=ckpt_out_dir, seed=seed, epoch=ep, shuffle=True)
            model.train()
            rng = np.random.default_rng(seed * 1000 + ep)
            order = rng.permutation(len(tr_ep["sequences"]))
            ep_loss, n_seen = 0.0, 0
            for st in range(0, len(order), cnn_batch_size):
                b_idx = order[st : st + cnn_batch_size]
                yb = torch.tensor(tr_ep["labels"][b_idx], dtype=torch.float32, device=device)
                xb = encode_sequences_batch([tr_ep["sequences"][int(i)] for i in b_idx], tok).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                ep_loss += float(loss.item()) * len(b_idx)
                n_seen += len(b_idx)
            scheduler.step()

            v_logits = _pred_logits(model, va_seqs)
            v_loss = float(nn.functional.binary_cross_entropy_with_logits(
                torch.tensor(v_logits, dtype=torch.float64), torch.tensor(y_va, dtype=torch.float64)
            ).item())
            v_au = float(compute_binary_metrics(y_va, sigmoid(v_logits))["auroc"])
            key = (round(v_au, 6), -v_loss)
            if best_key is None or key > best_key:
                best_key, best_ep, no_imp = key, ep + 1, 0
                save_detector(cnn_path, model, extra={"generator": "gen_b_baseline", "best_epoch": best_ep})
            else:
                no_imp += 1
            if (ep + 1) % 5 == 0 or no_imp == 0:
                print(
                    f"    ep {ep+1:2d}/{cnn_epochs}  train_loss={ep_loss/max(1,n_seen):.4f}  "
                    f"val_auroc={v_au:.4f}" + ("  [best]" if no_imp == 0 else ""),
                    flush=True,
                )
            if no_imp >= cnn_patience:
                print(f"    early stopping at ep {ep+1} (best ep {best_ep})", flush=True)
                break

        cnn_model, _, _ = load_detector(cnn_path, map_location=str(device))
        cnn_model = cnn_model.to(device)
        raw_logits = _pred_logits(cnn_model, va_seqs)
        cnn_temp = fit_temperature_scaling(raw_logits, y_va)
        cnn_thr5 = find_threshold_at_fpr(y_va, apply_temperature_scaling(raw_logits, cnn_temp), target_fpr=0.05)
        save_detector(cnn_path, cnn_model, extra={
            "generator": "gen_b_baseline", "best_epoch": best_ep,
            "temperature": float(cnn_temp), "threshold_fpr5": float(cnn_thr5),
        })

    # 3 & 4. Frozen ESM-2 Linear & MLP probes
    X_tr_esm = extractor.encode_sequences(tr_seqs, batch_size=esm_batch_size, cache=esm_cache, show_progress=True)
    X_va_esm = extractor.encode_sequences(va_seqs, batch_size=esm_batch_size, cache=esm_cache, show_progress=False)

    lin_path = ckpt_out_dir / f"esm2_linear_gen_b_filtered_seed{seed}.joblib"
    esm_mod._fit_linear_probe(X_tr_esm, y_tr, X_va_esm, y_va, seed=seed, n_boot=200, save_path=lin_path)
    esm_lin_art = joblib.load(lin_path)

    mlp_path = ckpt_out_dir / f"esm2_mlp_gen_b_filtered_seed{seed}" / "best.pt"
    esm_mod._fit_mlp_probe(
        X_tr_esm, y_tr, X_va_esm, y_va, seed=seed, n_boot=200,
        ckpt_path=mlp_path, device=device, epochs=40, patience=10, batch_size=128,
    )
    mlp_ckpt = torch.load(mlp_path, map_location=device, weights_only=False)
    mlp_model = esm_mod.MLPProbe(in_dim=int(mlp_ckpt["in_dim"]), hidden=128, dropout=0.3).to(device)
    mlp_model.load_state_dict(mlp_ckpt["model_state"])
    mlp_model.eval()
    m_mean = np.asarray(mlp_ckpt["scaler_mean"], dtype=np.float32)
    m_sc = np.asarray(mlp_ckpt["scaler_scale"], dtype=np.float32)
    m_scale = np.where(m_sc == 0, 1.0, m_sc)

    bundle = _BundleScorer(
        lr_art=lr_art,
        cnn_model=cnn_model,
        cnn_temp=cnn_temp,
        cnn_thr5=cnn_thr5,
        esm_lin_art=esm_lin_art,
        esm_mlp_model=mlp_model,
        esm_mlp_mean=m_mean,
        esm_mlp_scale=m_scale,
        esm_mlp_temp=float(mlp_ckpt["temperature"]),
        esm_mlp_thr5=float(mlp_ckpt["threshold_fpr5"]),
        extractor=extractor,
        esm_cache=esm_cache,
        device=device,
        encode_cnn_fn=encode_sequences_batch,
    )
    train_summary = {
        "n_raw_total": tr0["n_raw_total"],
        "n_train_filtered_1to1": int(len(y_tr)),
        "n_val_filtered_1to1": int(len(y_va)),
        "logreg_best_C": float(lr_res["best_C"]),
    }
    return bundle, train_summary


def _load_1k_single_arch_bundle(
    arch: str,
    ckpt_1k_root: Path,
    extractor,
    esm_mod,
    esm_cache: dict,
    device,
    seed: int,
) -> _BundleScorer:
    """Load saved 1k single-architecture (`transformer` or `lstm`) checkpoints for Within-A test."""
    import torch
    from o3_models import encode_sequences_batch, load_detector

    # Fit + calibrate LogReg cleanly on 1k single-arch train/val (already deterministic in o3_baselines)
    tr = load_o3_dataset(arch, "train", length_mode="filtered", real_ratio=1.0, seed=seed, epoch=0)
    va = load_o3_dataset(arch, "val", length_mode="filtered", real_ratio=1.0, seed=seed, epoch=0)
    X_tr = _BASE_MOD.extract_kmer_features(tr["sequences"], include_dimers=True)
    X_va = _BASE_MOD.extract_kmer_features(va["sequences"], include_dimers=True)
    best_pipe, best_key, best_logits = None, None, None
    for c in C_GRID:
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=float(c), max_iter=2000, random_state=int(seed)))
        pipe.fit(X_tr, tr["labels"])
        lg = pipe.decision_function(X_va)
        m = compute_binary_metrics(va["labels"], sigmoid(lg))
        key = (round(float(m["auroc"]), 12), -float(m["brier_score"]))
        if best_key is None or key > best_key:
            best_key, best_pipe, best_logits = key, pipe, lg
    lr_t = fit_temperature_scaling(best_logits, va["labels"])
    lr_thr5 = find_threshold_at_fpr(va["labels"], apply_temperature_scaling(best_logits, lr_t), target_fpr=0.05)
    lr_art = {"pipeline": best_pipe, "temperature": float(lr_t), "threshold_fpr5": float(lr_thr5)}

    cnn_path = ckpt_1k_root / f"cnn_{arch}_filtered_seed{seed}" / "best.pt"
    cnn_model, _, cnn_ckpt = load_detector(cnn_path, map_location=str(device))
    cnn_model = cnn_model.to(device)
    cnn_temp = float(cnn_ckpt["extra"].get("temperature", 1.0))
    cnn_thr5 = float(cnn_ckpt["extra"].get("threshold_fpr5", 0.5))

    esm_lin_art = joblib.load(ckpt_1k_root / f"esm2_linear_{arch}_filtered_seed{seed}.joblib")

    mlp_ckpt = torch.load(ckpt_1k_root / f"esm2_mlp_{arch}_filtered_seed{seed}" / "best.pt", map_location=device, weights_only=False)
    mlp_model = esm_mod.MLPProbe(in_dim=int(mlp_ckpt["in_dim"]), hidden=128, dropout=0.3).to(device)
    mlp_model.load_state_dict(mlp_ckpt["model_state"])
    mlp_model.eval()
    m_mean = np.asarray(mlp_ckpt["scaler_mean"], dtype=np.float32)
    m_sc = np.asarray(mlp_ckpt["scaler_scale"], dtype=np.float32)
    m_scale = np.where(m_sc == 0, 1.0, m_sc)

    return _BundleScorer(
        lr_art=lr_art,
        cnn_model=cnn_model,
        cnn_temp=cnn_temp,
        cnn_thr5=cnn_thr5,
        esm_lin_art=esm_lin_art,
        esm_mlp_model=mlp_model,
        esm_mlp_mean=m_mean,
        esm_mlp_scale=m_scale,
        esm_mlp_temp=float(mlp_ckpt.get("temperature", 1.0)),
        esm_mlp_thr5=float(mlp_ckpt.get("threshold_fpr5", 0.5)),
        extractor=extractor,
        esm_cache=esm_cache,
        device=device,
        encode_cnn_fn=encode_sequences_batch,
    )


def run_crossgen(
    gen_b_baseline: Path,
    gen_b_finetuned: Path | None = None,
    samples_16k_dir: Path = DEFAULT_SAMPLES_16K_DIR,
    ckpt_1k_root: Path = DEFAULT_CKPT_1K_ROOT,
    ckpt_16k_dir: Path = DEFAULT_CKPT_16K_DIR,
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
    import torch
    from o3_models import encode_sequences_batch, run_self_tests as run_cnn_selftests

    t0 = time.perf_counter()
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Block 3 Bidirectional Cross-Generator Suite on {device} ...", flush=True)
    run_cnn_selftests()

    esm_mod = _EVAL_MOD._load_module("o3_esm_probe_mod", "10_o3_esm_probe.py")
    extractor = esm_mod.ESM2FeatureExtractor(esm_mod.ESM_MODEL_NAME, device=device)
    esm_mod.run_extractor_selftest(extractor)

    ckpt_out_dir = Path(ckpt_out_dir)
    ckpt_out_dir.mkdir(parents=True, exist_ok=True)
    cache_16k = Path(ckpt_16k_dir) / "esm2_8m_cache_16k.npz"
    esm_cache = esm_mod._load_cache(cache_16k) if cache_16k.exists() else {}
    print(f"Loaded {len(esm_cache):,} cached ESM-2 embeddings into RAM", flush=True)

    # Load test sets once & batch-encode all clean test sequences
    ds_a_test = _EVAL_MOD.load_pooled_16k_test(samples_16k_dir, length_mode="filtered", seed=seed, shuffle=True)
    ds_t_test = load_single_arch_16k_test(samples_16k_dir, arch="transformer", seed=seed, shuffle=True)
    ds_l_test = load_single_arch_16k_test(samples_16k_dir, arch="lstm", seed=seed, shuffle=True)
    ds_b_test = load_gen_b_split(gen_b_baseline, "test", manifest_dir=ckpt_out_dir, seed=seed, shuffle=True)
    ds_ftb_test = (
        load_external_test_fasta(gen_b_finetuned, tag="gen_b_finetuned", seed=seed, shuffle=True)
        if gen_b_finetuned is not None else None
    )

    test_seqs_pool = (
        list(ds_a_test["sequences"]) + list(ds_t_test["sequences"])
        + list(ds_l_test["sequences"]) + list(ds_b_test["sequences"])
        + (list(ds_ftb_test["sequences"]) if ds_ftb_test is not None else [])
    )
    print(f"Encoding locked test sets with ESM-2 ({len(test_seqs_pool):,} entries)...", flush=True)
    extractor.encode_sequences(test_seqs_pool, batch_size=esm_batch_size, cache=esm_cache, show_progress=True)

    # Build A (16k) bundle from saved checkpoints_16k
    sc_a = _EVAL_MOD._Locked16kScorers(
        mode="filtered", ckpt_16k_dir=Path(ckpt_16k_dir), seed=seed,
        device=device, esm_mod=esm_mod, extractor=extractor, esm_cache=esm_cache,
    )
    bundle_a = _BundleScorer(
        lr_art=sc_a.lr_art,
        cnn_model=sc_a.cnn_model,
        cnn_temp=sc_a.cnn_temp,
        cnn_thr5=sc_a.cnn_thr_fpr5,
        esm_lin_art=sc_a.esm_lin_art,
        esm_mlp_model=sc_a.esm_mlp_model,
        esm_mlp_mean=sc_a.esm_mlp_mean,
        esm_mlp_scale=sc_a.esm_mlp_scale,
        esm_mlp_temp=sc_a.esm_mlp_temp,
        esm_mlp_thr5=sc_a.esm_mlp_thr_fpr5,
        extractor=extractor,
        esm_cache=esm_cache,
        device=device,
        encode_cnn_fn=encode_sequences_batch,
    )

    # Train B bundle on Baseline Diffusion train/val
    bundle_b, gen_b_train_info = _train_gen_b_bundle(
        gen_b_fasta=Path(gen_b_baseline),
        ckpt_out_dir=ckpt_out_dir,
        extractor=extractor,
        esm_mod=esm_mod,
        esm_cache=esm_cache,
        device=device,
        seed=seed,
        cnn_epochs=cnn_epochs,
        cnn_patience=cnn_patience,
        cnn_batch_size=cnn_batch_size,
        esm_batch_size=esm_batch_size,
        force=force,
    )

    # Arm 1 & Arm 2: Cross-Family A <-> B
    cross_family_ab = {}
    for key, bdl, ds in (
        ("A_to_A", bundle_a, ds_a_test),
        ("A_to_B", bundle_a, ds_b_test),
        ("B_to_A", bundle_b, ds_a_test),
        ("B_to_B", bundle_b, ds_b_test),
    ):
        res, _ = _evaluate_bundle_on_dataset(bdl, ds, n_boot=n_boot, seed=seed, esm_batch_size=esm_batch_size)
        cross_family_ab[key] = res

    b_to_a_arch = {}
    for key, ds in (("B_to_Transformer", ds_t_test), ("B_to_LSTM", ds_l_test)):
        res, _ = _evaluate_bundle_on_dataset(bundle_b, ds, n_boot=n_boot, seed=seed, esm_batch_size=esm_batch_size)
        b_to_a_arch[key] = res

    # Arm 3: Within-A Locked-Test Transfer (Transformer <-> LSTM)
    bundle_t = _load_1k_single_arch_bundle("transformer", Path(ckpt_1k_root), extractor, esm_mod, esm_cache, device, seed)
    bundle_l = _load_1k_single_arch_bundle("lstm", Path(ckpt_1k_root), extractor, esm_mod, esm_cache, device, seed)
    within_a = {}
    for key, bdl, ds in (
        ("T_to_T", bundle_t, ds_t_test),
        ("T_to_L", bundle_t, ds_l_test),
        ("L_to_T", bundle_l, ds_t_test),
        ("L_to_L", bundle_l, ds_l_test),
    ):
        res, _ = _evaluate_bundle_on_dataset(bdl, ds, n_boot=n_boot, seed=seed, esm_batch_size=esm_batch_size)
        within_a[key] = res

    # Arm 4: Optional Fine-Tuned Generator B stress test
    finetuned_b_out = None
    if ds_ftb_test is not None:
        finetuned_b_out = {}
        for key, bdl in (("A_to_FtB", bundle_a), ("B_to_FtB", bundle_b)):
            res, _ = _evaluate_bundle_on_dataset(bdl, ds_ftb_test, n_boot=n_boot, seed=seed, esm_batch_size=esm_batch_size)
            finetuned_b_out[key] = res

    # Build clean Markdown tables
    ab_rows = []
    for pair_key, label in (
        ("A_to_A", "A (16k) -> A (test)"),
        ("A_to_B", "A (16k) -> B (Diffusion)"),
        ("B_to_B", "B (Diffusion) -> B (test)"),
        ("B_to_A", "B (Diffusion) -> A (test)"),
    ):
        ms = cross_family_ab[pair_key]["models"]
        mlp_c = ms["esm2_mlp"]["metrics_at_05"]
        mlp_f5 = ms["esm2_mlp"]["metrics_at_val_fpr5"]
        ab_rows.append({
            "pair": label,
            "n": f"{cross_family_ab[pair_key]['n_test']:,}",
            "lr": f"{ms['logreg_1_2mer']['metrics_at_05']['auroc']:.3f}",
            "cnn": f"{ms['cnn_multiscale']['metrics_at_05']['auroc']:.3f}",
            "lin": f"{ms['esm2_linear']['metrics_at_05']['auroc']:.3f}",
            "mlp_ci": _fmt_ci(mlp_c["bootstrap_ci"]["auroc"]),
            "acc": f"{mlp_c['accuracy']:.3f}",
            "tpr5": f"{mlp_f5['recall']:.3f}",
        })

    wa_rows = []
    for pair_key, label in (
        ("T_to_T", "Transformer -> Transformer"),
        ("T_to_L", "Transformer -> LSTM"),
        ("L_to_T", "LSTM -> Transformer"),
        ("L_to_L", "LSTM -> LSTM"),
    ):
        ms = within_a[pair_key]["models"]
        wa_rows.append({
            "pair": label,
            "n": f"{within_a[pair_key]['n_test']:,}",
            "lr": f"{ms['logreg_1_2mer']['metrics_at_05']['auroc']:.3f}",
            "cnn": f"{ms['cnn_multiscale']['metrics_at_05']['auroc']:.3f}",
            "lin": f"{ms['esm2_linear']['metrics_at_05']['auroc']:.3f}",
            "mlp_ci": _fmt_ci(ms["esm2_mlp"]["metrics_at_05"]["bootstrap_ci"]["auroc"]),
        })

    summary_map = {"seed": seed}
    for k, node in cross_family_ab.items():
        summary_map[f"{k}_esm2_mlp_auroc"] = node["models"]["esm2_mlp"]["metrics_at_05"]["auroc"]
    summary = aggregate_seeds({seed: summary_map})

    elapsed = round(time.perf_counter() - t0, 2)
    meta = {
        "gen_b_baseline": str(gen_b_baseline),
        "gen_b_finetuned": str(gen_b_finetuned) if gen_b_finetuned else None,
        "gen_b_train_info": gen_b_train_info,
        "length_mode": "filtered (50 <= len <= 499)",
        "real_split": "test.fasta (locked allow_test=True)",
        "seed": int(seed),
        "n_boot": int(n_boot),
        "device": str(device),
        "elapsed_sec": elapsed,
    }
    seed_payload = {
        "cross_family_ab": cross_family_ab,
        "b_to_a_arch_breakdown": b_to_a_arch,
        "within_a_transfer": within_a,
        "finetuned_b": finetuned_b_out,
    }
    save_eval_record(
        out_path=out_json,
        experiment="o3_test_block3_crossgen",
        track="O3",
        metadata=meta,
        seed_results={str(seed): seed_payload},
        summary=summary,
        comparisons={},
    )
    backup_json = ckpt_out_dir / Path(out_json).name
    if backup_json.resolve() != Path(out_json).resolve():
        save_eval_record(
            out_path=backup_json,
            experiment="o3_test_block3_crossgen",
            track="O3",
            metadata=meta,
            seed_results={str(seed): seed_payload},
            summary=summary,
            comparisons={},
        )

    print("\n### Block 3 Cross-Family Generalization (`Autoregressive A <-> Diffusion B`, `filtered`)\n")
    print(format_markdown_table(
        ab_rows,
        [
            ("pair", "Train -> Test"),
            ("n", "n_test"),
            ("lr", "LogReg"),
            ("cnn", "1D-CNN"),
            ("lin", "ESM-2 Lin"),
            ("mlp_ci", "ESM-2 MLP [95% CI]"),
            ("acc", "MLP Acc"),
            ("tpr5", "TPR@5%FPR"),
        ],
    ))

    print("\n### Block 3 Within-A Locked-Test Transfer (`Transformer <-> LSTM`, `filtered`)\n")
    print(format_markdown_table(
        wa_rows,
        [
            ("pair", "Train -> Test"),
            ("n", "n_test"),
            ("lr", "LogReg"),
            ("cnn", "1D-CNN"),
            ("lin", "ESM-2 Lin"),
            ("mlp_ci", "ESM-2 MLP [95% CI]"),
        ],
    ))

    if finetuned_b_out is not None:
        ft_rows = []
        for k, lbl in (("A_to_FtB", "A (16k) -> Fine-Tuned B"), ("B_to_FtB", "B (Baseline) -> Fine-Tuned B")):
            ms = finetuned_b_out[k]["models"]
            ft_rows.append({
                "pair": lbl,
                "n": f"{finetuned_b_out[k]['n_test']:,}",
                "lr": f"{ms['logreg_1_2mer']['metrics_at_05']['auroc']:.3f}",
                "cnn": f"{ms['cnn_multiscale']['metrics_at_05']['auroc']:.3f}",
                "mlp_ci": _fmt_ci(ms["esm2_mlp"]["metrics_at_05"]["bootstrap_ci"]["auroc"]),
                "tpr5": f"{ms['esm2_mlp']['metrics_at_val_fpr5']['recall']:.3f}",
            })
        print("\n### Optional Stress Test: Zero-Shot Detection on Fine-Tuned Generator B\n")
        print(format_markdown_table(
            ft_rows,
            [("pair", "Train -> Test"), ("n", "n_test"), ("lr", "LogReg"), ("cnn", "1D-CNN"), ("mlp_ci", "ESM-2 MLP [95% CI]"), ("tpr5", "TPR@5%FPR")],
        ))

    print(f"\nsaved {out_json} (backup: {backup_json}) in {elapsed:.1f}s")
    return seed_payload


def _run_dry_run() -> None:
    """Pure-Python self-tests verifying flexible N Gen-B splits & 1:1 pairing without torch."""
    print("running 11c_o3_crossgen dry-run self-tests (no PyTorch)...\n")

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        for n_syn in (200, 1000):
            fpath = tdir / f"syn_gen_b_{n_syn}.fasta"
            with open(fpath, "w", encoding="utf-8", newline="\n") as fh:
                for i in range(1, n_syn + 1):
                    fh.write(f">genb_{i:05d}\nM" + "ACDEFGHIKLMNPQRSTVWY" * 9 + "\n")

            tr0 = load_gen_b_split(fpath, "train", manifest_dir=tdir, seed=0, epoch=0, shuffle=False)
            tr1 = load_gen_b_split(fpath, "train", manifest_dir=tdir, seed=0, epoch=1, shuffle=False)
            va = load_gen_b_split(fpath, "val", manifest_dir=tdir, seed=0, epoch=0, shuffle=False)
            te = load_gen_b_split(fpath, "test", manifest_dir=tdir, seed=0, epoch=0, shuffle=False)
            assert len(tr0["real_sequences"]) == len(tr0["ai_sequences"]) == int(round(0.70 * n_syn))
            assert len(va["real_sequences"]) == len(va["ai_sequences"]) == int(round(0.15 * n_syn))
            assert len(te["real_sequences"]) == len(te["ai_sequences"]) == int(round(0.15 * n_syn))
            assert tr0["real_sequences"] != tr1["real_sequences"]
            assert all(50 <= len(s) <= 499 for s in tr0["sequences"] + te["sequences"])
            print(f"  [ok] load_gen_b_split n={n_syn:,}: train={len(tr0['labels']):,}, val={len(va['labels']):,}, test={len(te['labels']):,} (1:1 OK)")

        # Check synthetic 16k single-arch test loader
        for fname in (_SCALE_MOD.TRANSFORMER_16K_NAME, _SCALE_MOD.LSTM_16K_NAME):
            with open(tdir / fname, "w", encoding="utf-8", newline="\n") as fh:
                for i in range(1, 201):
                    fh.write(f">s_{i:04d}\nM" + "VWYACDEFGHIKLMNPQRST" * 8 + "\n")
        build_or_load_split_manifest(path=tdir / _SCALE_MOD.MANIFEST_16K_NAME, n_samples=200, train_frac=0.70, val_frac=0.15, seed=42)
        dt = load_single_arch_16k_test(tdir, "transformer", seed=0)
        dl = load_single_arch_16k_test(tdir, "lstm", seed=0)
        assert len(dt["real_sequences"]) == len(dt["ai_sequences"]) == 30
        assert len(dl["real_sequences"]) == len(dl["ai_sequences"]) == 30
        print("  [ok] load_single_arch_16k_test verified (transformer & lstm)")

    print("\nall 11c_o3_crossgen dry-run tests passed")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Block 3 Bidirectional Cross-Generator Evaluation")
    ap.add_argument("--gen-b-baseline", type=Path, default=None, help="Path to Baseline Generator B FASTA (1k, 5k, 10k, ...)")
    ap.add_argument("--gen-b-finetuned", type=Path, default=None, help="Optional Fine-Tuned Generator B FASTA for stress test")
    ap.add_argument("--samples-16k-dir", type=Path, default=DEFAULT_SAMPLES_16K_DIR)
    ap.add_argument("--ckpt-1k-root", type=Path, default=DEFAULT_CKPT_1K_ROOT)
    ap.add_argument("--ckpt-16k-dir", type=Path, default=DEFAULT_CKPT_16K_DIR)
    ap.add_argument("--ckpt-out-dir", type=Path, default=DEFAULT_CKPT_OUT_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cnn-epochs", type=int, default=20)
    ap.add_argument("--cnn-patience", type=int, default=6)
    ap.add_argument("--cnn-batch-size", type=int, default=64)
    ap.add_argument("--esm-batch-size", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="run pure-Python self-tests without torch")
    args = ap.parse_args()

    if args.dry_run:
        _run_dry_run()
        return

    if args.gen_b_baseline is None:
        ap.error("--gen-b-baseline is required unless --dry-run is set")

    run_crossgen(
        gen_b_baseline=args.gen_b_baseline,
        gen_b_finetuned=args.gen_b_finetuned,
        samples_16k_dir=args.samples_16k_dir,
        ckpt_1k_root=args.ckpt_1k_root,
        ckpt_16k_dir=args.ckpt_16k_dir,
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
