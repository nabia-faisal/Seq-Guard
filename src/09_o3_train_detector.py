"""
SeqGuard - Train, early-stop, and calibrate the Multi-Scale 1D-CNN detector.

Trains Option A (`MultiScale1DCNN`) using `train` and `val` splits only
(`test.fasta` remains locked until Step 6). Real training proteins are freshly
subsampled from `train.fasta` each epoch to stay 50/50 balanced with AI
training examples while exposing the CNN to diverse natural sequences.

After early stopping on validation AUROC, validation logits are temperature-
scaled via `eval_harness.fit_temperature_scaling`, a 5%-FPR operating threshold
is recorded, and each CNN is paired-tested against Step 4(a)'s 1+2-mer LogReg
baseline on the exact same validation split.

Runs the 5-configuration suite on Colab GPU (~4-5 min total):
    python src/09_o3_train_detector.py --run-suite --ckpt-root /content/drive/MyDrive/SeqGuard_O3/checkpoints

Or run a single configuration:
    python src/09_o3_train_detector.py --generator pooled --length-mode filtered
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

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
from o3_models import (
    MultiScale1DCNN,
    count_parameters,
    encode_sequences_batch,
    load_detector,
    run_self_tests,
    save_detector,
)
from tokenizer import PAD, Tokenizer

# Import Step 4(a)'s k-mer extractor for exact paired comparison vs LogReg
_BASE_SPEC = importlib.util.spec_from_file_location(
    "o3_baselines_mod", Path(__file__).parent / "08_o3_baselines.py"
)
_BASE_MOD = importlib.util.module_from_spec(_BASE_SPEC)
_BASE_SPEC.loader.exec_module(_BASE_MOD)

SUITE_RUNS = (
    ("pooled", "filtered"),       # 1. Main headline detector
    ("transformer", "filtered"),  # 2. Cross-AI transfer (Transformer -> LSTM)
    ("lstm", "filtered"),         # 3. Cross-AI transfer (LSTM -> Transformer)
    ("pooled", "raw"),            # 4. With capped sequences (with-vs-without check)
    ("pooled", "crop128"),        # 5. Fixed-length 128-aa anti-cheat proof
)

BASELINES_VAL = Path("data/processed/o3/baselines_val.json")
DEFAULT_OUT_JSON = Path("data/processed/o3/cnn_val.json")
DEFAULT_CKPT_ROOT = Path("models/o3")


def _load_best_logreg_c() -> dict[str, float]:
    """Read tuned Best C values from Step 4(a) baselines_val.json if present."""
    if not BASELINES_VAL.exists():
        return {}
    data = json.loads(BASELINES_VAL.read_text(encoding="utf-8"))
    seed_key = next(iter(data["seed_results"]))
    configs = data["seed_results"][seed_key]
    return {
        k: float(v["models"]["logreg_1_2mer"]["best_C"])
        for k, v in configs.items()
    }


@torch.no_grad()
def predict_logits(
    model: MultiScale1DCNN,
    sequences: list[str],
    tokenizer: Tokenizer,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Run batched inference in eval mode and return 1-D numpy array of raw logits."""
    model.eval()
    outs = []
    for start in range(0, len(sequences), batch_size):
        batch_seqs = sequences[start : start + batch_size]
        ids = encode_sequences_batch(batch_seqs, tokenizer).to(device)
        outs.append(model(ids).detach().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float64)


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


def _reference_logreg_probs(
    generator: str,
    length_mode: str,
    val_sequences: list[str],
    seed: int,
    best_c_map: dict[str, float],
) -> tuple[np.ndarray, float]:
    """Fit Step 4(a)'s 1+2-mer LogReg with tuned C and score the exact same val split."""
    tr0 = load_o3_dataset(generator, "train", length_mode=length_mode, real_ratio=1.0, seed=seed, epoch=0)
    X_tr = _BASE_MOD.extract_kmer_features(tr0["sequences"], include_dimers=True)
    X_va = _BASE_MOD.extract_kmer_features(val_sequences, include_dimers=True)
    c_val = best_c_map.get(f"{generator}__{length_mode}", 1.0)
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_val, max_iter=2000, random_state=seed, solver="lbfgs"),
    )
    pipe.fit(X_tr, tr0["labels"])
    return pipe.predict_proba(X_va)[:, 1], c_val


def train_one_detector(
    generator: str,
    length_mode: str,
    ckpt_dir: Path,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    patience: int = 8,
    seed: int = 0,
    n_boot: int = 1000,
    device: torch.device | None = None,
    best_c_map: dict[str, float] | None = None,
) -> dict:
    """Train, early-stop, calibrate, and validate one MultiScale1DCNN detector."""
    t0 = time.perf_counter()
    seed_everything(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if best_c_map is None:
        best_c_map = _load_best_logreg_c()

    tok = Tokenizer("residue")
    val_ds = load_o3_dataset(
        generator, "val", length_mode=length_mode, real_ratio=1.0, seed=seed, shuffle=True
    )
    val_seqs = val_ds["sequences"]
    y_val = val_ds["labels"]

    model = MultiScale1DCNN(vocab_size=len(tok), pad_id=tok.stoi[PAD]).to(device)
    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=1e-5
    )
    criterion = nn.BCEWithLogitsLoss()

    ckpt_path = Path(ckpt_dir) / "best.pt"
    best_key = None
    best_epoch = -1
    no_improve = 0
    history = []

    print(
        f"\n[{generator} | {length_mode}] training MultiScale1DCNN "
        f"({n_params:,} params) on {device} (val n={len(y_val)}) ...",
        flush=True,
    )

    for ep in range(epochs):
        tr_ds = load_o3_dataset(
            generator,
            "train",
            length_mode=length_mode,
            real_ratio=1.0,
            seed=seed,
            epoch=ep,
            shuffle=True,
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

        val_logits = predict_logits(model, val_seqs, tok, device=device, batch_size=64)
        val_probs = sigmoid(val_logits)
        val_loss = float(
            nn.functional.binary_cross_entropy_with_logits(
                torch.tensor(val_logits, dtype=torch.float64),
                torch.tensor(y_val, dtype=torch.float64),
            ).item()
        )
        val_m = compute_binary_metrics(y_val, val_probs)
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
                    "generator": generator,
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

    # Restore best checkpoint, calibrate on val, and re-save with calibration stats
    best_model, _, _ = load_detector(ckpt_path, map_location=str(device))
    best_model = best_model.to(device)
    raw_logits = predict_logits(best_model, val_seqs, tok, device=device, batch_size=64)
    raw_probs = sigmoid(raw_logits)

    temperature = fit_temperature_scaling(raw_logits, y_val)
    cal_probs = apply_temperature_scaling(raw_logits, temperature)
    thr_fpr5 = find_threshold_at_fpr(y_val, cal_probs, target_fpr=0.05)

    raw_res = _eval_with_ci(y_val, raw_probs, n_boot=n_boot, seed=seed)
    cal_res = _eval_with_ci(y_val, cal_probs, n_boot=n_boot, seed=seed)

    lr_probs, lr_c = _reference_logreg_probs(
        generator, length_mode, val_seqs, seed=seed, best_c_map=best_c_map
    )
    lr_res = compute_binary_metrics(y_val, lr_probs)
    cmp_vs_lr = compare_models_paired(
        y_val, lr_probs, cal_probs, n_boot=max(n_boot, 1000), seed=seed
    )

    elapsed = time.perf_counter() - t0
    save_detector(
        ckpt_path,
        best_model,
        extra={
            "generator": generator,
            "length_mode": length_mode,
            "seed": int(seed),
            "best_epoch": best_epoch,
            "temperature": float(temperature),
            "threshold_fpr5": float(thr_fpr5),
            "val_auroc_raw": raw_res["auroc"],
            "val_auroc_cal": cal_res["auroc"],
            "history": history,
        },
    )

    return {
        "generator": generator,
        "length_mode": length_mode,
        "checkpoint": str(ckpt_path),
        "n_params": int(n_params),
        "n_train_per_epoch": int(len(tr_ds["labels"])),
        "n_val": int(len(y_val)),
        "best_epoch": int(best_epoch),
        "epochs_run": len(history),
        "elapsed_sec": round(elapsed, 2),
        "temperature": float(temperature),
        "threshold_fpr5": float(thr_fpr5),
        "val_raw": raw_res,
        "val_calibrated": cal_res,
        "logreg_1_2mer_ref": {"best_C": lr_c, "auroc": lr_res["auroc"], "accuracy": lr_res["accuracy"]},
        "cnn_vs_logreg": cmp_vs_lr,
        "history": history,
    }


def _fmt_ci(ci_dict: dict) -> str:
    return f"{ci_dict['point']:.3f} [{ci_dict['ci_low']:.3f}, {ci_dict['ci_high']:.3f}]"


def run_suite(
    ckpt_root: Path = DEFAULT_CKPT_ROOT,
    out_json: Path = DEFAULT_OUT_JSON,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    patience: int = 8,
    seed: int = 0,
    n_boot: int = 1000,
) -> dict:
    """Run unit tests, train the 5 CNN configurations, and run cross-gen preview."""
    run_self_tests()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_c_map = _load_best_logreg_c()
    tok = Tokenizer("residue")

    runs_out = {}
    table_rows = []

    for gen, mode in SUITE_RUNS:
        run_dir = Path(ckpt_root) / f"cnn_{gen}_{mode}_seed{seed}"
        res = train_one_detector(
            generator=gen,
            length_mode=mode,
            ckpt_dir=run_dir,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            seed=seed,
            n_boot=n_boot,
            device=device,
            best_c_map=best_c_map,
        )
        key = f"{gen}__{mode}"
        runs_out[key] = res

        cal = res["val_calibrated"]
        raw = res["val_raw"]
        table_rows.append({
            "gen": gen,
            "mode": mode,
            "ep": res["best_epoch"],
            "lr_auroc": f"{res['logreg_1_2mer_ref']['auroc']:.3f}",
            "cnn_auroc_ci": _fmt_ci(cal["bootstrap_ci"]["auroc"]),
            "acc": f"{cal['accuracy']:.3f}",
            "ece": f"{raw['ece']:.3f} -> {cal['ece']:.3f}",
            "temp": f"{res['temperature']:.2f}",
            "p_vs_lr": f"{res['cnn_vs_logreg']['auroc_p_value']:.4f}",
        })

    # Cross-generator validation preview on filtered mode (Transformer <-> LSTM)
    cross_out = {}
    cross_rows = [
        {"model": "LogReg 1+2m", "transfer": "transformer -> lstm", "auroc_ci": "0.517 [0.448, 0.582]", "acc": "0.524", "ece": "0.272"},
        {"model": "LogReg 1+2m", "transfer": "lstm -> transformer", "auroc_ci": "0.503 [0.437, 0.566]", "acc": "0.513", "ece": "0.205"},
    ]
    for src_gen, tgt_gen in (("transformer", "lstm"), ("lstm", "transformer")):
        src_ckpt = runs_out[f"{src_gen}__filtered"]["checkpoint"]
        model, _, ckpt = load_detector(src_ckpt, map_location=str(device))
        model = model.to(device)
        temp = float(ckpt["extra"].get("temperature", 1.0))

        tgt_val = load_o3_dataset(
            tgt_gen, "val", length_mode="filtered", real_ratio=1.0, seed=seed, shuffle=True
        )
        logits = predict_logits(model, tgt_val["sequences"], tok, device=device, batch_size=64)
        probs = apply_temperature_scaling(logits, temp)
        m = _eval_with_ci(tgt_val["labels"], probs, n_boot=n_boot, seed=seed)
        pair_key = f"{src_gen}_to_{tgt_gen}"
        cross_out[pair_key] = m
        cross_rows.append({
            "model": "1D-CNN",
            "transfer": f"{src_gen} -> {tgt_gen}",
            "auroc_ci": _fmt_ci(m["bootstrap_ci"]["auroc"]),
            "acc": f"{m['accuracy']:.3f}",
            "ece": f"{m['ece']:.3f}",
        })

    headline_map = {
        "seed": seed,
        "pooled_filtered_auroc": runs_out["pooled__filtered"]["val_calibrated"]["auroc"],
        "transformer_filtered_auroc": runs_out["transformer__filtered"]["val_calibrated"]["auroc"],
        "lstm_filtered_auroc": runs_out["lstm__filtered"]["val_calibrated"]["auroc"],
        "pooled_raw_auroc": runs_out["pooled__raw"]["val_calibrated"]["auroc"],
        "pooled_crop128_auroc": runs_out["pooled__crop128"]["val_calibrated"]["auroc"],
    }
    summary = aggregate_seeds({seed: headline_map})

    meta = {
        "arch": "MultiScale1DCNN",
        "seed": int(seed),
        "epochs_max": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "patience": int(patience),
        "n_boot": int(n_boot),
        "device": str(device),
        "split_evaluated": "val_only",
        "note": "test.fasta remained locked throughout Step 5(a).",
    }

    save_eval_record(
        out_path=out_json,
        experiment="step5a_cnn_val",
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
            experiment="step5a_cnn_val",
            track="O3",
            metadata=meta,
            seed_results={str(seed): runs_out},
            summary=summary,
            comparisons={"cross_generator_filtered_val": cross_out},
        )

    print("\n### Multi-Scale 1D-CNN Validation Results (5 Configurations)\n")
    print(format_markdown_table(
        table_rows,
        [
            ("gen", "Generator"),
            ("mode", "Mode"),
            ("ep", "Best Ep"),
            ("lr_auroc", "LogReg AUROC"),
            ("cnn_auroc_ci", "1D-CNN AUROC [95% CI]"),
            ("acc", "Acc"),
            ("ece", "ECE (Raw -> Cal)"),
            ("temp", "T"),
            ("p_vs_lr", "p vs LogReg"),
        ],
    ))

    print("\n### Cross-Generator Validation Preview (`filtered`, 1D-CNN vs LogReg)\n")
    print(format_markdown_table(
        cross_rows,
        [
            ("model", "Model"),
            ("transfer", "Train -> Val"),
            ("auroc_ci", "AUROC [95% CI]"),
            ("acc", "Acc"),
            ("ece", "ECE"),
        ],
    ))
    print(f"\nsaved {out_json}")
    return runs_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & validate MultiScale1DCNN provenance detector")
    ap.add_argument("--run-suite", action="store_true", help="Train all 5 planned CNN configurations")
    ap.add_argument("--generator", default="pooled", help="transformer | lstm | pooled | FASTA path")
    ap.add_argument("--length-mode", default="filtered", choices=LENGTH_MODES)
    ap.add_argument("--ckpt-root", type=Path, default=DEFAULT_CKPT_ROOT)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    if args.run_suite:
        run_suite(
            ckpt_root=args.ckpt_root,
            out_json=args.out_json,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            seed=args.seed,
            n_boot=args.n_boot,
        )
    else:
        run_self_tests()
        run_dir = args.ckpt_root / f"cnn_{args.generator}_{args.length_mode}_seed{args.seed}"
        res = train_one_detector(
            generator=args.generator,
            length_mode=args.length_mode,
            ckpt_dir=run_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            seed=args.seed,
            n_boot=args.n_boot,
        )
        cal = res["val_calibrated"]
        print(
            f"\nDone [{args.generator} | {args.length_mode}]: "
            f"AUROC={cal['auroc']:.4f}, Acc={cal['accuracy']:.4f}, "
            f"ECE={cal['ece']:.4f}, p_vs_LogReg={res['cnn_vs_logreg']['auroc_p_value']:.4f}"
        )


if __name__ == "__main__":
    main()
