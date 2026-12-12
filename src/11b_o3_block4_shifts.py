"""
SeqGuard - Locked Test Block 4: Checkpoint Overfitting (`best` vs `last`) & Temperature Shift (`t=1.0 -> 1.3`).

Evaluates the frozen `16k + 16k` `filtered` detector suite (`LogReg 1+2-mer`,
`1D-CNN`, `ESM-2 Linear`, `ESM-2 MLP` in `checkpoints_16k/`) with ZERO retraining
on Stage 1's unseen `seed=0` Generator A sample files paired `1:1` against
locked `test.fasta` (`filtered`, `allow_test=True`):

  Conditions (`filtered`, 50 <= len <= 499):
    1. `best_t1.0` : `transformer_t1.0_seed0` & `lstm_t1.0_seed0` (converged best.pt)
    2. `last_t1.0` : `transformer_last_t1.0_seed0` & `lstm_last_t1.0_seed0` (epoch-30 last.pt)
    3. `best_t1.3` : `transformer_t1.3_seed0` & `lstm_t1.3_seed0` (higher-entropy sampling)

  Scopes: `pooled`, `transformer`, `lstm` (`3 x 3 = 9` evaluation cells).

Directly tests Person 1's hypotheses from `generator_a_run2.md`:
  - Hypothesis A (`last.pt` vs `best.pt`): Does checkpoint overfitting make AI proteins
    easier to detect than converged `best.pt` proteins?
  - Hypothesis B (`t=1.3` vs `t=1.0`): Does higher sampling temperature stay robustly
    detectable by `t=1.0`-trained detectors?

Local pure-Python dry-run check (no PyTorch required):
    python src/11b_o3_block4_shifts.py --dry-run

Full Colab GPU run:
    python src/11b_o3_block4_shifts.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from eval_harness import (
    _fast_auroc,
    aggregate_seeds,
    bootstrap_ci,
    compute_binary_metrics,
    format_markdown_table,
    save_eval_record,
    seed_everything,
)
from o3_data import (
    SAMPLE_REGISTRY,
    _stable_subseed,
    apply_length_mode,
    build_or_load_split_manifest,
    get_ai_split_indices,
    load_real_sequences,
    read_fasta_sequences,
)


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_EVAL_MOD = _load_module("o3_eval_mod", "11_o3_evaluate.py")
_SCALE_MOD = _load_module("o3_scale_mod", "10b_o3_scale16k.py")

SCOPES = ("pooled", "transformer", "lstm")
CONDITIONS = ("best_t1.0", "last_t1.0", "best_t1.3")
CONDITION_KEYS = {
    "best_t1.0": {"transformer": "transformer", "lstm": "lstm"},
    "last_t1.0": {"transformer": "transformer_last", "lstm": "lstm_last"},
    "best_t1.3": {"transformer": "transformer_t1.3", "lstm": "lstm_t1.3"},
}
MODELS_ORDER = ("logreg_1_2mer", "cnn_multiscale", "esm2_linear", "esm2_mlp")
MODEL_LABELS = {
    "logreg_1_2mer": "LogReg 1+2-mer",
    "cnn_multiscale": "1D-CNN (191K)",
    "esm2_linear": "ESM-2 Linear",
    "esm2_mlp": "ESM-2 MLP",
}

DEFAULT_SAMPLES_16K_DIR = Path("/content/drive/MyDrive/SeqGuard_O3/samples_16k")
DEFAULT_CKPT_16K_DIR = Path("/content/drive/MyDrive/SeqGuard_O3/checkpoints_16k")
DEFAULT_OUT_JSON = Path("data/processed/o3/test_block4_shifts.json")


def _load_16k_train_seq_set(samples_16k_dir: Path | None) -> set[str]:
    """Read `16k` train-split sequences if available to verify zero train-overlap."""
    if samples_16k_dir is None or not Path(samples_16k_dir).exists():
        return set()
    sdir = Path(samples_16k_dir)
    t_path = sdir / _SCALE_MOD.TRANSFORMER_16K_NAME
    l_path = sdir / _SCALE_MOD.LSTM_16K_NAME
    m_path = sdir / _SCALE_MOD.MANIFEST_16K_NAME
    if not (t_path.exists() and l_path.exists()):
        return set()
    t_seqs = read_fasta_sequences(t_path)
    l_seqs = read_fasta_sequences(l_path)
    manifest = build_or_load_split_manifest(
        path=m_path, n_samples=len(t_seqs), train_frac=0.70, val_frac=0.15, seed=42
    )
    tr_idx = get_ai_split_indices(len(t_seqs), split="train", manifest=manifest)
    out = {t_seqs[i] for i in tr_idx} | {l_seqs[i] for i in tr_idx}
    return out


def _get_ordered_real_test_pool(scope: str, seed: int) -> list[str]:
    """Deterministic ordering of locked `test.fasta` `filtered` so conditions share Real proteins."""
    real_pool = load_real_sequences("test", length_mode="filtered", allow_test=True)
    rng = np.random.default_rng(_stable_subseed("block4_real_order", scope, seed))
    perm = rng.permutation(len(real_pool))
    return [real_pool[int(i)] for i in perm]


def load_block4_condition(
    scope: str,
    condition: str,
    real_pool_ordered: list[str],
    train_16k_set: set[str],
    seed: int = 0,
) -> dict:
    """Build strict 1:1 balanced `filtered` test set for one `(scope, condition)`."""
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}")
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")

    arches = ("transformer", "lstm") if scope == "pooled" else (scope,)
    raw_ai: list[str] = []
    for arch in arches:
        reg_key = CONDITION_KEYS[condition][arch]
        raw_ai.extend(read_fasta_sequences(SAMPLE_REGISTRY[reg_key]))

    filt_ai = apply_length_mode(raw_ai, length_mode="filtered")
    overlap_cnt = 0
    if train_16k_set:
        clean_ai = []
        for s in filt_ai:
            if s in train_16k_set:
                overlap_cnt += 1
            else:
                clean_ai.append(s)
        filt_ai = clean_ai

    if len(filt_ai) > len(real_pool_ordered):
        raise RuntimeError(
            f"1:1 overflow in Block 4 ({scope}/{condition}): ai={len(filt_ai)} > real={len(real_pool_ordered)}"
        )

    real_seqs = list(real_pool_ordered[: len(filt_ai)])
    sequences = real_seqs + filt_ai
    labels = np.array([0] * len(real_seqs) + [1] * len(filt_ai), dtype=np.int64)

    rng_shuf = np.random.default_rng(_stable_subseed("block4_shuf", scope, condition, seed))
    perm = rng_shuf.permutation(len(sequences))
    sequences = [sequences[int(i)] for i in perm]
    labels = labels[perm]

    ai_lens = np.fromiter((len(s) for s in filt_ai), dtype=np.int64, count=len(filt_ai))
    return {
        "scope": scope,
        "condition": condition,
        "sequences": sequences,
        "labels": labels,
        "n_test": int(len(labels)),
        "n_real": int(len(real_seqs)),
        "n_ai": int(len(filt_ai)),
        "n_ai_raw": int(len(raw_ai)),
        "overlap_with_16k_train_removed": int(overlap_cnt),
        "ai_median_len": float(np.median(ai_lens)) if len(ai_lens) else 0.0,
        "ai_mean_len": float(np.mean(ai_lens)) if len(ai_lens) else 0.0,
    }


def _compare_shift_auroc(
    y_base: np.ndarray,
    p_base: np.ndarray,
    y_shift: np.ndarray,
    p_shift: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Two-sample stratified bootstrap test for `AUROC(shifted) - AUROC(base)`."""
    yb, pb = np.asarray(y_base, dtype=np.int64), np.asarray(p_base, dtype=np.float64)
    ys, ps = np.asarray(y_shift, dtype=np.int64), np.asarray(p_shift, dtype=np.float64)

    au_base = _fast_auroc(yb, pb)
    au_shift = _fast_auroc(ys, ps)
    delta_obs = au_shift - au_base

    pos_b, neg_b = np.flatnonzero(yb == 1), np.flatnonzero(yb == 0)
    pos_s, neg_s = np.flatnonzero(ys == 1), np.flatnonzero(ys == 0)

    rng = np.random.default_rng(int(seed))
    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        ib = np.concatenate([
            pos_b[rng.integers(0, len(pos_b), size=len(pos_b))],
            neg_b[rng.integers(0, len(neg_b), size=len(neg_b))],
        ])
        ish = np.concatenate([
            pos_s[rng.integers(0, len(pos_s), size=len(pos_s))],
            neg_s[rng.integers(0, len(neg_s), size=len(neg_s))],
        ])
        deltas[i] = _fast_auroc(ys[ish], ps[ish]) - _fast_auroc(yb[ib], pb[ib])

    centered = deltas - deltas.mean()
    p_val = 1.0 if abs(delta_obs) <= 1e-12 else float(
        (np.sum(np.abs(centered) >= abs(delta_obs)) + 1) / (n_boot + 1)
    )
    return {
        "auroc_base": float(au_base),
        "auroc_shifted": float(au_shift),
        "delta_auroc": float(delta_obs),
        "delta_auroc_ci_low": float(np.quantile(deltas, 0.025)),
        "delta_auroc_ci_high": float(np.quantile(deltas, 0.975)),
        "p_value": p_val,
        "n_boot": int(n_boot),
    }


def _fmt_ci(ci_dict: dict) -> str:
    return f"{ci_dict['point']:.3f} [{ci_dict['ci_low']:.3f}, {ci_dict['ci_high']:.3f}]"


def run_block4(
    samples_16k_dir: Path = DEFAULT_SAMPLES_16K_DIR,
    ckpt_16k_dir: Path = DEFAULT_CKPT_16K_DIR,
    out_json: Path = DEFAULT_OUT_JSON,
    seed: int = 0,
    esm_batch_size: int = 64,
    n_boot: int = 1000,
) -> dict:
    """Run zero-retraining Block 4 shifts (`best@t1.0` vs `last@t1.0` vs `best@t1.3`)."""
    import torch

    t0 = time.perf_counter()
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Locked Test Block 4 (Overfitting & Temp Shift) on {device} ...", flush=True)

    train_16k_set = _load_16k_train_seq_set(samples_16k_dir)
    print(f"Loaded {len(train_16k_set):,} 16k train AI sequences for strict 0-overlap verification", flush=True)

    datasets: dict[tuple[str, str], dict] = {}
    all_seqs: list[str] = []
    for scope in SCOPES:
        real_pool_ord = _get_ordered_real_test_pool(scope, seed=seed)
        for cond in CONDITIONS:
            ds = load_block4_condition(
                scope=scope,
                condition=cond,
                real_pool_ordered=real_pool_ord,
                train_16k_set=train_16k_set,
                seed=seed,
            )
            datasets[(scope, cond)] = ds
            all_seqs.extend(ds["sequences"])

    esm_mod = _EVAL_MOD._load_module("o3_esm_probe_mod", "10_o3_esm_probe.py")
    extractor = esm_mod.ESM2FeatureExtractor(esm_mod.ESM_MODEL_NAME, device=device)
    esm_mod.run_extractor_selftest(extractor)

    cache_16k = Path(ckpt_16k_dir) / "esm2_8m_cache_16k.npz"
    esm_cache = esm_mod._load_cache(cache_16k) if cache_16k.exists() else {}
    print(f"Loaded {len(esm_cache):,} cached ESM-2 vectors; encoding Block 4 sequences ({len(all_seqs):,} entries)...", flush=True)
    extractor.encode_sequences(all_seqs, batch_size=esm_batch_size, cache=esm_cache, show_progress=True)

    scorers = _EVAL_MOD._Locked16kScorers(
        mode="filtered",
        ckpt_16k_dir=Path(ckpt_16k_dir),
        seed=seed,
        device=device,
        esm_mod=esm_mod,
        extractor=extractor,
        esm_cache=esm_cache,
    )
    thr_map = {
        "logreg_1_2mer": float(scorers.lr_art["threshold_fpr5"]),
        "cnn_multiscale": float(scorers.cnn_thr_fpr5),
        "esm2_linear": float(scorers.esm_lin_art["threshold_fpr5"]),
        "esm2_mlp": float(scorers.esm_mlp_thr_fpr5),
    }

    conditions_out: dict[str, dict] = {sc: {} for sc in SCOPES}
    raw_probs_store: dict[tuple[str, str, str], np.ndarray] = {}

    for scope in SCOPES:
        for cond in CONDITIONS:
            ds = datasets[(scope, cond)]
            seqs, y_te = ds["sequences"], ds["labels"]
            X_esm = scorers.encode_esm(seqs, batch_size=esm_batch_size, show_progress=False)

            probs_by_model = {
                "logreg_1_2mer": scorers.score_logreg(seqs),
                "cnn_multiscale": scorers.score_cnn(seqs),
                "esm2_linear": scorers.score_esm_linear_from_feats(X_esm),
                "esm2_mlp": scorers.score_esm_mlp_from_feats(X_esm),
            }

            models_res = {}
            for m_key in MODELS_ORDER:
                yp = probs_by_model[m_key]
                raw_probs_store[(scope, cond, m_key)] = yp
                thr5 = thr_map[m_key]
                m05 = compute_binary_metrics(y_te, yp, threshold=0.5, target_fpr=0.05)
                m05["bootstrap_ci"] = bootstrap_ci(
                    y_te,
                    yp,
                    metric_names=("auroc", "accuracy", "f1", "ece", "brier_score"),
                    n_boot=n_boot,
                    seed=seed,
                )
                mf5 = compute_binary_metrics(y_te, yp, threshold=thr5, target_fpr=0.05)
                models_res[m_key] = {
                    "val_threshold_fpr5": thr5,
                    "metrics_at_05": m05,
                    "metrics_at_val_fpr5": mf5,
                    "confusion_at_05": _EVAL_MOD._confusion_dict(y_te, yp, 0.5),
                    "confusion_at_val_fpr5": _EVAL_MOD._confusion_dict(y_te, yp, thr5),
                    "mean_prob_real": float(np.mean(yp[y_te == 0])),
                    "mean_prob_ai": float(np.mean(yp[y_te == 1])),
                }

            conditions_out[scope][cond] = {
                "scope": scope,
                "condition": cond,
                "n_test": ds["n_test"],
                "n_real": ds["n_real"],
                "n_ai": ds["n_ai"],
                "n_ai_raw": ds["n_ai_raw"],
                "overlap_with_16k_train_removed": ds["overlap_with_16k_train_removed"],
                "ai_median_len": ds["ai_median_len"],
                "ai_mean_len": ds["ai_mean_len"],
                "models": models_res,
            }

    comparisons_out: dict[str, dict] = {}
    for scope in SCOPES:
        y_base = datasets[(scope, "best_t1.0")]["labels"]
        comparisons_out[scope] = {}
        for shift_cond, cmp_key in (
            ("last_t1.0", "last_t1.0_vs_best_t1.0"),
            ("best_t1.3", "best_t1.3_vs_best_t1.0"),
        ):
            y_sh = datasets[(scope, shift_cond)]["labels"]
            per_model_cmp = {}
            for m_key in MODELS_ORDER:
                per_model_cmp[m_key] = _compare_shift_auroc(
                    y_base,
                    raw_probs_store[(scope, "best_t1.0", m_key)],
                    y_sh,
                    raw_probs_store[(scope, shift_cond, m_key)],
                    n_boot=n_boot,
                    seed=seed,
                )
            comparisons_out[scope][cmp_key] = per_model_cmp

    # Build clean Markdown summary tables
    pooled_rows = []
    for m_key in MODELS_ORDER:
        for cond in CONDITIONS:
            node = conditions_out["pooled"][cond]["models"][m_key]
            m05 = node["metrics_at_05"]
            mf5 = node["metrics_at_val_fpr5"]
            if cond == "best_t1.0":
                d_str, p_str = "ref", "—"
            else:
                cmp = comparisons_out["pooled"][f"{cond}_vs_best_t1.0"][m_key]
                d_str = f"{cmp['delta_auroc']:+.3f}"
                p_str = f"{cmp['p_value']:.4f}"
            pooled_rows.append({
                "model": MODEL_LABELS[m_key],
                "cond": cond,
                "n": f"{conditions_out['pooled'][cond]['n_test']:,}",
                "auroc_ci": _fmt_ci(m05["bootstrap_ci"]["auroc"]),
                "delta": d_str,
                "pval": p_str,
                "acc": f"{m05['accuracy']:.3f}",
                "ece": f"{m05['ece']:.3f}",
                "tpr5": f"{mf5['recall']:.3f}",
            })

    arch_rows = []
    for scope in ("transformer", "lstm"):
        for m_key in ("cnn_multiscale", "esm2_mlp"):
            for cond in CONDITIONS:
                node = conditions_out[scope][cond]["models"][m_key]
                m05 = node["metrics_at_05"]
                mf5 = node["metrics_at_val_fpr5"]
                if cond == "best_t1.0":
                    d_str, p_str = "ref", "—"
                else:
                    cmp = comparisons_out[scope][f"{cond}_vs_best_t1.0"][m_key]
                    d_str = f"{cmp['delta_auroc']:+.3f}"
                    p_str = f"{cmp['p_value']:.4f}"
                arch_rows.append({
                    "arch": scope,
                    "model": MODEL_LABELS[m_key],
                    "cond": cond,
                    "auroc_ci": _fmt_ci(m05["bootstrap_ci"]["auroc"]),
                    "delta": d_str,
                    "pval": p_str,
                    "tpr5": f"{mf5['recall']:.3f}",
                })

    summary_map = {"seed": seed}
    for scope in SCOPES:
        for cond in CONDITIONS:
            summary_map[f"{scope}_{cond}_esm2_mlp_auroc"] = (
                conditions_out[scope][cond]["models"]["esm2_mlp"]["metrics_at_05"]["auroc"]
            )
    summary = aggregate_seeds({seed: summary_map})

    elapsed = round(time.perf_counter() - t0, 2)
    meta = {
        "ckpt_16k_dir": str(ckpt_16k_dir),
        "samples_16k_dir": str(samples_16k_dir),
        "length_mode": "filtered (50 <= len <= 499)",
        "real_split": "test.fasta (locked allow_test=True)",
        "seed": int(seed),
        "n_boot": int(n_boot),
        "device": str(device),
        "elapsed_sec": elapsed,
    }
    seed_payload = {
        "conditions": conditions_out,
        "comparisons": comparisons_out,
    }
    save_eval_record(
        out_path=out_json,
        experiment="o3_test_block4_shifts",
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
            experiment="o3_test_block4_shifts",
            track="O3",
            metadata=meta,
            seed_results={str(seed): seed_payload},
            summary=summary,
            comparisons={},
        )

    print("\n### Block 4 (Pooled `filtered`): Checkpoint Overfitting (`last@t1.0`) & Temp Shift (`best@t1.3`)\n")
    print(format_markdown_table(
        pooled_rows,
        [
            ("model", "Model"),
            ("cond", "Condition"),
            ("n", "n_test"),
            ("auroc_ci", "AUROC [95% CI]"),
            ("delta", "Delta vs best@1.0"),
            ("pval", "p-val"),
            ("acc", "Acc"),
            ("ece", "ECE"),
            ("tpr5", "TPR@5%FPR"),
        ],
    ))

    print("\n### Block 4 Per-Architecture Breakdown (`transformer` vs `lstm`, `filtered`)\n")
    print(format_markdown_table(
        arch_rows,
        [
            ("arch", "Generator"),
            ("model", "Model"),
            ("cond", "Condition"),
            ("auroc_ci", "AUROC [95% CI]"),
            ("delta", "Delta vs best@1.0"),
            ("pval", "p-val"),
            ("tpr5", "TPR@5%FPR"),
        ],
    ))
    print(f"\nsaved {out_json} (backup: {backup_json}) in {elapsed:.1f}s")
    return seed_payload


def _run_dry_run() -> None:
    """Pure-Python self-test verifying all 9 Block 4 sets and shift bootstrap logic without torch."""
    print("running 11b_o3_block4_shifts dry-run self-tests (no PyTorch)...\n")

    for scope in SCOPES:
        real_pool = _get_ordered_real_test_pool(scope, seed=0)
        for cond in CONDITIONS:
            ds = load_block4_condition(scope, cond, real_pool_ordered=real_pool, train_16k_set=set(), seed=0)
            assert ds["n_real"] == ds["n_ai"] > 400
            assert all(50 <= len(s) <= 499 for s in ds["sequences"])
            print(f"  [ok] {scope:<11} {cond:<9} -> n={ds['n_test']:,} (1:1), ai_med_len={ds['ai_median_len']:.1f}")

    rng = np.random.default_rng(0)
    ya = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    pa = np.clip(0.30 + 0.40 * ya + rng.normal(0, 0.12, 200), 0.01, 0.99)
    yb = np.array([0] * 110 + [1] * 110, dtype=np.int64)
    pb = np.clip(0.25 + 0.50 * yb + rng.normal(0, 0.10, 220), 0.01, 0.99)
    cmp = _compare_shift_auroc(ya, pa, yb, pb, n_boot=30, seed=0)
    assert cmp["delta_auroc"] > 0 and 0.0 < cmp["p_value"] <= 1.0
    print(f"  [ok] _compare_shift_auroc verified (delta={cmp['delta_auroc']:+.3f}, p={cmp['p_value']:.4f})")
    print("\nall 11b_o3_block4_shifts dry-run tests passed")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Block 4 checkpoint-overfitting & temperature-shift evaluation")
    ap.add_argument("--samples-16k-dir", type=Path, default=DEFAULT_SAMPLES_16K_DIR)
    ap.add_argument("--ckpt-16k-dir", type=Path, default=DEFAULT_CKPT_16K_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--esm-batch-size", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--dry-run", action="store_true", help="run pure-Python self-tests without torch")
    args = ap.parse_args()

    if args.dry_run:
        _run_dry_run()
        return

    run_block4(
        samples_16k_dir=args.samples_16k_dir,
        ckpt_16k_dir=args.ckpt_16k_dir,
        out_json=args.out_json,
        seed=args.seed,
        esm_batch_size=args.esm_batch_size,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
