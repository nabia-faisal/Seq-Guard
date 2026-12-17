"""
SeqGuard - shared O3 provenance-detection data loader.

Every O3 model (Step 4 baselines & anomaly detection, Step 5 CNN & Transformer,
Step 6 evasion & cross-generator evaluation) loads Real and AI-generated
sequences through this module so every experiment uses identical splits and
length-trap protections.

Key guarantees
--------------
  1. Homology-safe Real splits: Train, Val, and Test real proteins come strictly
     from Stage 1's frozen 50%-identity clustered splits (train/val/test.fasta).
  2. Index-aligned AI splits (o3_splits.json): Each 1,000-sequence AI sample
     file is partitioned once (700 Train / 150 Val / 150 Test) using frozen
     indices. Reusing those exact indices across `best` and `_last` files
     prevents RNG-coupled sample pairs from leaking across train and test.
  3. Test-set vault guard: `split="test"` raises PermissionError unless
     `allow_test=True` is explicitly passed in final Step 6 evaluation.
  4. Degenerate temperature guard: `t=0.7` sample sets raise ValueError unless
     `allow_degenerate=True` is explicitly passed.
  5. Three-tier length-trap control:
       - "raw"      : untouched sequences (real-world deployment behavior)
       - "filtered" : keeps 50 <= len <= 499 (removes <50 stubs & ==500 caps)
       - "crop128"  : centered 128-residue interior crop on len >= 128
                      (eliminates all length & N-terminal M clues)
  6. Plug-and-play Generator B support: `generator` accepts any registry key,
     "pooled" ("transformer" + "lstm"), or any external FASTA path.

Run directly to generate `data/processed/o3/o3_splits.json`, run self-tests,
and print a summary table:
    python src/o3_data.py
"""

from __future__ import annotations

import functools
import json
import zlib
from pathlib import Path

import numpy as np

SPLIT_DIR = Path("data/processed/splits")
SAMPLE_DIR = Path("data/processed/samples")
O3_DIR = Path("data/processed/o3")
MANIFEST_PATH = O3_DIR / "o3_splits.json"

SAMPLE_REGISTRY = {
    "transformer": SAMPLE_DIR / "transformer_t1.0_seed0.fasta",
    "lstm": SAMPLE_DIR / "lstm_t1.0_seed0.fasta",
    "transformer_last": SAMPLE_DIR / "transformer_last_t1.0_seed0.fasta",
    "lstm_last": SAMPLE_DIR / "lstm_last_t1.0_seed0.fasta",
    "transformer_t1.3": SAMPLE_DIR / "transformer_t1.3_seed0.fasta",
    "lstm_t1.3": SAMPLE_DIR / "lstm_t1.3_seed0.fasta",
    "transformer_t0.7": SAMPLE_DIR / "transformer_t0.7_seed0.fasta",
    "lstm_t0.7": SAMPLE_DIR / "lstm_t0.7_seed0.fasta",
}

DEGENERATE_GENERATORS = {"transformer_t0.7", "lstm_t0.7"}
LENGTH_MODES = ("raw", "filtered", "crop128")
VALID_SPLITS = ("train", "val", "test")


def read_fasta_records(path: str | Path) -> list[tuple[str, str]]:
    """Read a FASTA file into a list of (header, sequence) tuples."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"FASTA file not found: {path}")
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)
        if header is not None:
            records.append((header, "".join(chunks)))
    return records


@functools.lru_cache(maxsize=32)
def _cached_read_fasta_sequences(path_str: str) -> tuple[str, ...]:
    """Cached FASTA sequence reader to avoid re-reading large splits repeatedly."""
    return tuple(seq for _, seq in read_fasta_records(path_str))


def read_fasta_sequences(path: str | Path) -> list[str]:
    """Read only sequence strings from a FASTA file."""
    return list(_cached_read_fasta_sequences(str(Path(path).resolve())))


def _stable_subseed(*parts) -> int:
    """Deterministic cross-process 31-bit seed from arbitrary components."""
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return zlib.crc32(key) % (2 ** 31 - 1)


def _compute_split_indices(
    n_samples: int,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, list[int]]:
    """Deterministically partition 0..n_samples-1 into train/val/test index lists."""
    if n_samples < 3:
        raise ValueError(f"need at least 3 samples to split, got {n_samples}")
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0")

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_samples).tolist()
    n_train = int(round(n_samples * train_frac))
    n_val = int(round(n_samples * val_frac))
    n_test = n_samples - n_train - n_val
    if n_train < 1 or n_val < 1 or n_test < 1:
        raise ValueError("each split must contain at least 1 sample")

    return {
        "train": sorted(int(i) for i in perm[:n_train]),
        "val": sorted(int(i) for i in perm[n_train:n_train + n_val]),
        "test": sorted(int(i) for i in perm[n_train + n_val:]),
    }


def _validate_manifest(manifest: dict, expected_n: int = 1000) -> None:
    """Ensure split manifest is disjoint and covers 0..n_samples-1 cleanly."""
    n = int(manifest["n_samples"])
    if n != expected_n:
        raise ValueError(f"manifest n_samples={n} != expected {expected_n}")
    splits = manifest["splits"]
    sets = [set(splits[k]) for k in VALID_SPLITS]
    if len(sets[0] & sets[1]) or len(sets[0] & sets[2]) or len(sets[1] & sets[2]):
        raise ValueError("manifest splits overlap!")
    union = sets[0] | sets[1] | sets[2]
    if union != set(range(n)):
        raise ValueError("manifest splits do not cover 0..n_samples-1")


def build_or_load_split_manifest(
    path: str | Path = MANIFEST_PATH,
    n_samples: int = 1000,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> dict:
    """Load frozen O3 AI sample split manifest, or create and freeze it once."""
    path = Path(path)
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        _validate_manifest(manifest, expected_n=n_samples)
        return manifest

    splits = _compute_split_indices(
        n_samples=n_samples, train_frac=train_frac, val_frac=val_frac, seed=seed
    )
    manifest = {
        "n_samples": int(n_samples),
        "train_frac": float(train_frac),
        "val_frac": float(val_frac),
        "test_frac": float(round(1.0 - train_frac - val_frac, 6)),
        "seed": int(seed),
        "note": (
            "Shared index-aligned split across all 1,000-sample AI files so "
            "RNG-coupled best.pt and last.pt samples never leak across train/test."
        ),
        "splits": splits,
    }
    _validate_manifest(manifest, expected_n=n_samples)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(manifest, indent=2) + "\n")
    return manifest


def get_ai_split_indices(
    n_total: int,
    split: str,
    manifest: dict | None = None,
    seed: int = 42,
) -> list[int]:
    """Return frozen split indices for an AI sample set of size `n_total`."""
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
    if manifest is None:
        manifest = build_or_load_split_manifest()
    if n_total == int(manifest["n_samples"]):
        return list(manifest["splits"][split])
    # Fallback for external sample files of another size (e.g., future Generator B).
    return _compute_split_indices(
        n_samples=n_total,
        train_frac=manifest["train_frac"],
        val_frac=manifest["val_frac"],
        seed=seed,
    )[split]


def apply_length_mode(
    sequences: list[str],
    length_mode: str = "filtered",
    crop_len: int = 128,
) -> list[str]:
    """Apply one of the three O3 length-confound controls.

      - raw      : untouched sequences
      - filtered : keep only 50 <= len(seq) <= 499
      - crop128  : keep len(seq) >= crop_len and take centered interior slice
                   s[start : start + crop_len]
    """
    if length_mode not in LENGTH_MODES:
        raise ValueError(f"length_mode must be one of {LENGTH_MODES}, got {length_mode!r}")
    if length_mode == "raw":
        return list(sequences)
    if length_mode == "filtered":
        return [s for s in sequences if 50 <= len(s) <= 499]
    # crop128
    out: list[str] = []
    for s in sequences:
        if len(s) >= crop_len:
            start = (len(s) - crop_len) // 2
            out.append(s[start : start + crop_len])
    return out


def _guard_test_split(split: str, allow_test: bool) -> None:
    """Prevent accidental test-set evaluation during development."""
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
    if split == "test" and not allow_test:
        raise PermissionError(
            "split='test' is locked during development. Pass allow_test=True "
            "only in final Step 6 evaluation."
        )


def load_real_sequences(
    split: str,
    length_mode: str = "filtered",
    allow_test: bool = False,
    split_dir: str | Path = SPLIT_DIR,
    crop_len: int = 128,
) -> list[str]:
    """Load Real protein sequences strictly from Stage 1's frozen split FASTA."""
    _guard_test_split(split, allow_test)
    path = Path(split_dir) / f"{split}.fasta"
    seqs = read_fasta_sequences(path)
    return apply_length_mode(seqs, length_mode=length_mode, crop_len=crop_len)


def _resolve_generator_paths(
    generator: str | Path,
    allow_degenerate: bool = False,
) -> list[Path]:
    """Resolve a generator key, 'pooled'/'gen_a', or FASTA path to file path(s)."""
    if isinstance(generator, Path) or (
        isinstance(generator, str)
        and generator not in SAMPLE_REGISTRY
        and generator not in ("pooled", "gen_a")
    ):
        p = Path(generator)
        if not p.exists():
            raise ValueError(
                f"unknown generator {generator!r}; expected one of "
                f"{sorted(SAMPLE_REGISTRY) + ['pooled', 'gen_a']} or an existing FASTA path"
            )
        if ("_t0.7_" in p.name or "t0.7" in p.stem) and not allow_degenerate:
            raise ValueError(
                f"{p.name} appears to be a degenerate temperature-0.7 set. "
                "Pass allow_degenerate=True only for explicit diagnostic checks."
            )
        return [p]

    name = str(generator)
    if name in ("pooled", "gen_a"):
        return [SAMPLE_REGISTRY["transformer"], SAMPLE_REGISTRY["lstm"]]
    if name in DEGENERATE_GENERATORS and not allow_degenerate:
        raise ValueError(
            f"generator={name!r} is a degenerate temperature-0.7 collapse set "
            "(poly-Q / cap-hitting). Pass allow_degenerate=True only for explicit diagnostics."
        )
    return [SAMPLE_REGISTRY[name]]


def load_ai_sequences(
    generator: str | Path,
    split: str,
    length_mode: str = "filtered",
    allow_test: bool = False,
    allow_degenerate: bool = False,
    manifest_path: str | Path = MANIFEST_PATH,
    crop_len: int = 128,
) -> list[str]:
    """Load AI-generated sequences for a split, applying index splitting BEFORE filtering."""
    _guard_test_split(split, allow_test)
    paths = _resolve_generator_paths(generator, allow_degenerate=allow_degenerate)
    manifest = build_or_load_split_manifest(manifest_path)

    selected: list[str] = []
    for path in paths:
        all_seqs = read_fasta_sequences(path)
        idx = get_ai_split_indices(len(all_seqs), split=split, manifest=manifest)
        selected.extend(all_seqs[i] for i in idx)

    return apply_length_mode(selected, length_mode=length_mode, crop_len=crop_len)


def _length_summary(seqs: list[str]) -> dict:
    """Compute concise length summary stats for metadata logging."""
    if not seqs:
        return {"n": 0, "min": None, "median": None, "mean": None, "max": None}
    arr = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=len(seqs))
    return {
        "n": int(len(arr)),
        "min": int(arr.min()),
        "median": float(np.median(arr)),
        "mean": float(arr.mean()),
        "max": int(arr.max()),
    }


def load_o3_dataset(
    generator: str | Path,
    split: str,
    length_mode: str = "filtered",
    real_ratio: float | None = 1.0,
    seed: int = 0,
    epoch: int = 0,
    allow_test: bool = False,
    allow_degenerate: bool = False,
    shuffle: bool = True,
    split_dir: str | Path = SPLIT_DIR,
    manifest_path: str | Path = MANIFEST_PATH,
    crop_len: int = 128,
) -> dict:
    """Build a Real (0) vs AI (1) dataset for the given generator, split, and length mode.

    Parameters
    ----------
    real_ratio : float or None
        Ratio of Real sequences to AI sequences. Default 1.0 produces a 50/50
        balanced dataset. Pass `None` to return the entire Real split pool
        (useful for Anomaly Detection training or full-split FPR evaluation).
    epoch : int
        Included in the Real-subsampling seed ONLY when `split == "train"`,
        so neural detectors see fresh balanced Real samples each epoch while
        `val` and `test` remain strictly invariant across epochs.
    """
    _guard_test_split(split, allow_test)
    ai_seqs = load_ai_sequences(
        generator=generator,
        split=split,
        length_mode=length_mode,
        allow_test=allow_test,
        allow_degenerate=allow_degenerate,
        manifest_path=manifest_path,
        crop_len=crop_len,
    )
    real_pool = load_real_sequences(
        split=split,
        length_mode=length_mode,
        allow_test=allow_test,
        split_dir=split_dir,
        crop_len=crop_len,
    )

    if real_ratio is None:
        real_seqs = real_pool
    else:
        if real_ratio <= 0:
            raise ValueError(f"real_ratio must be > 0 or None, got {real_ratio}")
        n_target = min(len(real_pool), max(1, int(round(len(ai_seqs) * real_ratio))))
        draw_epoch = int(epoch) if split == "train" else 0
        rng = np.random.default_rng(_stable_subseed("real_subsample", split, length_mode, seed, draw_epoch))
        chosen = rng.choice(len(real_pool), size=n_target, replace=False)
        real_seqs = [real_pool[int(i)] for i in sorted(chosen)]

    sequences = real_seqs + ai_seqs
    labels = np.array([0] * len(real_seqs) + [1] * len(ai_seqs), dtype=np.int64)

    if shuffle and len(sequences) > 1:
        shuf_epoch = int(epoch) if split == "train" else 0
        rng_shuf = np.random.default_rng(_stable_subseed("shuffle", str(generator), split, length_mode, seed, shuf_epoch))
        perm = rng_shuf.permutation(len(sequences))
        sequences = [sequences[int(i)] for i in perm]
        labels = labels[perm]

    return {
        "sequences": sequences,
        "labels": labels,
        "real_sequences": real_seqs,
        "ai_sequences": ai_seqs,
        "meta": {
            "generator": str(generator),
            "split": split,
            "length_mode": length_mode,
            "real_ratio": real_ratio,
            "seed": int(seed),
            "epoch": int(epoch) if split == "train" else 0,
            "n_total": len(sequences),
            "n_real_pool": len(real_pool),
            "real": _length_summary(real_seqs),
            "ai": _length_summary(ai_seqs),
        },
    }


# --- self-test & summary ---------------------------------------------------

def _run_self_tests() -> None:
    print("running o3_data self-tests...\n")

    # 1. Split manifest creation / validation: 700 / 150 / 150 disjoint coverage
    manifest = build_or_load_split_manifest()
    assert len(manifest["splits"]["train"]) == 700
    assert len(manifest["splits"]["val"]) == 150
    assert len(manifest["splits"]["test"]) == 150
    print(f"  [ok] split manifest frozen at {MANIFEST_PATH} (700 / 150 / 150)")

    # 2. Index alignment across best.pt and last.pt (prevents RNG leakage)
    idx_best_tr = set(get_ai_split_indices(1000, "train", manifest))
    idx_last_te = set(get_ai_split_indices(1000, "test", manifest))
    assert idx_best_tr.isdisjoint(idx_last_te), "best train and last test indices overlap!"
    assert get_ai_split_indices(1000, "val", manifest) == manifest["splits"]["val"]
    print("  [ok] best/last index alignment strictly disjoint across train/val/test")

    # 3. Test-set vault guard
    for fn_call in (
        lambda: load_real_sequences("test"),
        lambda: load_ai_sequences("transformer", "test"),
        lambda: load_o3_dataset("lstm", "test"),
    ):
        try:
            fn_call()
            raise AssertionError("expected PermissionError on split='test' without allow_test=True")
        except PermissionError:
            pass
    assert len(load_ai_sequences("transformer", "test", length_mode="raw", allow_test=True)) == 150
    print("  [ok] test-set vault guard blocks accidental access, allows allow_test=True")

    # 4. Degenerate temperature 0.7 guard
    for bad_gen in ("transformer_t0.7", "lstm_t0.7"):
        try:
            load_ai_sequences(bad_gen, "val")
            raise AssertionError(f"expected ValueError for {bad_gen}")
        except ValueError:
            pass
    print("  [ok] degenerate t=0.7 guard rejects accidental training/loading")

    # 5. Filtered mode enforces 50 <= len <= 499
    ds_filt = load_o3_dataset("lstm", "val", length_mode="filtered", seed=0)
    assert all(50 <= len(s) <= 499 for s in ds_filt["sequences"])
    assert len(ds_filt["ai_sequences"]) < 150  # LSTM val has capped or <50 sequences removed
    print(f"  [ok] filtered mode enforces 50..499 (LSTM val AI: {len(ds_filt['ai_sequences'])}/150 kept)")

    # 6. Crop128 mode enforces exact length 128
    ds_crop = load_o3_dataset("transformer", "val", length_mode="crop128", seed=0)
    assert all(len(s) == 128 for s in ds_crop["sequences"])
    print(f"  [ok] crop128 mode enforces exact len == 128 (Transformer val AI: {len(ds_crop['ai_sequences'])}/150 kept)")

    # 7. Epoch sampling: train draws fresh Real proteins per epoch; val stays identical
    tr_e0 = load_o3_dataset("transformer", "train", length_mode="filtered", seed=0, epoch=0, shuffle=False)
    tr_e1 = load_o3_dataset("transformer", "train", length_mode="filtered", seed=0, epoch=1, shuffle=False)
    assert tr_e0["ai_sequences"] == tr_e1["ai_sequences"], "train AI sequences changed across epochs!"
    assert tr_e0["real_sequences"] != tr_e1["real_sequences"], "train real subsample did not refresh across epochs!"
    va_e0 = load_o3_dataset("transformer", "val", length_mode="filtered", seed=0, epoch=0, shuffle=False)
    va_e1 = load_o3_dataset("transformer", "val", length_mode="filtered", seed=0, epoch=1, shuffle=False)
    assert va_e0["real_sequences"] == va_e1["real_sequences"], "val changed across epochs!"
    print("  [ok] train refreshes Real subsample per epoch; val remains invariant")

    # 8. Pooled Generator A + arbitrary FASTA Path loading (Generator B readiness)
    ds_pool = load_o3_dataset("pooled", "train", length_mode="raw", seed=0)
    assert len(ds_pool["ai_sequences"]) == 1400 and len(ds_pool["real_sequences"]) == 1400
    ds_path = load_o3_dataset(SAMPLE_REGISTRY["lstm_t1.3"], "val", length_mode="raw", seed=0)
    assert len(ds_path["ai_sequences"]) == 150
    print("  [ok] pooled (1400/1400) and arbitrary FASTA Path loading work cleanly")

    # 9. Anomaly detection full real-pool mode
    ds_anom = load_o3_dataset("transformer", "train", length_mode="filtered", real_ratio=None, shuffle=False)
    assert len(ds_anom["real_sequences"]) > 40000 and 690 <= len(ds_anom["ai_sequences"]) <= 700
    print(f"  [ok] real_ratio=None loads full train real pool ({len(ds_anom['real_sequences']):,} real seqs)")

    print("\nall o3_data self-tests passed\n")


def _print_summary_table() -> None:
    print("Dataset counts & median lengths across splits and length modes (seed=0):\n")
    header = f"{'generator':<13} {'split':<6} {'mode':<9} {'n_real':>7} {'n_ai':>6} {'med_real':>9} {'med_ai':>7}"
    print(header)
    print("-" * len(header))
    for gen in ("transformer", "lstm", "pooled"):
        for split in ("train", "val"):
            for mode in LENGTH_MODES:
                ds = load_o3_dataset(gen, split, length_mode=mode, seed=0)
                m = ds["meta"]
                print(
                    f"{gen:<13} {split:<6} {mode:<9} "
                    f"{m['real']['n']:>7} {m['ai']['n']:>6} "
                    f"{m['real']['median']:>9.1f} {m['ai']['median']:>7.1f}"
                )


if __name__ == "__main__":
    _run_self_tests()
    _print_summary_table()
