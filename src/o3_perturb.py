"""
SeqGuard - Sequence Evasion & Perturbation Suite (Track O3 Robustness).

Implements biologically grounded, deterministic perturbations used to measure
provenance-detector degradation curves (matching the nucleic-acid biosecurity
screening evasion literature and SynthIDBio's mutation-rate robustness axis):

  1. Random point mutations        : uniform replacement over the 19 other AAs
  2. BLOSUM62 conservative swaps   : replacement among positive-BLOSUM62 partners
                                     (or max off-diagonal partners for C, G, P)
  3. Sequence truncation           : C-terminal, N-terminal, or interior crop

Zero PyTorch dependencies; runs identically on local CPU and Google Colab GPU.

Run directly to verify the embedded BLOSUM62 matrix against Biopython and
print empirical identity/BLOSUM62 stats on 100 real validation proteins:
    python src/o3_perturb.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from o3_data import load_real_sequences
from tokenizer import AMINO_ACIDS

AA = "".join(AMINO_ACIDS)  # "ACDEFGHIKLMNPQRSTVWY"
AA_SET = set(AA)

DEFAULT_MUTATION_RATES = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50)
DEFAULT_TRUNCATION_FRACS = (1.0, 0.90, 0.75, 0.50, 0.25)

# Standard NCBI BLOSUM62 integer substitution matrix (Henikoff & Henikoff, 1992)
# Indexed in canonical sorted AA order: A C D E F G H I K L M N P Q R S T V W Y
_BLOSUM62_ROWS = {
    "A": ( 4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -2),
    "C": ( 0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2),
    "D": (-2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3),
    "E": (-1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2),
    "F": (-2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3),
    "G": ( 0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3),
    "H": (-2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2),
    "I": (-1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1),
    "K": (-1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2),
    "L": (-1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1),
    "M": (-1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1),
    "N": (-2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2),
    "P": (-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3),
    "Q": (-1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1),
    "R": (-1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2),
    "S": ( 1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2),
    "T": ( 0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2),
    "V": ( 0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1),
    "W": (-3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2),
    "Y": (-2, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7),
}

BLOSUM62: dict[tuple[str, str], int] = {
    (a, b): score
    for a, row in _BLOSUM62_ROWS.items()
    for b, score in zip(AA, row)
}

RANDOM_PARTNERS: dict[str, tuple[str, ...]] = {
    a: tuple(b for b in AA if b != a) for a in AA
}


def _build_conservative_partners() -> dict[str, tuple[str, ...]]:
    """For each residue, collect off-diagonal partners with BLOSUM62 > 0
    (falling back to max off-diagonal score for C, G, P which have none > 0).
    """
    partners: dict[str, tuple[str, ...]] = {}
    for a in AA:
        pos = tuple(b for b in AA if b != a and BLOSUM62[(a, b)] > 0)
        if pos:
            partners[a] = pos
        else:
            max_off = max(BLOSUM62[(a, b)] for b in AA if b != a)
            partners[a] = tuple(b for b in AA if b != a and BLOSUM62[(a, b)] == max_off)
    return partners


CONSERVATIVE_PARTNERS: dict[str, tuple[str, ...]] = _build_conservative_partners()


def _eligible_positions(seq: str, preserve_start_m: bool) -> list[int]:
    start = 1 if (preserve_start_m and seq.startswith("M") and len(seq) > 1) else 0
    return [i for i in range(start, len(seq)) if seq[i] in AA_SET]


def mutate_random(
    seq: str,
    rate: float,
    rng: np.random.Generator,
    preserve_start_m: bool = True,
) -> str:
    """Uniformly mutate fraction `rate` of eligible residues to another standard AA."""
    if not (0.0 <= rate <= 1.0):
        raise ValueError(f"mutation rate must be in [0, 1], got {rate}")
    if rate == 0.0 or not seq:
        return seq

    eligible = _eligible_positions(seq, preserve_start_m=preserve_start_m)
    n_mut = int(round(len(eligible) * rate))
    if n_mut <= 0:
        return seq

    chosen = rng.choice(eligible, size=min(n_mut, len(eligible)), replace=False)
    chars = list(seq)
    for pos in chosen:
        opts = RANDOM_PARTNERS[chars[int(pos)]]
        chars[int(pos)] = opts[int(rng.integers(0, len(opts)))]
    return "".join(chars)


def mutate_blosum62(
    seq: str,
    rate: float,
    rng: np.random.Generator,
    preserve_start_m: bool = True,
) -> str:
    """Mutate fraction `rate` of eligible residues using conservative BLOSUM62 partners."""
    if not (0.0 <= rate <= 1.0):
        raise ValueError(f"mutation rate must be in [0, 1], got {rate}")
    if rate == 0.0 or not seq:
        return seq

    eligible = _eligible_positions(seq, preserve_start_m=preserve_start_m)
    n_mut = int(round(len(eligible) * rate))
    if n_mut <= 0:
        return seq

    chosen = rng.choice(eligible, size=min(n_mut, len(eligible)), replace=False)
    chars = list(seq)
    for pos in chosen:
        opts = CONSERVATIVE_PARTNERS[chars[int(pos)]]
        chars[int(pos)] = opts[int(rng.integers(0, len(opts)))]
    return "".join(chars)


def truncate_sequence(
    seq: str,
    keep_frac: float,
    mode: str = "c_term",
    min_len: int = 10,
) -> str:
    """Keep fraction `keep_frac` of `seq` from C-term (`seq[:k]`), N-term, or center."""
    if not (0.0 < keep_frac <= 1.0):
        raise ValueError(f"keep_frac must be in (0, 1], got {keep_frac}")
    if mode not in ("c_term", "n_term", "interior"):
        raise ValueError(f"unknown truncation mode {mode!r}")
    if not seq or keep_frac >= 1.0:
        return seq

    k = max(min(int(min_len), len(seq)), int(round(len(seq) * keep_frac)))
    k = min(k, len(seq))
    if mode == "c_term":
        return seq[:k]
    if mode == "n_term":
        return seq[len(seq) - k :]
    start = (len(seq) - k) // 2
    return seq[start : start + k]


def perturb_sequences(
    sequences: list[str],
    kind: str,
    level: float,
    seed: int = 0,
    preserve_start_m: bool = True,
) -> list[str]:
    """Deterministically apply a named perturbation across a list of sequences.

    Supported `kind` values:
      - "random"         : level = mutation rate in [0, 1]
      - "blosum62"       : level = mutation rate in [0, 1]
      - "trunc_c"        : level = keep_frac in (0, 1] (retains N-terminal prefix)
      - "trunc_n"        : level = keep_frac in (0, 1] (retains C-terminal suffix)
      - "trunc_interior" : level = keep_frac in (0, 1] (retains centered slice)
    """
    rng = np.random.default_rng(int(seed))
    if kind == "random":
        return [mutate_random(s, level, rng, preserve_start_m=preserve_start_m) for s in sequences]
    if kind == "blosum62":
        return [mutate_blosum62(s, level, rng, preserve_start_m=preserve_start_m) for s in sequences]
    if kind == "trunc_c":
        return [truncate_sequence(s, level, mode="c_term") for s in sequences]
    if kind == "trunc_n":
        return [truncate_sequence(s, level, mode="n_term") for s in sequences]
    if kind == "trunc_interior":
        return [truncate_sequence(s, level, mode="interior") for s in sequences]
    raise ValueError(f"unknown perturbation kind {kind!r}")


def sequence_identity(seq_a: str, seq_b: str) -> float:
    """Exact positional residue identity between two equal-length sequences."""
    if len(seq_a) != len(seq_b):
        raise ValueError(f"length mismatch: {len(seq_a)} vs {len(seq_b)}")
    if not seq_a:
        return 1.0
    return sum(a == b for a, b in zip(seq_a, seq_b)) / len(seq_a)


def mean_blosum62_change(seq_orig: str, seq_mut: str) -> float | None:
    """Mean BLOSUM62 score over mutated positions (None if identical)."""
    if len(seq_orig) != len(seq_mut):
        raise ValueError(f"length mismatch: {len(seq_orig)} vs {len(seq_mut)}")
    scores = [
        BLOSUM62[(a, b)]
        for a, b in zip(seq_orig, seq_mut)
        if a != b and (a, b) in BLOSUM62
    ]
    return float(np.mean(scores)) if scores else None


# --- self-test -------------------------------------------------------------

def run_self_tests() -> None:
    """Verify BLOSUM62 matrix, mutation mechanics, determinism, and truncation."""
    print("running o3_perturb self-tests...\n", flush=True)

    # 1. Cross-check embedded BLOSUM62 matrix against Biopython
    try:
        from Bio.Align import substitution_matrices

        bio_m = substitution_matrices.load("BLOSUM62")
        for a in AA:
            for b in AA:
                assert BLOSUM62[(a, b)] == int(bio_m[a, b]), (
                    f"BLOSUM62 mismatch at ({a},{b}): {BLOSUM62[(a, b)]} vs {int(bio_m[a, b])}"
                )
        print("  [ok] embedded BLOSUM62 matches Biopython on all 400 residue pairs")
    except ImportError:
        print("  [skip] Biopython unavailable; checking matrix symmetry only")
        for a in AA:
            for b in AA:
                assert BLOSUM62[(a, b)] == BLOSUM62[(b, a)]

    # Verify every AA has valid conservative partners (none equal to self)
    for a in AA:
        assert len(CONSERVATIVE_PARTNERS[a]) >= 1 and a not in CONSERVATIVE_PARTNERS[a]
        assert len(RANDOM_PARTNERS[a]) == 19 and a not in RANDOM_PARTNERS[a]

    # 2. Determinism & zero-rate identity
    sample_real = load_real_sequences("val", length_mode="filtered")[:100]
    assert perturb_sequences(sample_real, "random", 0.0, seed=0) == sample_real
    assert perturb_sequences(sample_real, "blosum62", 0.0, seed=0) == sample_real
    assert perturb_sequences(sample_real, "trunc_c", 1.0, seed=0) == sample_real

    r1 = perturb_sequences(sample_real, "blosum62", 0.20, seed=42)
    r2 = perturb_sequences(sample_real, "blosum62", 0.20, seed=42)
    assert r1 == r2, "perturb_sequences is not deterministic!"
    print("  [ok] zero-rate identity & seed determinism verified")

    # 3. Exact mutation rates, start-M preservation, and valid alphabet
    rand20 = perturb_sequences(sample_real, "random", 0.20, seed=0)
    blos20 = perturb_sequences(sample_real, "blosum62", 0.20, seed=0)
    for orig, mr, mb in zip(sample_real, rand20, blos20):
        assert len(orig) == len(mr) == len(mb)
        assert set(mr) <= AA_SET and set(mb) <= AA_SET
        if orig.startswith("M"):
            assert mr.startswith("M") and mb.startswith("M")
        # Identity should be close to 0.80 (within +-2% for rounding on L>=50)
        assert 0.78 <= sequence_identity(orig, mr) <= 0.82
        assert 0.78 <= sequence_identity(orig, mb) <= 0.82

    rand_scores = [s for o, m in zip(sample_real, rand20) if (s := mean_blosum62_change(o, m)) is not None]
    blos_scores = [s for o, m in zip(sample_real, blos20) if (s := mean_blosum62_change(o, m)) is not None]
    assert np.mean(blos_scores) > 1.0 and np.mean(rand_scores) < -1.0
    print(
        f"  [ok] 20% swap check: mean BLOSUM62(blosum62)={np.mean(blos_scores):+.2f} "
        f"vs random={np.mean(rand_scores):+.2f}"
    )

    # 4. Exact truncation slices
    probe = "M" + "ACDEFGHIKLMNPQRSTVWY"  # len 21
    assert truncate_sequence(probe, 0.5, mode="c_term", min_len=5) == probe[:10]
    assert truncate_sequence(probe, 0.5, mode="n_term", min_len=5) == probe[-10:]
    assert truncate_sequence(probe, 0.5, mode="interior", min_len=5) == probe[5:15]
    print("  [ok] truncation slices (c_term, n_term, interior) verified")

    # Summary table on 100 val sequences
    print("\nEmpirical check on 100 val.fasta sequences (preserve_start_m=True):\n")
    print(f"{'rate':>6}  {'rand_id':>8}  {'rand_B62':>9}  {'blos_id':>8}  {'blos_B62':>9}")
    print("-" * 48)
    for rate in DEFAULT_MUTATION_RATES:
        mr = perturb_sequences(sample_real, "random", rate, seed=0)
        mb = perturb_sequences(sample_real, "blosum62", rate, seed=0)
        id_r = np.mean([sequence_identity(o, m) for o, m in zip(sample_real, mr)])
        id_b = np.mean([sequence_identity(o, m) for o, m in zip(sample_real, mb)])
        sc_r = [s for o, m in zip(sample_real, mr) if (s := mean_blosum62_change(o, m)) is not None]
        sc_b = [s for o, m in zip(sample_real, mb) if (s := mean_blosum62_change(o, m)) is not None]
        b_r = f"{np.mean(sc_r):+8.2f}" if sc_r else "     ---"
        b_b = f"{np.mean(sc_b):+8.2f}" if sc_b else "     ---"
        print(f"{rate*100:5.0f}%  {id_r*100:7.2f}%  {b_r}   {id_b*100:7.2f}%  {b_b}")
    print("\nall o3_perturb self-tests passed")


if __name__ == "__main__":
    run_self_tests()
