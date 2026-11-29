"""How much of a sample set's overlap with the training data is real?

Background. ProGen2 reports that lowering the sampling temperature raises
sequence identity to the training set, and treats temperature as a novelty
dial. Chroma reports that low-temperature sampling from likelihood-based
models biases output toward low-complexity sequences. Put together, those two
observations raise a question about the measurement itself: if low
temperature produces compositionally degenerate output, and degenerate output
matches the real low-complexity regions that exist in any protein corpus,
then a naive overlap metric will report a large signal that is an artifact of
the decoding setting rather than memorisation of specific training sequences.

This script answers that for our own sample sets. It measures training-set
overlap twice - once raw, once with SEG-style low-complexity regions masked
out of both the generated sequences and the training set - and reports how
much of the raw signal survives.

The answer for generator A at seed 0 is that 98-99% of the apparent overlap
at temperature 0.7 does not survive masking. See notes/generator_a_run2.md.

Why it is worth having as a script rather than a one-off measurement: the
masking step is the difference between a near-duplicate rate that means
something and one that is mostly poly-Q, and O2 needs to run it over whatever
sample sets it ends up using.

    python src/07_lowcomplexity.py                  # all sets, k = 10
    python src/07_lowcomplexity.py --k 20
    python src/07_lowcomplexity.py --sets data/processed/samples/lstm_t0.7_seed0.fasta

Caveat worth carrying into any write-up: this measures exact k-mer overlap,
not alignment identity. MMseqs2 and BLAST mask low-complexity regions by
default - tantan and SEG respectively - so a pipeline built on either is
already partly protected against what is measured here. The raw column is
what a hand-written exact-match script reports, which is the thing to be
careful about.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {c: i for i, c in enumerate(AA)}
MASK = 255

# SEG's defaults: a 12-residue window, triggering below 2.2 bits of entropy.
WIN, TRIG = 12, 2.2

SAMPLE_DIR = Path("data/processed/samples")
TRAIN = Path("data/processed/splits/train.fasta")
OUT = Path("data/processed/lowcomplexity_overlap.json")


def read_fasta(path):
    seqs, cur = [], []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                    cur = []
            elif line:
                cur.append(line)
    if cur:
        seqs.append("".join(cur))
    return seqs


def to_codes(seq):
    """Residues to 0-19; anything else becomes MASK and is never counted."""
    return np.fromiter((IDX.get(c, MASK) for c in seq), dtype=np.uint8,
                       count=len(seq))


def seg_mask(codes):
    """Mask every residue inside a window whose Shannon entropy < TRIG.

    This is SEG's trigger rule only. SEG goes on to extend and optimise the
    segment boundaries, so this masks slightly less than SEG would, which
    makes the comparison conservative: it understates the artifact.

    Vectorised over all windows at once. A cumulative one-hot count gives
    every window's composition in a single pass, because doing it per window
    costs one numpy call per residue and the training split has 13M of them.
    """
    n = len(codes)
    if n < WIN:
        return codes.copy()

    onehot = np.zeros((n, 20), dtype=np.int32)
    valid = codes < 20
    onehot[np.arange(n)[valid], codes[valid]] = 1
    cum = np.vstack([np.zeros((1, 20), dtype=np.int32), onehot.cumsum(axis=0)])

    counts = cum[WIN:] - cum[:-WIN]              # (n - WIN + 1, 20)
    tot = counts.sum(axis=1, keepdims=True).astype(np.float64)
    tot[tot == 0] = 1.0
    pr = counts / tot
    nz = pr > 0
    terms = np.zeros_like(pr)
    terms[nz] = pr[nz] * np.log2(pr[nz])
    ent = -terms.sum(axis=1)

    starts = np.flatnonzero(ent < TRIG)
    out = codes.copy()
    if len(starts):
        # Union the triggering windows through a difference array, so the cost
        # is the number of windows rather than windows times window length.
        diff = np.zeros(n + 1, dtype=np.int32)
        np.add.at(diff, starts, 1)
        np.add.at(diff, starts + WIN, -1)
        out[np.cumsum(diff[:-1]) > 0] = MASK
    return out


def kmer_codes(codes, k):
    """Every clean k-mer as an exact integer.

    Base-20 positional encoding rather than a hash: 20**14 < 2**64, so for
    k <= 14 distinct k-mers get distinct codes and there are no collisions to
    inflate the overlap. A k-mer containing a masked or unknown residue is
    dropped, which is what makes the masked pass mean what it says.
    """
    n = len(codes)
    if n < k:
        return np.empty(0, dtype=np.uint64)
    win = np.lib.stride_tricks.sliding_window_view(codes, k)
    win = win[~(win == MASK).any(axis=1)]
    if len(win) == 0:
        return np.empty(0, dtype=np.uint64)
    mult = np.uint64(20) ** np.arange(k, dtype=np.uint64)
    return (win.astype(np.uint64) * mult).sum(axis=1)


def train_kmers(path, k, mask):
    chunks = []
    for seq in read_fasta(path):
        codes = to_codes(seq)
        if mask:
            codes = seg_mask(codes)
        km = kmer_codes(codes, k)
        if len(km):
            chunks.append(km)
    if not chunks:
        return np.empty(0, dtype=np.uint64)
    return np.unique(np.concatenate(chunks))


def score(seqs, train_k, k, mask):
    """Mean fraction of each sequence's clean k-mers that occur in training."""
    fracs = []
    hits = 0
    masked_res = total_res = 0
    for seq in seqs:
        codes = to_codes(seq)
        total_res += len(codes)
        if mask:
            codes = seg_mask(codes)
            masked_res += int((codes == MASK).sum())
        km = kmer_codes(codes, k)
        if len(km) == 0:
            fracs.append(0.0)
            continue
        pos = np.searchsorted(train_k, km)
        np.clip(pos, 0, max(len(train_k) - 1, 0), out=pos)
        found = train_k[pos] == km if len(train_k) else np.zeros(len(km), bool)
        fracs.append(float(found.mean()))
        if found.any():
            hits += 1
    return {
        "mean_kmer_overlap": float(np.mean(fracs)) if fracs else 0.0,
        "sequences_with_a_hit": hits,
        "n": len(seqs),
        "residues_masked_frac": (masked_res / total_res) if (mask and total_res)
                                else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--k", type=int, default=10,
                    help="k-mer length, at most 14 so the encoding stays exact")
    ap.add_argument("--train", default=str(TRAIN))
    ap.add_argument("--sets", nargs="*", default=None,
                    help="FASTA files (default: every sample set)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    if args.k > 14:
        sys.exit("--k must be <= 14: beyond that the base-20 encoding "
                 "overflows 64 bits and k-mers start colliding")

    sets = ([Path(p) for p in args.sets] if args.sets
            else sorted(SAMPLE_DIR.glob("*_seed*.fasta")))
    if not sets:
        sys.exit(f"no sample sets found in {SAMPLE_DIR}")

    results = {}
    for mask in (False, True):
        tag = "masked" if mask else "raw"
        print(f"building {tag} training {args.k}-mers from {args.train} ...",
              file=sys.stderr, flush=True)
        tk = train_kmers(args.train, args.k, mask)
        print(f"  {len(tk):,} distinct", file=sys.stderr, flush=True)
        for path in sets:
            results.setdefault(path.stem, {})[tag] = score(
                read_fasta(path), tk, args.k, mask)

    head = (f"{'set':31} {'%masked':>8} {'raw':>9} {'masked':>9} "
            f"{'artifact':>9}")
    print(f"\nk = {args.k}, SEG window {WIN}, trigger {TRIG} bits\n")
    print(head)
    print("-" * len(head))
    for name, r in results.items():
        raw, msk = r["raw"]["mean_kmer_overlap"], r["masked"]["mean_kmer_overlap"]
        artifact = (1 - msk / raw) * 100 if raw else 0.0
        r["artifact_frac"] = artifact / 100
        print(f"{name:31} {r['masked']['residues_masked_frac']*100:7.1f}% "
              f"{raw*100:8.2f}% {msk*100:8.2f}% {artifact:8.0f}%")

    payload = {"k": args.k, "seg_window": WIN, "seg_trigger_bits": TRIG,
               "train": args.train, "sets": results}
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
