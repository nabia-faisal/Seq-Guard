"""
SeqGuard - Step 4: the n-gram reference baseline.

This script has two jobs.

1. It is the approved reference baseline for O2 (memorisation). The published
   ProtT5 memorisation probe used n-gram language models the same way, as a
   statistical floor against which a neural model's behaviour is judged, so
   matching that setup keeps our numbers comparable to theirs.

2. It is the sanity check on the clustered split. Train and test perplexity
   should differ clearly. If they are nearly identical, homologous sequences
   leaked across the split despite clustering, and every memorisation number
   built on it would be contaminated. Better to find that out now than after
   two people have built on it.

Order matters: n and the smoothing constant are chosen on VALIDATION only.
The test set is scored exactly once, at the end, with the chosen settings.

Run from the project root:
    python src/04_ngram_baseline.py
"""

import json
import math
import sys
from collections import defaultdict, Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer import Tokenizer, BOS, EOS

SPLIT_DIR = Path("data/processed/splits")
OUT = Path("data/processed/ngram_baseline.json")

# Orders and smoothing constants to try. Both chosen on validation.
ORDERS = [2, 3, 4, 5]
SMOOTHING = [0.01, 0.1, 1.0]


class NgramLM:
    """Residue-level n-gram language model with add-k smoothing.

    Person 2: import this, call logprob(sequence) to score a sequence under
    the baseline, or perplexity(sequences) for a set.
    """

    def __init__(self, n, k, tokenizer):
        if n < 2:
            raise ValueError("n must be at least 2")
        self.n = n
        self.k = k
        self.tok = tokenizer
        self.counts = defaultdict(Counter)   # context tuple -> Counter(next token)
        self.totals = Counter()              # context tuple -> total count

        # Only real residues and EOS are ever predicted. BOS is context only,
        # so it is excluded from the smoothing denominator.
        self.predictable = [t for t in tokenizer.tokens if t not in ("<pad>", BOS, "<unk>")]
        self.V = len(self.predictable)

    def _padded(self, seq):
        """Sequence -> token list with (n-1) BOS in front and EOS at the end."""
        return [BOS] * (self.n - 1) + self.tok.split(seq) + [EOS]

    def fit(self, sequences):
        for seq in sequences:
            toks = self._padded(seq)
            for i in range(self.n - 1, len(toks)):
                ctx = tuple(toks[i - self.n + 1:i])
                self.counts[ctx][toks[i]] += 1
                self.totals[ctx] += 1
        return self

    def logprob(self, seq):
        """Natural-log probability of one sequence, including its EOS."""
        toks = self._padded(seq)
        total = 0.0
        for i in range(self.n - 1, len(toks)):
            ctx = tuple(toks[i - self.n + 1:i])
            num = self.counts[ctx][toks[i]] + self.k
            den = self.totals[ctx] + self.k * self.V
            total += math.log(num / den)
        return total

    def perplexity(self, sequences):
        """Per-token perplexity over a set of sequences."""
        logp, ntok = 0.0, 0
        for seq in sequences:
            logp += self.logprob(seq)
            ntok += len(self.tok.split(seq)) + 1   # +1 for EOS
        return math.exp(-logp / ntok) if ntok else float("inf")


def read_sequences(path):
    out, cur = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if cur:
                    out.append("".join(cur))
                    cur = []
            else:
                cur.append(line.strip())
    if cur:
        out.append("".join(cur))
    return out


def main():
    for s in ("train", "val", "test"):
        if not (SPLIT_DIR / f"{s}.fasta").exists():
            sys.exit(f"{SPLIT_DIR}/{s}.fasta not found - run step 2 first.")

    tok = Tokenizer("residue")
    train = read_sequences(SPLIT_DIR / "train.fasta")
    val = read_sequences(SPLIT_DIR / "val.fasta")
    test = read_sequences(SPLIT_DIR / "test.fasta")
    print(f"train {len(train)}  val {len(val)}  test {len(test)}\n")

    # --- select n and k on validation -------------------------------------
    results = []
    best = None
    print(f"{'n':>2} {'k':>6} {'train ppl':>11} {'val ppl':>11}")
    for n in ORDERS:
        model = NgramLM(n, SMOOTHING[0], tok).fit(train)
        for k in SMOOTHING:
            model.k = k                      # counts do not depend on k
            tr = model.perplexity(train)
            va = model.perplexity(val)
            results.append({"n": n, "k": k, "train_ppl": tr, "val_ppl": va})
            print(f"{n:>2} {k:>6} {tr:>11.4f} {va:>11.4f}")
            if best is None or va < best["val_ppl"]:
                best = {"n": n, "k": k, "train_ppl": tr, "val_ppl": va}

    # --- score the test set once, with the chosen settings ----------------
    print(f"\nchosen on validation: n={best['n']}, k={best['k']}")
    final = NgramLM(best["n"], best["k"], tok).fit(train)
    test_ppl = final.perplexity(test)

    uniform = float(final.V)   # perplexity of guessing uniformly at random

    print(f"\n  uniform random   {uniform:>9.4f}")
    print(f"  train            {best['train_ppl']:>9.4f}")
    print(f"  validation       {best['val_ppl']:>9.4f}")
    print(f"  test             {test_ppl:>9.4f}")

    # --- the split sanity check -------------------------------------------
    gap = test_ppl - best["train_ppl"]
    rel = gap / best["train_ppl"]
    print(f"\n  test - train gap  {gap:+.4f}  ({rel:+.1%})")
    if rel < 0.01:
        verdict = ("SUSPICIOUS: test is barely harder than train. Homologs may "
                   "have leaked across the split - investigate before building on it.")
    elif rel > 0.50:
        verdict = ("SUSPICIOUS: test is far harder than train. The splits may not "
                   "be drawn from the same distribution - investigate.")
    else:
        verdict = ("OK: test is measurably harder than train, as it should be on a "
                   "clustered split.")
    print(f"  {verdict}\n")

    with open(OUT, "w", newline="\n") as fh:
        json.dump({
            "tokenizer": "residue",
            "selection": {"orders": ORDERS, "smoothing": SMOOTHING, "chosen": best},
            "sweep": results,
            "uniform_ppl": uniform,
            "test_ppl": test_ppl,
            "test_minus_train": gap,
            "test_minus_train_relative": rel,
            "verdict": verdict,
        }, fh, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
