"""
SeqGuard - training curves for generator A.

Reads the history.json that 05_train.py writes for each run and draws one
figure: validation perplexity for every architecture, train perplexity as a
faint companion line, and the n-gram baseline as a horizontal reference.

Why train *and* validation on the same axes: the single most important thing
to read off this figure is not which model scores best, it is whether a model
has converged. A run whose validation curve is still falling has not been
given its budget and must not be compared with one that has. A run whose
train curve keeps falling while validation rises has started memorising -
which for O2 is the regime of interest, not a failure.

Perplexity, not loss, on the y axis: the n-gram baseline is quoted in
perplexity and the two have to be readable against each other.

Run from the project root:
    python src/06_curves.py
    python src/06_curves.py --history models/transformer_seed0/history.json \
                            models/lstm_seed0/history.json
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # no display on Colab or a headless box
import matplotlib.pyplot as plt

DEFAULT_HISTORY = [
    Path("data/processed/samples/history_transformer_seed0.json"),
    Path("data/processed/samples/history_lstm_seed0.json"),
]
BASELINE = Path("data/processed/ngram_baseline.json")
OUT = Path("docs/figures/generator_a_curves.png")

# One colour per architecture; validation solid, train dashed and faded.
COLOURS = {"transformer": "#1f77b4", "lstm": "#d62728"}


def load(path):
    d = json.loads(Path(path).read_text())
    h = d["history"]
    arch = d["config"]["arch"]
    best = min(h, key=lambda e: e["val_ppl"])
    return {
        "arch": arch,
        "epochs": [e["epoch"] for e in h],
        "train": [e["train_ppl"] for e in h],
        "val": [e["val_ppl"] for e in h],
        "minutes": sum(e.get("seconds", 0) for e in h) / 60,
        "n_params": d["config"].get("n_params"),
        "best_ppl": best["val_ppl"],
        "best_epoch": best["epoch"],
    }


def main():
    p = argparse.ArgumentParser(description="Plot generator A training curves.")
    p.add_argument("--history", nargs="+", default=DEFAULT_HISTORY)
    p.add_argument("--out", default=OUT)
    p.add_argument("--baseline", default=BASELINE)
    args = p.parse_args()

    runs = [load(h) for h in args.history]

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)

    if Path(args.baseline).exists():
        ng = json.loads(Path(args.baseline).read_text())["selection"]["chosen"]
        ax.axhline(ng["val_ppl"], color="0.35", ls=":", lw=1.4,
                   label=f"{ng['n']}-gram baseline, val {ng['val_ppl']:.2f}")

    for r in runs:
        c = COLOURS.get(r["arch"], None)
        ax.plot(r["epochs"], r["train"], color=c, ls="--", lw=1.1, alpha=0.45,
                label=f"{r['arch']} train")
        ax.plot(r["epochs"], r["val"], color=c, lw=2.0,
                label=f"{r['arch']} val (best {r['best_ppl']:.2f} @ {r['best_epoch']})")
        # Mark the checkpoint the headline numbers actually come from.
        ax.plot([r["best_epoch"]], [r["best_ppl"]], marker="o", ms=6,
                color=c, mec="white", mew=1.2, zorder=5)

    ax.set_xlabel("epoch")
    ax.set_ylabel("perplexity (token-weighted)")
    ax.set_title("Generator A, seed 0: both arms trained to convergence")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=8, framealpha=0.9)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")
    for r in runs:
        print(f"  {r['arch']:12s} best val {r['best_ppl']:6.2f} at epoch "
              f"{r['best_epoch']:2d}  ({r['epochs'][-1]} epochs, "
              f"{r['minutes']:.0f} min total)")


if __name__ == "__main__":
    main()
