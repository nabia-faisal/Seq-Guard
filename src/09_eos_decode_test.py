"""
SeqGuard - is generator B's short median length a decode artifact?

The question
------------
B's headline sample set has median length 250 against the corpus's 289, and
187 of its 1000 canvases carry residues *after* the first EOS. `decode_row`
stops at the first EOS, so every one of those sequences was truncated and the
tail thrown away.

Those two facts have one obvious joint explanation: the model sometimes places
a spurious early EOS and keeps writing, and "first EOS wins" then cuts the
sequence short. If that is what is happening, **B's length distribution is a
property of the decode rule, not of the model**, and the length numbers in
notes/generator_b_run1.md describe the decoder.

This script decides it, by re-decoding the same canvases three ways:

  first   stop at the first EOS            (what ships; the current rule)
  last    stop at the last EOS             (treats early EOS as noise)
  strip   drop every EOS and PAD, keep all residues in place

If `first` and `last` give the same length distribution, the hypothesis is
dead and B simply writes short sequences. If `last` moves the median up toward
289, the hypothesis holds and the run note has to be corrected.

Why this needs to re-sample
---------------------------
The shipped FASTA files contain only the decoded sequences - the canvases were
never saved, because `decode_row` ran at sample time. So this re-draws with
`return_canvas=True`. It uses the *same* stream seed as the headline set, so
with the batch commit path it reproduces that set exactly; what it adds is the
canvas behind each sequence.

Run from the project root:
    python src/09_eos_decode_test.py --checkpoint models/diffusion_seed0/best.pt --n 1000
"""

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from generators import load_generator
from generate import stream_seed
from output_space import predictable_tokens_b
from tokenizer import EOS, PAD
from diffusion import CANVAS, sample


def decode_variants(canvas_ids, out_tokens):
    """One canvas -> the three candidate sequences. See the module docstring."""
    toks = [out_tokens[i] for i in canvas_ids]
    residues_only = "".join(t for t in toks if t not in (EOS, PAD))

    if EOS not in toks:
        # No EOS anywhere: all three rules agree, there is nothing to cut.
        return {"first": residues_only, "last": residues_only,
                "strip": residues_only}

    first = toks.index(EOS)
    last = len(toks) - 1 - toks[::-1].index(EOS)
    return {
        "first": "".join(t for t in toks[:first] if t != PAD),
        "last": "".join(t for t in toks[:last] if t != PAD),
        "strip": residues_only,
    }


def describe(name, lengths, corpus_median):
    q = statistics.quantiles(lengths, n=4)
    return (f"  {name:<6} n={len(lengths):<5} "
            f"min {min(lengths):>3}  q1 {q[0]:>5.0f}  median {q[1]:>5.0f}  "
            f"q3 {q[2]:>5.0f}  mean {statistics.mean(lengths):>5.0f}  "
            f"max {max(lengths):>3}   vs corpus {q[1] - corpus_median:+.0f}")


def main():
    p = argparse.ArgumentParser(
        description="Test whether B's short lengths are a decode artifact.")
    p.add_argument("--checkpoint", default="models/diffusion_seed0/best.pt")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--commit", default="random")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="notes/run_logs/eos_decode_test.json")
    args = p.parse_args()

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    model, tok, ckpt = load_generator(args.checkpoint, map_location=device)
    model.to(device)
    out_tokens = predictable_tokens_b(tok)
    canvas = ckpt["config"].get("canvas", CANVAS)
    schedule = ckpt["config"].get("schedule", "linear")

    # Same discriminator as generate_diffusion.py builds, so this reproduces
    # the headline set rather than drawing an independent one.
    stem = Path(args.checkpoint).stem
    ckpt_part = "" if stem == "best" else f"_{stem}"
    which = f"{ckpt_part}_s{args.steps}_{args.commit}"
    sseed = stream_seed(args.seed, "diffusion", args.temperature, None, which)

    g = torch.Generator(device=device)
    g.manual_seed(sseed)

    print(f"re-sampling {args.n} canvases from {args.checkpoint} "
          f"(epoch {ckpt['epoch']}) on {device}")
    print(f"  stream seed {sseed} - matches the headline set\n")

    samples = sample(model, tok, n=args.n, steps=args.steps,
                     temperature=args.temperature, canvas=canvas,
                     commit=args.commit, schedule=schedule, device=device,
                     generator=g, batch_size=args.batch_size,
                     return_canvas=True)

    # The corpus median, for the comparison the hypothesis is actually about.
    corpus_median = 289
    try:
        from data import SequenceDataset
        ds = SequenceDataset("train", tok)
        # Items are encoded as [BOS, residues..., EOS], so the residue count
        # - which is what the sample lengths above count - is len - 2.
        corpus_median = statistics.median(len(x) - 2 for x in ds.items)
    except Exception as exc:                       # noqa: BLE001
        print(f"  (using the recorded corpus median {corpus_median}; "
              f"could not load the split: {exc})\n")

    variants = {k: [] for k in ("first", "last", "strip")}
    verdicts = Counter()
    # Only the rows where the rules can disagree, i.e. something after the
    # first EOS. Averaged over all 1000 a real effect would be diluted.
    affected = {k: [] for k in variants}

    for s in samples:
        dec = decode_variants(s["canvas_ids"], out_tokens)
        verdicts[s["verdict"]] += 1
        for k, seq in dec.items():
            variants[k].append(len(seq))
        if dec["first"] != dec["last"]:
            for k, seq in dec.items():
                affected[k].append(len(seq))

    print(f"verdicts: {dict(verdicts)}")
    print(f"corpus median length: {corpus_median}\n")

    print("all canvases:")
    for k in ("first", "last", "strip"):
        print(describe(k, variants[k], corpus_median))

    n_aff = len(affected["first"])
    print(f"\nonly the {n_aff} canvases where first and last EOS differ "
          f"({n_aff / len(samples):.1%}):")
    if n_aff:
        for k in ("first", "last", "strip"):
            print(describe(k, affected[k], corpus_median))
        gained = statistics.mean(affected["last"]) - statistics.mean(affected["first"])
        print(f"\n  mean residues discarded by 'first EOS wins': {gained:.0f}")

    shift = statistics.median(variants["last"]) - statistics.median(variants["first"])
    print(f"\nmedian shift across all canvases, first -> last: {shift:+.0f}")
    print(f"gap to the corpus under 'first': "
          f"{statistics.median(variants['first']) - corpus_median:+.0f}")
    print(f"gap to the corpus under 'last':  "
          f"{statistics.median(variants['last']) - corpus_median:+.0f}")

    # The verdict, stated rather than left to the reader.
    #
    # `last` turns out to be the wrong yardstick: a canvas with residues after
    # its EOS almost always holds exactly ONE EOS, so first and last coincide
    # and the shift is ~0 whatever the model is doing. `strip` is the one that
    # answers the question, because it counts every residue the canvas holds
    # and so measures exactly what the cut throws away.
    med_first = statistics.median(variants["first"])
    med_strip = statistics.median(variants["strip"])
    discarded = statistics.mean(variants["strip"]) - statistics.mean(variants["first"])
    gap = corpus_median - med_first
    closed = (med_strip - med_first) / gap if gap > 0 else 0.0
    print()
    print(f"residues the cut discards, mean over all canvases: {discarded:.0f}")
    print(f"median under 'strip' vs 'first': {med_strip:.0f} vs {med_first:.0f}"
          f"  (closes {closed:.0%} of the {gap:.0f}-residue gap to the corpus)")
    print()
    if discarded < 2:
        print("VERDICT: hypothesis REJECTED. The canvases hold essentially "
              "nothing past the\n  cut, so B's short sequences are the "
              "model's own behaviour and the length\n  numbers in the run "
              "note stand as reported.")
    elif closed >= 0.9:
        print("VERDICT: hypothesis SUPPORTED. The discarded tails account for "
              "nearly all of\n  the length gap, so the shipped length "
              "distribution describes the decode\n  rule rather than the "
              "model. Correct the run note. This does NOT license\n  changing "
              "the shipped sets - the malformed rate is the finding; the fix "
              "is\n  to report both decodes side by side.")
    else:
        print("VERDICT: PARTIAL. The cut does discard real content "
              f"(~{discarded:.0f} residues per\n  sequence, closing "
              f"{closed:.0%} of the gap), but B writes short even counting "
              "every\n  residue on the canvas. Both effects are real and both "
              "belong in the note:\n  the length figures are decode-dependent, "
              "AND B undershoots the corpus.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": ckpt["epoch"],
        "stream_seed": sseed,
        "n": len(samples),
        "steps": args.steps,
        "commit": args.commit,
        "temperature": args.temperature,
        "corpus_median": corpus_median,
        "verdicts": dict(verdicts),
        "median": {k: statistics.median(v) for k, v in variants.items()},
        "mean": {k: statistics.mean(v) for k, v in variants.items()},
        "n_affected": n_aff,
        "affected_median": {k: (statistics.median(v) if v else None)
                            for k, v in affected.items()},
        "median_shift_first_to_last": shift,
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
