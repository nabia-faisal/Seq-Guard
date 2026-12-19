"""
SeqGuard - Step 14: final held-out evaluation on the frozen TEST split.

Why this exists
---------------
Every generator figure in this project is a VALIDATION figure. The n-gram
reference has a test number (18.04) and the provenance detector has a locked
test block, but generators A and B were never scored on test at all. The
course report requires the proposed models and the baseline to be compared
on the same split, and the project's own ground rule reserves test for one
final evaluation. This is that evaluation.

It does two jobs in one pass, and both matter:

  1. TEST, the number that was missing.
  2. VAL, recomputed from the checkpoints on disk. The published figures
     (A Transformer 16.52, A LSTM 15.87, B content bound 17.275) came out of
     the training loop as it ran. Recomputing them here from the saved
     checkpoints alone is the stage-3 reproduction check: if val comes back
     at the published value, the pipeline reproduces; if it does not, the
     report should say so rather than quote the training log.

Nothing is re-trained and no checkpoint is written. This script only reads.

What it does NOT do
-------------------
It does not invent a second evaluator. Generator A is scored with
`evaluate()` from `05_train.py` and generator B with `elbo_bound()` from
`diffusion.py` - the exact functions that produced the published validation
figures. A re-implementation that disagreed by 0.01 would be impossible to
tell apart from a real reproduction failure, which is the whole point of
job 2 above.

A and B are separate runs on purpose
------------------------------------
A's checkpoints and B's checkpoint live on different machines. Each half
writes its own JSON file, so two people can run their half and commit
without touching the same file:

    --which a   ->  data/processed/test_eval_a.json
    --which b   ->  data/processed/test_eval_b.json

Reading the two numbers together
--------------------------------
A reports exact token-weighted perplexity over a 21-way head. B reports a
Monte-Carlo upper bound on NLL over a 22-way head. THESE ARE NOT THE SAME
QUANTITY and the script prints that line with the table every time. Both are
comparable to the n-gram's 18.04 in the weak sense of "did it learn
structure"; neither licenses "A beats B by X". Head-to-head A-vs-B claims
come from the sample-level metrics in docs/04, which are architecture-blind.

Precision
---------
Runs in fp32, with no autocast, on purpose. Mixed precision during training
was a speed decision; a final held-out number costs a few seconds more and
should not carry an autocast rounding question into the report.

Run from the project root:

    # generator A - needs models/{transformer,lstm}_seed0/*.pt
    python src/14_test_eval.py --which a

    # generator B - needs models/diffusion_seed0/*.pt
    python src/14_test_eval.py --which b

    # 60-second wiring check on CPU before committing to the real run:
    python src/14_test_eval.py --which a --limit 64 --draws 2
"""

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer import Tokenizer
from data import SequenceDataset, make_loader
from output_space import build_index_maps, build_index_maps_b
from generators import load_generator
from diffusion import mask_id, elbo_bound, make_canvas_loader

# 05_train.py starts with a digit, so it cannot be imported by name. Same
# importlib pattern the O3 scripts already use for 08_o3_baselines.py.
_TRAIN_SPEC = importlib.util.spec_from_file_location(
    "train_mod", Path(__file__).parent / "05_train.py"
)
_TRAIN_MOD = importlib.util.module_from_spec(_TRAIN_SPEC)
_TRAIN_SPEC.loader.exec_module(_TRAIN_MOD)
evaluate = _TRAIN_MOD.evaluate

NGRAM = Path("data/processed/ngram_baseline.json")
OUT_DIR = Path("data/processed")

# Published validation figures, for the reproduction check in job 2. Sourced
# from docs/02_generator_a.md and docs/03_generator_b.md. A mismatch here is
# a finding to report, not a bug to paper over.
PUBLISHED_VAL = {
    "transformer/best": 16.52,
    "lstm/best": 15.87,
    "diffusion/best": 17.275,
}

A_CHECKPOINTS = [
    ("transformer", "best", Path("models/transformer_seed0/best.pt")),
    ("transformer", "last", Path("models/transformer_seed0/last.pt")),
    ("lstm", "best", Path("models/lstm_seed0/best.pt")),
    ("lstm", "last", Path("models/lstm_seed0/last.pt")),
]

B_CHECKPOINTS = [
    ("diffusion", "best", Path("models/diffusion_seed0/best.pt")),
    ("diffusion", "last", Path("models/diffusion_seed0/last.pt")),
]


def pick_device(requested):
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ngram_reference():
    """The baseline's own test and val perplexity, for the printed table."""
    if not NGRAM.exists():
        return {}
    d = json.loads(NGRAM.read_text())
    chosen = d.get("selection", {}).get("chosen", {})
    return {
        "test_ppl": d.get("test_ppl"),
        "val_ppl": chosen.get("val_ppl"),
        "train_ppl": chosen.get("train_ppl"),
    }


def eval_a(splits, device, batch_size, limit):
    """Exact token-weighted perplexity for each generator A checkpoint."""
    tok = Tokenizer("residue")
    vocab_to_out, _ = build_index_maps(tok)
    vocab_to_out = vocab_to_out.to(device)

    # Built once per split and reused across checkpoints: the loader is
    # deterministic (shuffle=False), so every checkpoint sees byte-identical
    # batches in the same order and the comparison between them is exact.
    loaders = {}
    for split in splits:
        ds = SequenceDataset(split, tok, limit=limit)
        print(f"  {ds}")
        loaders[split] = make_loader(ds, batch_size=batch_size, shuffle=False)

    rows = []
    for arch, which, path in A_CHECKPOINTS:
        if not path.exists():
            print(f"  SKIP {path} - not present")
            continue
        model, _, ckpt = load_generator(path, map_location=device)
        model.to(device)
        row = {
            "generator": "A",
            "arch": arch,
            "checkpoint": which,
            "path": str(path).replace("\\", "/"),
            "epoch": ckpt.get("epoch"),
            "params": sum(p.numel() for p in model.parameters()),
            "metric": "exact token-weighted perplexity",
            "head_width": 21,
        }
        for split in splits:
            t0 = time.perf_counter()
            loss, ppl, n_tok = evaluate(model, loaders[split], vocab_to_out,
                                        device, amp=None)
            row[f"{split}_nll"] = loss
            row[f"{split}_ppl"] = ppl
            row[f"{split}_tokens"] = n_tok
            print(f"  {arch:12} {which:4} {split:5}  "
                  f"ppl {ppl:7.3f}  over {n_tok:,} tokens  "
                  f"({time.perf_counter() - t0:.0f}s)")
        rows.append(row)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def eval_b(splits, device, batch_size, limit, draws):
    """Monte-Carlo NLL upper bound for each generator B checkpoint.

    Quote the CONTENT bound, not the canvas bound: the canvas figure averages
    over a long tail of trivially-predictable PAD and is deflated by it.
    """
    tok = Tokenizer("residue")
    vocab_to_out_b, _ = build_index_maps_b(tok)
    mid = mask_id(tok)

    loaders = {}
    for split in splits:
        ds = SequenceDataset(split, tok, limit=limit)
        print(f"  {ds}")
        loaders[split] = make_canvas_loader(ds, tok, vocab_to_out_b,
                                            batch_size=batch_size,
                                            shuffle=False, seed=0)

    rows = []
    for arch, which, path in B_CHECKPOINTS:
        if not path.exists():
            print(f"  SKIP {path} - not present")
            continue
        model, _, ckpt = load_generator(path, map_location=device)
        model.to(device)
        row = {
            "generator": "B",
            "arch": arch,
            "checkpoint": which,
            "path": str(path).replace("\\", "/"),
            "epoch": ckpt.get("epoch"),
            "params": sum(p.numel() for p in model.parameters()),
            "metric": f"Monte-Carlo NLL upper bound, {draws} draws",
            "head_width": 22,
        }
        for split in splits:
            t0 = time.perf_counter()
            # Same fixed seed the training loop used, so the estimate is
            # reproducible rather than drifting with its own RNG.
            b = elbo_bound(model, loaders[split], mid, device,
                           draws=draws, seed=0, amp=None)
            row[f"{split}_nll"] = b["content_nll"]
            row[f"{split}_ppl"] = b["content_bound"]
            row[f"{split}_canvas_bound"] = b["canvas_bound"]
            row[f"{split}_draws"] = b["draws"]
            print(f"  {arch:12} {which:4} {split:5}  "
                  f"content bound {b['content_bound']:7.3f}  "
                  f"canvas {b['canvas_bound']:6.3f}  "
                  f"({time.perf_counter() - t0:.0f}s)")
        rows.append(row)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def reproduction_check(rows):
    """Did val come back at the published figure?

    Tolerance is 0.05 perplexity. Tighter would flag fp32-vs-autocast
    rounding as a failure; looser would miss a real discrepancy.
    """
    out = []
    for r in rows:
        key = f"{r['arch']}/{r['checkpoint']}"
        want = PUBLISHED_VAL.get(key)
        got = r.get("val_ppl")
        if want is None or got is None:
            continue
        delta = got - want
        out.append({
            "checkpoint": key,
            "published_val": want,
            "recomputed_val": got,
            "delta": delta,
            "reproduces": abs(delta) <= 0.05,
        })
    return out


def main():
    p = argparse.ArgumentParser(
        description="Final held-out test evaluation of the generators.")
    p.add_argument("--which", choices=("a", "b"), required=True,
                   help="a = generator A's four checkpoints (needs "
                        "models/{transformer,lstm}_seed0); b = generator B "
                        "(needs models/diffusion_seed0)")
    p.add_argument("--splits", default="val,test",
                   help="comma-separated. val is included by default because "
                        "recomputing it is the reproduction check")
    p.add_argument("--batch-size", type=int, default=16,
                   help="16 matches training; evaluation is batch-size "
                        "invariant, so raise it on a bigger card for speed")
    p.add_argument("--draws", type=int, default=32,
                   help="generator B only: Monte-Carlo draws. 32 is what the "
                        "published 17.275 used; fewer is a looser estimate "
                        "of the same bound, not a different model")
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=None,
                   help="first N sequences of each split (wiring check only)")
    p.add_argument("--out", default=None,
                   help="default data/processed/test_eval_<which>.json")
    args = p.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    device = pick_device(args.device)
    out_path = Path(args.out or OUT_DIR / f"test_eval_{args.which}.json")

    print(f"device {device}  |  splits {splits}  |  fp32, no autocast")
    if args.limit:
        print(f"WIRING CHECK: only {args.limit} sequences per split - "
              f"these numbers are not results")
    print()

    t0 = time.perf_counter()
    if args.which == "a":
        rows = eval_a(splits, device, args.batch_size, args.limit)
    else:
        rows = eval_b(splits, device, args.batch_size, args.limit, args.draws)

    if not rows:
        raise SystemExit(
            f"\nNo checkpoints found for --which {args.which}.\n"
            f"Generator A needs models/transformer_seed0/ and models/lstm_seed0/.\n"
            f"Generator B needs models/diffusion_seed0/ - that one is not in "
            f"the repository (it is ~59 MB and git-ignored), so whoever "
            f"trained it has to run --which b on their own machine."
        )

    ref = ngram_reference()
    checks = reproduction_check(rows) if not args.limit else []

    # --- printed summary ---------------------------------------------------
    print("\n" + "=" * 72)
    print("HELD-OUT TEST RESULTS")
    print("=" * 72)
    if ref.get("test_ppl"):
        print(f"  {'n-gram reference (order 4)':34}  "
              f"test {ref['test_ppl']:7.3f}   val {ref['val_ppl']:7.3f}")
    for r in rows:
        name = f"{r['generator']} {r['arch']} {r['checkpoint']} (ep {r['epoch']})"
        cells = []
        for s in splits:
            v = r.get(f"{s}_ppl")
            cells.append(f"{s} {v:7.3f}" if v is not None else f"{s}      --")
        print(f"  {name:34}  " + "   ".join(cells))
    print("\n  A reports EXACT perplexity over a 21-way head.")
    print("  B reports a Monte-Carlo NLL UPPER BOUND over a 22-way head.")
    print("  Both are comparable to the n-gram in the weak sense of 'did it")
    print("  learn structure'. Neither licenses an A-vs-B gap in perplexity.")

    if checks:
        print("\n" + "-" * 72)
        print("REPRODUCTION CHECK - recomputed val against the published figure")
        print("-" * 72)
        for c in checks:
            flag = "OK  " if c["reproduces"] else "FAIL"
            print(f"  {flag} {c['checkpoint']:20} published {c['published_val']:7.3f}"
                  f"   recomputed {c['recomputed_val']:7.3f}"
                  f"   delta {c['delta']:+.3f}")
        if not all(c["reproduces"] for c in checks):
            print("\n  A FAIL means the published figure does not come back out")
            print("  of the saved checkpoint. Report the recomputed number and")
            print("  say so - do not quote the training log over this.")

    payload = {
        "script": "src/14_test_eval.py",
        "which": args.which,
        "device": str(device),
        "precision": "fp32 (no autocast)",
        "splits": splits,
        "batch_size": args.batch_size,
        "limit": args.limit,
        "draws": args.draws if args.which == "b" else None,
        "ngram_reference": ref,
        "results": rows,
        "reproduction_check": checks,
        "seconds": time.perf_counter() - t0,
        "note": ("A's perplexity and B's bound are different quantities over "
                 "heads of different width; both may be compared to the "
                 "n-gram, neither to each other."),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="\n") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    print(f"\nwrote {out_path}  ({time.perf_counter() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
