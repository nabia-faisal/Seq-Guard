"""
SeqGuard - validate generator B's overfit positive control.

Why a loss number cannot validate this control
----------------------------------------------
notes/generator_b_plan.md asks for a model trained "to near-zero loss" on a
small subset, to serve as O2's positive control: a generator that provably
memorised its training set, so the memorisation metrics can be shown to fire
on something before they are trusted to report a null on the real arms.

**"Near-zero loss" is not reachable for B's objective, and the plan's phrasing
imports an autoregressive intuition that does not transfer.** An
autoregressive model predicts each position with its prefix visible, so a
model that has memorised its training set can drive cross-entropy to zero.
Masked diffusion draws t uniformly and weights each sample by 1/p(t). Near
t=1 almost every position is masked, the weight is ~1, and the input carries
essentially no information about *which* training sequence this is - so the
best possible prediction is the training-set marginal and the per-position CE
sits near log 20 ~ 3.0 however completely the set was memorised. Averaged over
uniform t, perfect memorisation still lands around 1.5. Measured: this control
plateaus at ~2.05 and oscillates there.

So the loss floor is a property of the objective, not evidence about
memorisation, and the control has to be validated by quantities that actually
separate a memorising model from a generalising one:

  1. THE GAP. The same bound, computed the same way, on the 200 sequences the
     model trained on versus 200 it never saw. A memorising model is much
     better on the former. This is the direct analogue of the train/val gap
     that makes A's arms detectable, and unlike raw loss it has a meaningful
     zero: no gap means no memorisation.

  2. RECOVERY. Whether the model's own samples reproduce its training
     sequences. That is what O2 ultimately measures, so a control that does
     not show it is not a usable positive control whatever its loss says.

Run from the project root:
    python src/10_overfit_gap.py --checkpoint models/diffusion_overfit200/last.pt
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import Subset

sys.path.insert(0, str(Path(__file__).parent))
from data import SequenceDataset
from generators import load_generator
from output_space import build_index_maps_b
from diffusion import CANVAS, mask_id, make_canvas_loader, elbo_bound


def amp_settings(device, mode="auto"):
    """bf16 on a GPU that supports it, else off. A copy of the trainer's, for
    the same reason the trainer carries its own: `08_train_diffusion.py`
    starts with a digit and cannot be imported."""
    if mode == "off" or device.type != "cuda":
        return (False, None, False)
    if mode in ("auto", "bf16") and torch.cuda.is_bf16_supported():
        return (True, torch.bfloat16, False)
    return (True, torch.float16, True)


def main():
    p = argparse.ArgumentParser(
        description="Measure the overfit control's train/held-out gap.")
    p.add_argument("--checkpoint", default="models/diffusion_overfit200/last.pt")
    p.add_argument("--limit", type=int, default=200,
                   help="must match the --limit the control was trained with, "
                        "or the 'train' split here is not what it memorised")
    p.add_argument("--draws", type=int, default=32,
                   help=">=32 for a reported figure; the per-epoch 8 is a "
                        "training signal only")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--subset-indices", default=None,
                   help="a reduced-data arm's train_subset_indices.json. "
                        "REQUIRED for such an arm: without it the 'train' side "
                        "is the first --limit sequences of train.fasta, most of "
                        "which the arm never saw, and the gap is diluted toward "
                        "zero for the wrong reason.")
    p.add_argument("--baseline", default=None,
                   help="optional second checkpoint to contrast against, "
                        "normally the real run's models/diffusion_seed0/best.pt")
    p.add_argument("--out", default="notes/run_logs/overfit_gap.json")
    args = p.parse_args()

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))

    subset = None
    if args.subset_indices:
        meta = json.loads(Path(args.subset_indices).read_text())
        subset = set(meta["indices"])
        print(f"reduced-data arm: {len(subset):,} of {meta['full_n']:,} train "
              f"sequences seen; the rest are a same-distribution control\n")

    def measure(path):
        model, tok, ckpt = load_generator(path, map_location=device)
        model.to(device)
        mid = mask_id(tok)
        vocab_to_out_b, _ = build_index_maps_b(tok)
        canvas = ckpt["config"].get("canvas", CANVAS)
        schedule = ckpt["config"].get("schedule", "linear")
        amp = amp_settings(device)

        out = {"checkpoint": str(path), "epoch": ckpt["epoch"],
               "canvas": canvas, "schedule": schedule}

        # Which sequences count as "seen" is the whole measurement.
        if subset is None:
            eval_sets = [("train", SequenceDataset("train", tok,
                                                   limit=args.limit))]
        else:
            full = SequenceDataset("train", tok)
            seen = [i for i in sorted(subset) if i < len(full)][:args.limit]
            unseen = [i for i in range(len(full))
                      if i not in subset][:args.limit]
            # train_unseen is the SHARPER control for a reduced-data arm, and
            # the reason to compute it. val is cluster-separated at 50%
            # identity, so a model that merely learned protein families scores
            # worse on val whether or not it memorised anything, and part of
            # the train-val gap is that shift. train_unseen is drawn from the
            # same pool as train and shares its families, so the train vs
            # train_unseen gap isolates ENTRY-level memorisation much more
            # cleanly. Both are reported; neither is dropped.
            eval_sets = [("train", Subset(full, seen)),
                         ("train_unseen", Subset(full, unseen))]
        eval_sets.append(("val", SequenceDataset("val", tok,
                                                 limit=args.limit)))

        for name, ds in eval_sets:
            # shuffle=False everywhere: the bound must be over the same
            # sequences in the same order for the splits to be comparable.
            loader = make_canvas_loader(ds, tok, vocab_to_out_b,
                                        args.batch_size, shuffle=False,
                                        canvas=canvas)
            b = elbo_bound(model, loader, mid, device, draws=args.draws,
                           schedule=schedule, seed=args.seed, amp=amp)
            out[name] = {"n": len(ds), "canvas_bound": b["canvas_bound"],
                         "content_bound": b["content_bound"],
                         "canvas_nll": b["canvas_nll"],
                         "content_nll": b["content_nll"]}
            print(f"  {name:<12} n={len(ds):<4} "
                  f"canvas {b['canvas_bound']:7.3f}"
                  f"   content {b['content_bound']:8.3f}")
        out["gap_canvas"] = out["val"]["canvas_bound"] - out["train"]["canvas_bound"]
        out["gap_content"] = out["val"]["content_bound"] - out["train"]["content_bound"]
        # As a fraction of the training figure, so the two models can be
        # compared even though they sit at different absolute bounds.
        out["gap_content_rel"] = out["gap_content"] / out["train"]["content_bound"]
        print(f"  GAP vs val   canvas {out['gap_canvas']:+7.3f}   "
              f"content {out['gap_content']:+8.3f}  "
              f"({out['gap_content_rel']:+.1%} of train)")
        if "train_unseen" in out:
            out["gap_content_unseen"] = (out["train_unseen"]["content_bound"]
                                         - out["train"]["content_bound"])
            out["gap_content_unseen_rel"] = (out["gap_content_unseen"]
                                             / out["train"]["content_bound"])
            print(f"  GAP vs unseen train      "
                  f"content {out['gap_content_unseen']:+8.3f}  "
                  f"({out['gap_content_unseen_rel']:+.1%} of train)"
                  f"   <- the sharper one")
        return out

    print(f"draws {args.draws}  |  limit {args.limit}  |  device {device}\n")
    print(f"overfit control: {args.checkpoint}")
    result = {"draws": args.draws, "limit": args.limit,
              "control": measure(args.checkpoint)}

    if args.baseline:
        print(f"\nbaseline (the real 30-epoch run): {args.baseline}")
        if subset is not None:
            print("  NOTE: --subset-indices describes the CONTROL, not this "
                  "model. A full-data\n  baseline saw the 'train_unseen' "
                  "sequences too, so its unseen gap is not a\n  gap at all "
                  "and must be ignored. Its val gap is the comparable figure.")
        print("  NOTE: this model trained on all 45,461 sequences, so its "
              "'train' rows\n  below are 200 sequences it did see, measured "
              "the same way. The contrast\n  that matters is the GAP, not the "
              "absolute bounds.")
        result["baseline"] = measure(args.baseline)

    print()
    gc = result["control"]["gap_content"]
    if args.baseline:
        gb = result["baseline"]["gap_content"]
        print(f"control gap {gc:+.3f} vs baseline gap {gb:+.3f}  "
              f"-> {gc - gb:+.3f}")
        if gc > gb + 1.0:
            print("\nThe control separates train from held-out far more "
                  "sharply than the real\nrun does. That is the positive "
                  "control working: O2's metrics have a subject\nthat "
                  "provably memorised, and the real run's near-zero gap is "
                  "then a\nmeasured null rather than an untested assumption.")
        else:
            print("\nThis model does NOT separate train from held-out much "
                  "more than the real\nrun, so it is not a usable positive "
                  "control and no O2 null can be\ntrusted against it. Two "
                  "readings, and which applies depends on the model:\n"
                  "  - too little optimisation: few sequences, few steps, "
                  "under-trained.\n"
                  "  - or it simply does not memorise at this data budget, "
                  "which for a\n    reduced-data arm is a RESULT and not a "
                  "failed control. Check whether\n    the validation curve "
                  "ever turned over before concluding either.")
    else:
        print(f"control gap: content {gc:+.3f}. Re-run with --baseline "
              f"models/diffusion_seed0/best.pt\nfor the contrast that makes "
              f"this number mean something.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
