"""
SeqGuard - Step 8: train generator B, the diffusion arm.

Mirrors `05_train.py` deliberately: same flag names, same optimiser defaults,
same checkpoint layout, same history.json. The regularisation ablation (O2)
runs on both generators, so keeping the two CLIs interchangeable makes that
ablation a loop over flags instead of a second body of code.

Numbered 08 because 06 and 07 are taken by `06_curves.py` and
`07_lowcomplexity.py`.

What the loss is
----------------
The masked-diffusion ELBO term: cross-entropy on the positions that were
masked, importance-weighted by 1/p(t), normalised per canvas token. Unmasked
positions contribute nothing - the model can see them in its input, so scoring
them would measure the wrong thing. See `diffusion.masked_ce`.

What it reports, and what it must not be compared to
----------------------------------------------------
B cannot report exact perplexity. An autoregressive model factorises the
sequence probability exactly; a masked diffusion model gives a variational
*upper bound* on the negative log-likelihood, estimated by Monte Carlo over t.
So the reported figures are bounds, and more Monte-Carlo draws tighten the
estimate of the bound rather than improving the model.

Two bounds are printed each epoch:

  canvas    over every position of the 502-wide canvas, PAD included. This is
            the bound on what the model actually models.
  content   over residue and EOS positions only. At a median length of 284 on
            a 502 canvas about 40% of positions are trivially-predictable PAD,
            which flatters the canvas figure, so this is the one to watch when
            judging whether B is learning protein structure.

**Neither is comparable to generator A's 16.52, and neither has 18.00 as its
target.** A scores exactly over 21 classes with no PAD; B bounds over 22. Any
table putting them side by side needs that sentence next to it. The A-vs-B
comparisons that *are* fair are all sample-level: residue composition, length
distribution, novelty, nearest-neighbour similarity, membership-inference AUC
and detector AUC. See notes/generator_b_plan.md.

How long to train
-----------------
Longer than A, and the stopping rule is not an epoch count. Each pass
supervises only the masked fraction of each canvas - about half the positions
under the linear schedule - so B gets roughly half A's gradient signal per
epoch, which is why the budget is ~2x A's 30 epochs.

More importantly, train until the validation bound turns over and drifts, the
way A's did (A's Transformer bottomed at epoch 14 and drifted for 16 more).
That is not about sample quality: the memorisation audit's strongest result is
the contrast between `best.pt` and an overfitted `last.pt`, and that contrast
only exists if `last.pt` is genuinely past the turn. Stopping while the curve
is still falling leaves one subject where the audit needs two.

Run from the project root:
    python src/08_train_diffusion.py --epochs 60 --batch-size 16

    # wiring check on CPU in about a minute, no GPU needed:
    python src/08_train_diffusion.py --limit 64 --epochs 1 --batch-size 8 \
        --max-batches 3 --out models/smoke_b --device cpu

Do not shrink --canvas to make a smoke run faster. The corpus filter allows
500 residues, so any width below 501 refuses real sequences outright - which
is the intended behaviour, not a bug to work around. Use --limit and
--max-batches to make a run small instead.

    # one timed epoch, to measure the real per-epoch cost before committing:
    python src/08_train_diffusion.py --epochs 1 --batch-size 16 --out models/timing_b
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import Subset

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer import Tokenizer, PAD
from data import SequenceDataset, save_checkpoint, load_checkpoint
from output_space import build_index_maps_b
from generators import build_generator
from diffusion import (CANVAS, mask_id, batch_loss, elbo_bound,
                       make_canvas_loader)


def pick_device(requested):
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed):
    """Seed Python and torch, CPU and CUDA. Same contract as 05_train."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def amp_settings(device, requested="auto"):
    """Decide the autocast dtype for this device.

    bf16 where the GPU supports it (Ampere and later, which includes the
    RTX 3050 generator B is trained on): same exponent range as fp32, so there
    is no loss scaling to get wrong and no risk of a silent inf. fp16
    otherwise, which does need a GradScaler. Disabled on CPU.

    Copied from `05_train.amp_settings` rather than imported - a module whose
    name starts with a digit is not importable - so the two must stay in step.

    Returns (enabled, dtype, needs_scaler).
    """
    if requested == "off" or device.type != "cuda":
        return False, None, False
    if requested in ("auto", "bf16") and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


def train_one_epoch(model, loader, optimizer, mid, device, schedule="linear",
                    clip=1.0, max_batches=None, log_every=50, amp=None,
                    scaler=None, generator=None):
    """One pass over the training split. Returns (mean loss, bound, seconds)."""
    enabled, dtype, _ = amp or (False, None, False)
    model.train()
    total_loss, total_tokens = 0.0, 0
    t0 = time.time()
    for i, (x0, target, _) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x0, target = x0.to(device), target.to(device)

        # Forward and loss in reduced precision, the update itself in fp32.
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled):
            loss, n = batch_loss(model, x0, target, mid, schedule, generator)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            # Clipping matters more here than for A: the 1/p(t) weight means a
            # batch that happens to draw several small t values produces an
            # outsized gradient even with the P_FLOOR clamp in place.
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

        total_loss += loss.item() * n
        total_tokens += n
        if log_every and i and i % log_every == 0:
            running = total_loss / max(total_tokens, 1)
            el = time.time() - t0
            rate = total_tokens / max(el, 1e-9)
            print(f"    batch {i:>5}  loss {running:.4f}  bound {math.exp(running):.2f}"
                  f"  ({el:.0f}s, {rate / 1000:.0f}k canvas-tok/s)", flush=True)
    mean = total_loss / max(total_tokens, 1)
    return mean, math.exp(mean), time.time() - t0


def main():
    p = argparse.ArgumentParser(description="Train generator B (masked diffusion).")
    p.add_argument("--epochs", type=int, default=60,
                   help="B needs ~2x A's budget; see the module docstring")
    p.add_argument("--batch-size", type=int, default=16,
                   help="16 to match generator A - do not raise it on a bigger "
                        "card or the runs stop being comparable")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", choices=("auto", "bf16", "fp16", "off"), default="auto",
                   help="mixed precision; auto picks bf16 on a GPU that has it")
    p.add_argument("--slow-attention", action="store_true",
                   help="use the written-out attention instead of the fused "
                        "kernel. Same maths, much slower - for checking only")
    p.add_argument("--canvas", type=int, default=CANVAS,
                   help="fixed canvas width; must match at sampling time")
    p.add_argument("--schedule", choices=("linear", "cosine"), default="linear",
                   help="mask-rate schedule p(t); linear is the headline")
    p.add_argument("--eval-draws", type=int, default=8,
                   help="Monte-Carlo draws per sequence for the val bound. 8 "
                        "per epoch for the training signal; use >=32 for the "
                        "number that goes in the report")
    p.add_argument("--eval-batches", type=int, default=100,
                   help="cap validation at N batches per epoch. The bound "
                        "costs eval-draws forward passes per sequence, so the "
                        "full split at 8 draws would add ~30%% to every "
                        "epoch for a number that is already stable on a "
                        "subset. Pass 0 for the whole split, which is what "
                        "the reported figure should use")
    p.add_argument("--tokenizer", choices=("residue", "kmer"), default="residue")
    p.add_argument("--k", type=int, default=3, help="k for the kmer tokeniser")
    p.add_argument("--out", default=None,
                   help="checkpoint directory (default models/diffusion_seed<seed>)")
    p.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    p.add_argument("--train-frac", type=float, default=None,
                   help="reduced-data arm: keep this fraction of train, drawn "
                        "at random (not as a prefix). val is left whole.")
    p.add_argument("--subset-indices", default=None,
                   help="train on exactly the indices in this "
                        "train_subset_indices.json instead of drawing them. "
                        "Use it to NEST one arm's subset inside another's: "
                        "pass the 50%% arm a file holding the 25%% arm's "
                        "indices plus a draw from the remainder, and the two "
                        "arms then differ in data volume ONLY, which allows a "
                        "paired per-sequence comparison. Mutually exclusive "
                        "with --train-frac.")
    p.add_argument("--subset-seed", type=int, default=0,
                   help="seed for --train-frac's draw, separate from --seed so "
                        "the subset is fixed while the init can vary")
    p.add_argument("--limit", type=int, default=None,
                   help="use only the first N sequences of each split (debugging)")
    p.add_argument("--max-batches", type=int, default=None,
                   help="stop each epoch after N batches (debugging)")
    p.add_argument("--log-every", type=int, default=50)
    args = p.parse_args()

    out_dir = Path(args.out or f"models/diffusion_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    seed_everything(args.seed)

    tok = (Tokenizer("residue") if args.tokenizer == "residue"
           else Tokenizer("kmer", k=args.k))
    mid = mask_id(tok)
    vocab_to_out_b, _ = build_index_maps_b(tok)

    print(f"device {device}  |  tokeniser {tok.name}  |  seed {args.seed}")
    print(f"canvas {args.canvas}  |  mask id {mid}  |  schedule {args.schedule}")
    train_ds = SequenceDataset("train", tok, limit=args.limit)
    val_ds = SequenceDataset("val", tok, limit=args.limit)
    print(f"  {train_ds}\n  {val_ds}")

    # --- reduced-data arms -------------------------------------------------
    # The fraction is drawn at RANDOM, never as a prefix. train.fasta is
    # written in corpus order - src/02_cluster_split.py walks the corpus and
    # writes each sequence to its assigned split - and Swiss-Prot order tracks
    # entry name, which tracks protein family and organism. A prefix would
    # therefore conflate "less data" with "less diverse data", and the whole
    # point of this arm is to vary data volume alone.
    #
    # val is left whole so every arm's bound is measured against the same set.
    #
    # The chosen indices are written to the run directory because O2 needs
    # them: membership inference has to know exactly which sequences this arm
    # saw, and that is not recoverable from the checkpoint.
    subset_indices = None
    if args.train_frac is not None and args.subset_indices:
        raise SystemExit("--train-frac draws a subset and --subset-indices "
                         "supplies one; give exactly one of them.")
    if args.train_frac is not None or args.subset_indices:
        full_n = len(train_ds)
        if args.subset_indices:
            given = json.loads(Path(args.subset_indices).read_text())["indices"]
            bad = [i for i in given if not 0 <= i < full_n]
            if bad:
                raise SystemExit(
                    f"--subset-indices holds {len(bad)} index/indices outside "
                    f"0..{full_n - 1} (first: {bad[0]}). It does not describe "
                    f"this train split.")
            subset_indices = sorted(set(given))
            args.train_frac = len(subset_indices) / full_n
        else:
            if not 0.0 < args.train_frac <= 1.0:
                raise SystemExit("--train-frac must be in (0, 1]")
            n_keep = max(1, round(full_n * args.train_frac))
            subset_indices = sorted(
                random.Random(args.subset_seed).sample(range(full_n), n_keep))
        n_keep = len(subset_indices)
        train_ds = Subset(train_ds, subset_indices)
        idx_path = out_dir / "train_subset_indices.json"
        idx_path.write_text(json.dumps({
            "split": "train",
            "full_n": full_n,
            "train_frac": args.train_frac,
            "subset_seed": None if args.subset_indices else args.subset_seed,
            "source": (f"given: {args.subset_indices}" if args.subset_indices
                       else f"random.Random({args.subset_seed}).sample"),
            "n_keep": n_keep,
            "note": "0-based indices into data/processed/splits/train.fasta "
                    "in file order. O2 membership inference needs these.",
            "indices": subset_indices,
        }), encoding="utf-8")
        how = (f"from {args.subset_indices}" if args.subset_indices
               else f"random, subset seed {args.subset_seed}")
        print(f"  reduced-data arm: {n_keep:,} of {full_n:,} train sequences "
              f"({args.train_frac:.0%}), {how}\n  indices -> {idx_path}")

    # Shuffling train and not val is deliberate: a fixed val order makes the
    # per-epoch bounds comparable to each other.
    train_loader = make_canvas_loader(train_ds, tok, vocab_to_out_b,
                                      args.batch_size, shuffle=True,
                                      seed=args.seed, canvas=args.canvas)
    val_loader = make_canvas_loader(val_ds, tok, vocab_to_out_b,
                                    args.batch_size, shuffle=False,
                                    canvas=args.canvas)

    model, tok = build_generator("diffusion", tok, dropout=args.dropout,
                                 max_len=args.canvas,
                                 fast=not args.slow_attention)
    model.to(device)

    amp = amp_settings(device, args.amp)
    scaler = torch.amp.GradScaler(device.type) if amp[2] else None
    amp_label = "off" if not amp[0] else str(amp[1]).replace("torch.", "")
    attn_label = "written-out" if args.slow_attention else "fused"
    print(f"  diffusion: {model.n_params():,} parameters  |  "
          f"mixed precision {amp_label}  |  attention {attn_label}\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    config = dict(model.config())
    config["tokenizer"] = tok.mode
    config["tokenizer_k"] = tok.k
    config["canvas"] = args.canvas
    config["schedule"] = args.schedule
    # NOT in config. generators.load_generator splats config straight into the
    # model constructor, so anything there that is not a constructor keyword
    # makes the checkpoint unloadable - which is exactly what happened to the
    # first reduced-data arms. Arm provenance is run metadata; it belongs in
    # `extra` beside the history, and train_subset_indices.json is its
    # authoritative home either way.
    arm_meta = {"train_frac": args.train_frac,
                "subset_seed": None if args.subset_indices else args.subset_seed,
                "subset_indices_path": args.subset_indices,
                "train_n": len(train_ds)}

    start_epoch, best_val, history = 1, float("inf"), []
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if args.resume:
        if not last_path.exists():
            raise FileNotFoundError(f"--resume given but {last_path} does not exist")
        ckpt = load_checkpoint(last_path, model, optimizer, map_location=device)
        start_epoch = ckpt["epoch"] + 1
        history = ckpt["extra"].get("history", [])
        best_val = ckpt["extra"].get("best_val", float("inf"))
        print(f"resumed from {last_path} at epoch {ckpt['epoch']}, "
              f"best val bound so far {best_val:.4f}\n")

    print("generator A, for reference only - NOT a target for these numbers:")
    print("  transformer 4,879,125 params, val ppl 16.52 (exact, 21-way)")
    print("  B reports an upper bound over 22 classes. The two are not "
          "comparable.\n")

    # One generator for the corruption draws, separate from the global RNG, so
    # the mask pattern is reproducible from --seed and does not shift when
    # anything else consumes randomness.
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed * 7919 + 1)

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"epoch {epoch}/{args.epochs}")
        t0 = time.time()
        tr_loss, tr_bound, tr_secs = train_one_epoch(
            model, train_loader, optimizer, mid, device, schedule=args.schedule,
            clip=args.clip, max_batches=args.max_batches, log_every=args.log_every,
            amp=amp, scaler=scaler, generator=gen)
        # The val cap and --max-batches are both honoured; whichever is
        # tighter wins, so a debug run stays small and a real run stays fast.
        eval_cap = args.eval_batches or None
        if args.max_batches is not None:
            eval_cap = min(eval_cap or args.max_batches, args.max_batches)
        va = elbo_bound(model, val_loader, mid, device, draws=args.eval_draws,
                        schedule=args.schedule, max_batches=eval_cap,
                        seed=args.seed, amp=amp)
        secs = time.time() - t0

        print(f"  train loss {tr_loss:.4f} bound {tr_bound:.2f}   "
              f"val canvas {va['canvas_bound']:.2f} content {va['content_bound']:.2f}"
              f"   [{secs:.0f}s = {secs / 60:.1f} min]")

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss, "train_bound": tr_bound,
            "val_canvas_nll": va["canvas_nll"], "val_canvas_bound": va["canvas_bound"],
            "val_content_nll": va["content_nll"], "val_content_bound": va["content_bound"],
            "eval_draws": va["draws"], "seconds": secs, "train_seconds": tr_secs,
        })

        # Selection on the canvas bound: it is the quantity the model actually
        # optimises. The content bound is reported alongside because it is the
        # one that says whether B is learning protein structure rather than
        # learning where PAD starts.
        va_loss = va["canvas_nll"]
        extra = {"history": history, "args": vars(args),
                 "best_val": min(best_val, va_loss), "arm": arm_meta}
        save_checkpoint(last_path, model, optimizer, epoch, config, extra)
        if va_loss < best_val:
            best_val = va_loss
            save_checkpoint(best_path, model, optimizer, epoch, config, extra)
            print(f"    new best, wrote {best_path}")

        with open(out_dir / "history.json", "w", newline="\n") as fh:
            json.dump({"config": config, "args": vars(args), "history": history},
                      fh, indent=2)

    if history:
        best = min(history, key=lambda h: h["val_canvas_nll"])
        mean_secs = sum(h["seconds"] for h in history) / len(history)
        print(f"\nbest: epoch {best['epoch']}, val canvas bound "
              f"{best['val_canvas_bound']:.2f}, content bound "
              f"{best['val_content_bound']:.2f}")
        print(f"mean {mean_secs:.0f}s/epoch = {mean_secs / 60:.1f} min/epoch")
        print(f"  -> 30 epochs ~ {mean_secs * 30 / 3600:.1f} h, "
              f"60 epochs ~ {mean_secs * 60 / 3600:.1f} h")
        if len(history) < 15:
            print("\nThe curve has almost certainly not turned over yet. The "
                  "stopping rule is the shape of the\nvalidation curve, not an "
                  "epoch count - see the module docstring.")
        print(f"\ncheckpoints in {out_dir}/  (best.pt, last.pt, history.json)")
        print(f"\nnext: python src/generate_diffusion.py --checkpoint {best_path} "
              f"--n 1000 --steps 256 --temperature 1.0 --seed {args.seed}")


if __name__ == "__main__":
    main()
