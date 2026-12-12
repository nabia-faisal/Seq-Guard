"""
SeqGuard - Step 5: train generator A.

Architecture-agnostic on purpose. `--arch transformer` and `--arch lstm` run
through exactly this loop, the same batches, the same optimiser settings and
the same seed, so the only difference between the two arms of the comparison
is the model. If the loop differed between them, no memorisation difference
Person 2 measures could be attributed to the architecture.

What the loss is
----------------
Cross-entropy on the next token, averaged over real positions only. Padded
positions carry IGNORE_INDEX in the target (see `data.collate`) and are
dropped by `ignore_index`; without that, most of the loss on a batch of short
sequences would be the model learning to predict padding, and the number
would look excellent while meaning nothing.

Targets arrive as vocab ids (0..23) and the output head is 21 wide, so every
batch is remapped through `output_space.target_to_output_index` first.

Perplexity, and what to compare it to
-------------------------------------
Reported perplexity is exp(total loss / number of real target tokens) -
summed over tokens, not averaged over batches, so batches of different
lengths cannot distort it. It is directly comparable to the n-gram baseline
in `data/processed/ngram_baseline.json`, which scores the same positions
(residues plus EOS, with BOS as context only) over the same frozen splits.

The number to beat on validation is 18.00, not 21.00. Natural protein
sequence sits near 4.19 bits per residue, so the n-gram's ~18 is the expected
result rather than a weak one; see the README.

Checkpointing
-------------
Every epoch, to `--out/last.pt`, plus `--out/best.pt` whenever validation
improves. On free Colab the real risk is a disconnect at minute 50 of a
55-minute run, not compute, so point `--out` at a Google Drive folder and a
drop costs one epoch instead of the run. `--resume` picks last.pt back up.

Run from the project root:
    python src/05_train.py --arch transformer --epochs 10
    python src/05_train.py --arch lstm        --epochs 10

    # 30-second wiring check on CPU, no GPU needed:
    python src/05_train.py --arch transformer --limit 64 --epochs 1 \
        --batch-size 8 --max-batches 3 --out models/smoke
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer import Tokenizer, PAD
from data import SequenceDataset, make_loader, save_checkpoint, load_checkpoint, IGNORE_INDEX
from output_space import build_index_maps, target_to_output_index
from generators import build_generator

NGRAM_BASELINE = Path("data/processed/ngram_baseline.json")


def pick_device(requested):
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed):
    """Seed Python, numpy-free torch CPU and CUDA.

    Does not make cuDNN deterministic - that costs throughput and the
    headline numbers are reported over three seeds with uncertainty anyway,
    which is the honest way to handle run-to-run variation rather than
    pretending one run is exact.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def baseline_val_ppl():
    """The n-gram's validation perplexity, if step 4 has been run."""
    if not NGRAM_BASELINE.exists():
        return None
    with open(NGRAM_BASELINE) as fh:
        return json.load(fh)["selection"]["chosen"]["val_ppl"]


def amp_settings(device, requested="auto"):
    """Decide the autocast dtype for this device.

    bf16 where the GPU supports it (Ampere and later, which includes the
    RTX 4050 run 1 was trained on): it has the same exponent range as fp32,
    so there is no loss scaling to get wrong and no risk of a silent inf.
    fp16 otherwise, which does need a GradScaler. Disabled on CPU, where
    autocast buys nothing here.

    Returns (enabled, dtype, needs_scaler).
    """
    if requested == "off" or device.type != "cuda":
        return False, None, False
    if requested in ("auto", "bf16") and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


def batch_loss(model, inputs, targets, vocab_to_out):
    """Mean cross-entropy on a batch, and the number of real target tokens.

    The token count is returned so the caller can accumulate a
    token-weighted average. Averaging the per-batch means instead would
    weight a 60-token batch the same as a 500-token one.
    """
    logits = model(inputs)                                  # (B, T, n_out)
    tgt = target_to_output_index(targets, vocab_to_out)      # (B, T) in 0..20
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        tgt.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )
    n_tokens = int((tgt != IGNORE_INDEX).sum())
    return loss, n_tokens


@torch.no_grad()
def evaluate(model, loader, vocab_to_out, device, max_batches=None, amp=None):
    """Token-weighted loss and perplexity over a split.

    Person 2: this is the function to call to score a split under a trained
    generator. `load_generator` from `generators.py` gets you the model.
    """
    enabled, dtype, _ = amp or (False, None, False)
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i, (inputs, targets, _) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        inputs, targets = inputs.to(device), targets.to(device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled):
            loss, n = batch_loss(model, inputs, targets, vocab_to_out)
        total_loss += loss.item() * n
        total_tokens += n
    mean = total_loss / max(total_tokens, 1)
    return mean, math.exp(mean), total_tokens


def train_one_epoch(model, loader, optimizer, vocab_to_out, device,
                    clip=1.0, max_batches=None, log_every=50, amp=None,
                    scaler=None):
    """One pass over the training split. Returns (mean loss, perplexity)."""
    enabled, dtype, _ = amp or (False, None, False)
    model.train()
    total_loss, total_tokens = 0.0, 0
    t0 = time.time()
    for i, (inputs, targets, _) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        inputs, targets = inputs.to(device), targets.to(device)

        # Forward and loss in reduced precision, the update itself in fp32:
        # the master weights the optimiser steps are never stored in 16 bits.
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled):
            loss, n = batch_loss(model, inputs, targets, vocab_to_out)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            # fp16 only: gradients can underflow to zero, so the loss is
            # scaled up before backward and the gradients scaled back down
            # before clipping. unscale_ first, or the clip threshold would be
            # applied to scaled gradients and effectively do nothing.
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            # Clipping, because a long sequence after a run of short ones can
            # produce one outsized gradient that undoes an epoch of progress.
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

        total_loss += loss.item() * n
        total_tokens += n
        if log_every and i and i % log_every == 0:
            running = total_loss / max(total_tokens, 1)
            print(f"    batch {i:>5}  loss {running:.4f}  ppl {math.exp(running):.2f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
    mean = total_loss / max(total_tokens, 1)
    return mean, math.exp(mean)


def main():
    p = argparse.ArgumentParser(description="Train generator A (Transformer or LSTM).")
    p.add_argument("--arch", choices=("transformer", "lstm"), default="transformer")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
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
    p.add_argument("--tokenizer", choices=("residue", "kmer"), default="residue")
    p.add_argument("--k", type=int, default=3, help="k for the kmer tokeniser")
    p.add_argument("--out", default=None,
                   help="checkpoint directory (default models/<arch>_seed<seed>)")
    p.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    p.add_argument("--train-frac", type=float, default=None,
                   help="reduced-data arm: keep this fraction of train, drawn "
                        "at random (not as a prefix). val is left whole. "
                        "Mirrors 08_train_diffusion.py's flag of the same name "
                        "so one ablation runner drives both generators.")
    p.add_argument("--subset-indices", default=None,
                   help="train on exactly the indices in this "
                        "train_subset_indices.json instead of drawing them, "
                        "for nesting one arm's subset inside another's. "
                        "Mutually exclusive with --train-frac.")
    p.add_argument("--subset-seed", type=int, default=0,
                   help="seed for --train-frac's draw, separate from --seed so "
                        "the subset is fixed while the init can vary")
    p.add_argument("--limit", type=int, default=None,
                   help="use only the first N sequences of each split (debugging)")
    p.add_argument("--max-batches", type=int, default=None,
                   help="stop each epoch after N batches (debugging)")
    p.add_argument("--log-every", type=int, default=50)
    args = p.parse_args()

    out_dir = Path(args.out or f"models/{args.arch}_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    seed_everything(args.seed)

    tok = (Tokenizer("residue") if args.tokenizer == "residue"
           else Tokenizer("kmer", k=args.k))
    vocab_to_out, _ = build_index_maps(tok)
    vocab_to_out = vocab_to_out.to(device)

    print(f"device {device}  |  tokeniser {tok.name}  |  seed {args.seed}")
    train_ds = SequenceDataset("train", tok, limit=args.limit)
    val_ds = SequenceDataset("val", tok, limit=args.limit)
    print(f"  {train_ds}\n  {val_ds}")

    # --- reduced-data arms -------------------------------------------------
    # A copy of 08_train_diffusion.py's block, so the regularisation ablation
    # is one loop over flags across both generators rather than two code paths.
    #
    # The fraction is drawn at RANDOM, never as a prefix. train.fasta is in
    # corpus order, and Swiss-Prot order tracks entry name, which tracks
    # organism: measured on this corpus, the first 25% is 5% YEAST / 4% ECOLI
    # against the full set's 7% / 6%, with mammals correspondingly over-
    # represented. A prefix would therefore conflate "less data" with "less
    # diverse data", and these arms exist to vary data volume alone. `--limit`
    # is the prefix version and stays what it says it is: a debugging flag.
    #
    # val is left whole so every arm's numbers are measured against one set.
    #
    # Subsetting is done by replacing `items` rather than wrapping in a
    # torch Subset, because `data.make_loader` reads `dataset.tok` to find the
    # pad id and a Subset does not forward it. This keeps a SequenceDataset a
    # SequenceDataset, so __len__, __getitem__ and token_count all still hold.
    #
    # The chosen indices are written to the run directory because O2 needs
    # them: membership inference has to know exactly which sequences this arm
    # saw, and that is not recoverable from the checkpoint.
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
        train_ds.items = [train_ds.items[i] for i in subset_indices]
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
    # per-epoch validation numbers comparable to each other.
    train_loader = make_loader(train_ds, args.batch_size, shuffle=True, seed=args.seed)
    val_loader = make_loader(val_ds, args.batch_size, shuffle=False)

    extra_kw = {} if args.arch != "transformer" else {"fast": not args.slow_attention}
    model, tok = build_generator(args.arch, tok, dropout=args.dropout, **extra_kw)
    model.to(device)

    amp = amp_settings(device, args.amp)
    scaler = torch.amp.GradScaler(device.type) if amp[2] else None
    amp_label = "off" if not amp[0] else str(amp[1]).replace("torch.", "")
    attn_label = "written-out" if args.slow_attention else "fused"
    print(f"  {args.arch}: {model.n_params():,} parameters  |  "
          f"mixed precision {amp_label}"
          + (f"  |  attention {attn_label}" if args.arch == "transformer" else "")
          + "\n")

    # AdamW rather than plain Adam: decoupled weight decay is the version
    # that actually regularises, and with a 45k-sequence corpus and a ~5M
    # parameter model, overfitting is the thing to watch.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    config = dict(model.config())
    config["tokenizer"] = tok.mode
    config["tokenizer_k"] = tok.k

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
              f"best val loss so far {best_val:.4f}\n")

    base = baseline_val_ppl()
    if base:
        print(f"n-gram baseline to beat on validation: ppl {base:.2f}\n")

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"epoch {epoch}/{args.epochs}")
        t0 = time.time()
        tr_loss, tr_ppl = train_one_epoch(
            model, train_loader, optimizer, vocab_to_out, device,
            clip=args.clip, max_batches=args.max_batches, log_every=args.log_every,
            amp=amp, scaler=scaler)
        va_loss, va_ppl, va_tokens = evaluate(
            model, val_loader, vocab_to_out, device, max_batches=args.max_batches,
            amp=amp)
        secs = time.time() - t0

        verdict = ""
        if base:
            verdict = ("  <- beats the n-gram" if va_ppl < base
                       else f"  (n-gram {base:.2f})")
        print(f"  train loss {tr_loss:.4f} ppl {tr_ppl:.2f}   "
              f"val loss {va_loss:.4f} ppl {va_ppl:.2f}{verdict}   [{secs:.0f}s]")

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss, "train_ppl": tr_ppl,
            "val_loss": va_loss, "val_ppl": va_ppl,
            "val_tokens": va_tokens, "seconds": secs,
        })

        extra = {"history": history, "args": vars(args), "best_val": min(best_val, va_loss)}
        save_checkpoint(last_path, model, optimizer, epoch, config, extra)
        if va_loss < best_val:
            best_val = va_loss
            save_checkpoint(best_path, model, optimizer, epoch, config, extra)
            print(f"    new best, wrote {best_path}")

        with open(out_dir / "history.json", "w", newline="\n") as fh:
            json.dump({"config": config, "args": vars(args), "history": history},
                      fh, indent=2)

    if history:
        best = min(history, key=lambda h: h["val_loss"])
        print(f"\nbest: epoch {best['epoch']}, val loss {best['val_loss']:.4f}, "
              f"val ppl {best['val_ppl']:.2f}")
        if base:
            delta = best["val_ppl"] - base
            print(f"n-gram baseline {base:.2f}, generator {best['val_ppl']:.2f} "
                  f"({delta:+.2f})")
        print(f"checkpoints in {out_dir}/  (best.pt, last.pt, history.json)")
        print(f"\nnext: python src/generate.py --checkpoint {best_path} "
              f"--n 100 --temperature 1.0 --seed {args.seed}")


if __name__ == "__main__":
    main()
