"""
SeqGuard - sampling from generator A.

Ancestral sampling: at each step take the logits for the next token, divide
by the temperature, softmax, draw one token from that distribution, feed it
back. No beam search and no greedy decoding - both collapse the output
distribution, and the whole point of generator A is to produce a *sample* of
what the model believes, which is what Person 2's memorisation numbers and
Person 3's detector are measured against.

What this file guarantees
-------------------------
  no invalid tokens     The head is 21 wide, so PAD, BOS and UNK have no
                        logit to be sampled from. Checked anyway below -
                        a guarantee nobody tests is a hope.
  EOS stops a sequence  Generation stops at EOS, it does not run to the
                        length cap. If samples all hit the cap, the detector
                        could separate real from generated on length alone,
                        which looks like a result and is not one. The
                        fraction that terminated on their own is reported
                        with every run.
  temperature and seed  Written into the FASTA headers AND the sidecar JSON,
                        because the numbers downstream depend on both and a
                        bare samples file is unusable six weeks later.

Temperatures
------------
1.0 for the headline samples, with no top-k: that is the model's actual
distribution, and anything else is a different distribution being passed off
as the model's. 0.7 and 1.3 are generated as separate, separately-labelled
sets for the temperature sweep - never mixed into the headline set.

Run from the project root:
    python src/generate.py --checkpoint models/transformer_seed0/best.pt \\
        --n 1000 --temperature 1.0 --seed 0

    # the sweep, three labelled sets
    for t in 0.7 1.0 1.3; do
        python src/generate.py --checkpoint models/transformer_seed0/best.pt \\
            --n 1000 --temperature $t --seed 0
    done
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer import Tokenizer, PAD, BOS, EOS, SPECIALS
from output_space import build_index_maps, predictable_tokens
from generators import load_generator

SAMPLE_DIR = Path("data/processed/samples")


@torch.no_grad()
def sample(model, tokenizer, n=10, temperature=1.0, top_k=None, max_new=500,
           batch_size=64, device="cpu", seed=None, progress=False):
    """Draw `n` sequences. Returns a list of dicts, one per sequence.

    Each dict has: seq, length, terminated (did it emit EOS rather than hit
    the cap), and the temperature and seed it was drawn under.

    The same sampling path serves both architectures: the full prefix is
    re-run at every step rather than caching anything. A KV cache for the
    Transformer and a carried hidden state for the LSTM would be two
    different code paths to keep correct, for a saving that does not matter
    at a 500-token cap.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0; for greedy decoding use top_k=1")
    if seed is not None:
        torch.manual_seed(seed)

    # eval() matters: with dropout left on, the samples come from a
    # perturbed model and two identical runs disagree.
    model.eval()
    model.to(device)
    _, out_to_vocab = build_index_maps(tokenizer)
    out_to_vocab = out_to_vocab.to(device)
    bos_id, eos_id, pad_id = (tokenizer.stoi[BOS], tokenizer.stoi[EOS],
                              tokenizer.stoi[PAD])
    cap = min(max_new, getattr(model, "max_len", max_new + 1) - 1)

    results = []
    while len(results) < n:
        b = min(batch_size, n - len(results))
        x = torch.full((b, 1), bos_id, dtype=torch.long, device=device)
        done = torch.zeros(b, dtype=torch.bool, device=device)

        for _ in range(cap):
            logits = model(x)[:, -1, :] / temperature       # (b, n_out)
            if top_k is not None:
                kth = logits.topk(min(top_k, logits.size(-1)), dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            out_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)  # (b,)

            # Output space (0..20) back to vocab space (0..23) before it is
            # fed in again. Skipping this is the bug that produces sequences
            # of plausible length made of the wrong residues.
            next_ids = out_to_vocab[out_ids]
            # Finished rows get PAD so the tensor stays rectangular; those
            # positions are cut off at decode time.
            next_ids = torch.where(done, torch.full_like(next_ids, pad_id), next_ids)
            x = torch.cat([x, next_ids[:, None]], dim=1)

            done = done | next_ids.eq(eos_id)
            if bool(done.all()):
                break

        for row in x.tolist():
            ids = row[1:]                                   # drop BOS
            terminated = eos_id in ids
            if terminated:
                ids = ids[:ids.index(eos_id)]
            else:
                ids = [i for i in ids if i != pad_id]
            results.append({
                "seq": tokenizer.decode(ids),
                "length": len(tokenizer.decode(ids)),
                "terminated": terminated,
                "temperature": temperature,
                "top_k": top_k,
                "seed": seed,
            })
        if progress:
            print(f"  {len(results)}/{n}", flush=True)

    return results[:n]


def check(samples, tokenizer):
    """Sanity checks on a sample set, plus the stats worth reporting.

    These are the things to look at before trusting a run: no illegal
    characters, sequences that terminate on their own, and lengths in the
    range the corpus was filtered to (50-500).
    """
    allowed = set("".join(t for t in predictable_tokens(tokenizer) if t != EOS))
    illegal, specials = set(), []
    for s in samples:
        illegal |= set(s["seq"]) - allowed
        if any(sp in s["seq"] for sp in SPECIALS):
            specials.append(s["seq"][:40])

    lengths = sorted(s["length"] for s in samples)
    n = len(lengths)
    stats = {
        "n": n,
        "terminated": sum(s["terminated"] for s in samples),
        "terminated_frac": sum(s["terminated"] for s in samples) / max(n, 1),
        "length_min": lengths[0] if n else 0,
        "length_median": lengths[n // 2] if n else 0,
        "length_mean": sum(lengths) / max(n, 1),
        "length_max": lengths[-1] if n else 0,
        "illegal_chars": sorted(illegal),
        "special_token_text": specials[:3],
        "n_unique": len({s["seq"] for s in samples}),
    }
    assert not illegal, f"illegal characters in generated sequences: {sorted(illegal)}"
    assert not specials, f"special-token text leaked into sequences: {specials[:3]}"
    return stats


def write_samples(samples, stats, path, meta):
    """FASTA plus a sidecar JSON. Temperature and seed go in both."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tag = meta["tag"]
    with open(path, "w", newline="\n") as fh:
        for i, s in enumerate(samples, 1):
            fh.write(f">{tag}_{i:05d} temperature={s['temperature']} "
                     f"seed={s['seed']} top_k={s['top_k']} "
                     f"length={s['length']} terminated={int(s['terminated'])}\n")
            for j in range(0, len(s["seq"]), 60):
                fh.write(s["seq"][j:j + 60] + "\n")

    side = path.with_suffix(".json")
    with open(side, "w", newline="\n") as fh:
        json.dump({**meta, "stats": stats}, fh, indent=2)
    return path, side


def main():
    p = argparse.ArgumentParser(description="Sample sequences from generator A.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=None,
                   help="omit for the headline samples - top-k is a different "
                        "distribution from the model's")
    p.add_argument("--max-new", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None,
                   help="output FASTA (default data/processed/samples/<tag>.fasta)")
    p.add_argument("--print", dest="show", type=int, default=2,
                   help="print the first N sequences")
    args = p.parse_args()

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))

    model, tok, ckpt = load_generator(args.checkpoint, map_location=device)
    arch = ckpt["config"]["arch"]
    print(f"{arch} from {args.checkpoint} (epoch {ckpt['epoch']}), "
          f"{model.n_params():,} parameters on {device}")
    print(f"sampling {args.n} sequences at temperature {args.temperature}, "
          f"top_k {args.top_k}, seed {args.seed}\n")

    samples = sample(model, tok, n=args.n, temperature=args.temperature,
                     top_k=args.top_k, max_new=args.max_new,
                     batch_size=args.batch_size, device=device, seed=args.seed)
    stats = check(samples, tok)

    tag = f"{arch}_t{args.temperature}_seed{args.seed}"
    if args.top_k:
        tag += f"_topk{args.top_k}"
    out = Path(args.out) if args.out else SAMPLE_DIR / f"{tag}.fasta"
    meta = {
        "tag": tag,
        "arch": arch,
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": ckpt["epoch"],
        "tokenizer": tok.name,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "seed": args.seed,
        "max_new": args.max_new,
        "n_requested": args.n,
        "model_config": ckpt["config"],
    }
    fasta, side = write_samples(samples, stats, out, meta)

    print(f"terminated on EOS: {stats['terminated']}/{stats['n']} "
          f"({stats['terminated_frac']:.1%})")
    print(f"length min/median/mean/max: {stats['length_min']}/"
          f"{stats['length_median']}/{stats['length_mean']:.0f}/{stats['length_max']}")
    print(f"unique sequences: {stats['n_unique']}/{stats['n']}")
    if stats["terminated_frac"] < 0.9:
        print("  WARNING: many samples hit the length cap instead of emitting "
              "EOS. The model has not learnt where to stop, and a detector "
              "could then separate real from generated on length alone.")
    for s in samples[:args.show]:
        print(f"\n  len {s['length']}, terminated {s['terminated']}\n  {s['seq'][:120]}"
              + ("..." if s["length"] > 120 else ""))
    print(f"\nwrote {fasta}\n      {side}")


if __name__ == "__main__":
    main()
