"""
SeqGuard - sample sequences from generator B.

Writes exactly the format `generate.py` writes - FASTA plus a sidecar JSON -
by importing its `check` and `write_samples` rather than reimplementing them.
H2 (the handoff that unblocks Person 3's cross-generator work) is blocked the
moment that format drifts, so there is deliberately no second copy of it.

The RNG stream, and why B has to care
-------------------------------------
Person 1 sampled generator A's two arms with `--seed 0` each and got 71.5%
position identity between them across the first batch, against a 6.6%
background. Two competent models of the same corpus assign similar
probabilities, so an identical stream of uniform draws picks the same residue
most of the time - an artifact that reads exactly like a memorisation finding.
See notes/generator_a_run2.md.

B inherits that hazard and adds to it. `generate.stream_seed` folds the
architecture, temperature and top_k into the seed; B has further knobs that
change the model's output without changing any of those - the step count and
the commit rule - so they are folded in here through the `which`
discriminator. Two B sample sets drawn at the same temperature but different
step counts therefore draw independently, and every set stays exactly
reproducible from its recorded settings.

Headline convention
-------------------
`--steps 256 --commit random --temperature 1.0`, matching A's headline
convention of temperature 1.0 with no top-k: it is the model's own
distribution. Confidence decoding produces better-looking samples from a
biased distribution and is shipped as a separately labelled set, never mixed
into the headline. Person 3's cross-generator result is only meaningful if A's
headline and B's headline were drawn under matched conventions.

Malformed samples are reported, not repaired
--------------------------------------------
A denoiser can emit a canvas that is not `residues* EOS PAD*` - a residue
after EOS, a hole in the middle, no EOS at all. Those are counted and the rate
goes in the sidecar as `malformed_frac`, with a breakdown by failure shape.
That rate is the price of non-autoregressive generation and it is a result in
its own right; cleaning it up silently would hide the one cost that
distinguishes B from A.

Run from the project root:
    python src/generate_diffusion.py --checkpoint models/diffusion_seed0/best.pt \
        --n 1000 --steps 256 --temperature 1.0 --seed 0
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from generators import load_generator
from generate import check, write_samples, stream_seed, SAMPLE_DIR
from diffusion import CANVAS, mask_id, sample


def main():
    p = argparse.ArgumentParser(description="Sample sequences from generator B.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--steps", type=int, default=256,
                   help="denoising steps; 256 is the headline, and the sweep "
                        "is {32, 128, 256}")
    p.add_argument("--commit", choices=("random", "confidence"), default="random",
                   help="omit for the headline samples - confidence decoding "
                        "is a different distribution from the model's")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--canvas", type=int, default=None,
                   help="defaults to the canvas the checkpoint was trained on")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None,
                   help="output FASTA (default data/processed/samples/<tag>.fasta)")
    p.add_argument("--print", dest="show", type=int, default=2,
                   help="print the first N sequences")
    p.add_argument("--quiet", action="store_true",
                   help="suppress the live progress line")
    p.add_argument("--slow-commit", action="store_true",
                   help="use the per-row commit loop instead of the "
                        "batch-wide one. Same distribution, different RNG "
                        "stream, ~2x slower - for checking only, never for a "
                        "shipped sample set")
    args = p.parse_args()

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))

    model, tok, ckpt = load_generator(args.checkpoint, map_location=device)
    model.to(device)
    arch = ckpt["config"]["arch"]
    if arch != "diffusion":
        raise SystemExit(
            f"{args.checkpoint} is a {arch} checkpoint - use generate.py for "
            f"generator A")

    # The canvas has to match training: the model's PAD prior, and therefore
    # where it puts EOS, is learned at one specific width.
    trained_canvas = ckpt["config"].get("canvas", ckpt["config"].get("max_len", CANVAS))
    canvas = args.canvas or trained_canvas
    if canvas != trained_canvas:
        print(f"WARNING: sampling on a {canvas}-wide canvas but the checkpoint "
              f"was trained at {trained_canvas}. The length distribution and "
              f"the malformed rate will not be comparable to the headline sets.")

    schedule = ckpt["config"].get("schedule", "linear")
    print(f"{arch} from {args.checkpoint} (epoch {ckpt['epoch']}), "
          f"{model.n_params():,} parameters on {device}")
    print(f"sampling {args.n} sequences: steps {args.steps}, commit "
          f"{args.commit}, temperature {args.temperature}, canvas {canvas}, "
          f"schedule {schedule}, seed {args.seed}\n")

    # The checkpoint name keeps last.pt from overwriting the headline set, and
    # the sampler knobs keep two otherwise-identical runs on independent
    # streams. See the module docstring.
    stem = Path(args.checkpoint).stem
    ckpt_part = "" if stem == "best" else f"_{stem}"

    # ...and the RUN directory keeps one run from overwriting another. Without
    # this, every knob in the tag can match while the checkpoint is from a
    # different model entirely: models/diffusion_overfit200/best.pt at the
    # headline settings tagged itself `diffusion_s256_random_t1.0_seed0` and
    # would have silently replaced the shipped headline FASTA. The reduced-data
    # arms collide the same way, and there are now three such runs.
    #
    # The canonical run keeps an empty part, so every sample set already on
    # disk keeps the name it was shipped under and the stream seeds of the
    # existing sets do not move.
    run_name = Path(args.checkpoint).parent.name
    run_part = ("" if run_name in ("", ".", f"diffusion_seed{args.seed}")
                else f"_{run_name.removeprefix('diffusion_')}")
    which = f"{run_part}{ckpt_part}_s{args.steps}_{args.commit}"
    sseed = stream_seed(args.seed, arch, args.temperature, None, which)

    g = torch.Generator(device=device)
    g.manual_seed(sseed)

    # Two modes, for the same reason generate.Progress has two: a carriage
    # return rewrites one line on a terminal, but redirected to a file or a
    # pipe those would be noise, so it prints one line per completed batch
    # instead. Silence when redirected is worse than noise - a long sampling
    # run then gives no way to tell a slow run from a hung one, which is the
    # only question you actually want answered while it is going.
    t_start = time.perf_counter()
    tty = sys.stdout.isatty()

    def progress(s, steps, done, total):
        if args.quiet and tty:
            return
        el = time.perf_counter() - t_start
        if tty:
            print(f"\r  {done}/{total} sequences  step {s}/{steps}  "
                  f"{el:5.0f}s   ", end="", flush=True)
        elif s == steps:
            # One line per batch, with an ETA from sequences actually finished.
            eta = (el / done) * (total - done) if done else 0.0
            print(f"  {done}/{total} sequences  {el:.0f}s elapsed, "
                  f"~{eta / 60:.0f} min left", flush=True)

    samples = sample(model, tok, n=args.n, steps=args.steps,
                     temperature=args.temperature, canvas=canvas,
                     commit=args.commit, schedule=schedule, device=device,
                     generator=g, batch_size=args.batch_size,
                     progress=progress, slow_commit=args.slow_commit)
    if not args.quiet:
        print()

    for s in samples:
        s["seed"] = args.seed

    # `check` asserts no illegal characters and no special-token text, exactly
    # as it does for A, and returns the same stats block so Person 3's loader
    # needs no special case.
    stats = check(samples, tok)

    verdicts = Counter(s["verdict"] for s in samples)
    malformed = sum(v for k, v in verdicts.items() if k != "ok")
    stats["verdicts"] = dict(verdicts)
    stats["malformed"] = malformed
    stats["malformed_frac"] = malformed / max(len(samples), 1)

    tag = (f"{arch}{run_part}{ckpt_part}_s{args.steps}_{args.commit}"
           f"_t{args.temperature}_seed{args.seed}")
    out = Path(args.out) if args.out else SAMPLE_DIR / f"{tag}.fasta"
    # A sample set is an H2 deliverable and re-drawing one is 15-55 min, so
    # refuse rather than clobber. --out is the deliberate override.
    if out.exists() and not args.out:
        raise SystemExit(
            f"{out} already exists.\n"
            f"Re-drawing it would replace a shipped sample set. Delete it "
            f"first if that is what you mean, or pass --out.")
    meta = {
        "tag": tag,
        "arch": arch,
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": ckpt["epoch"],
        "tokenizer": tok.name,
        "temperature": args.temperature,
        "top_k": None,
        "seed": args.seed,
        "stream_seed": sseed,
        # B's own knobs. Same keys where A has them, new ones where it does not.
        "steps": args.steps,
        "commit_rule": args.commit,
        # Which selection path drew this set. The two are distributionally
        # equivalent but consume the RNG differently, so a set is only
        # reproducible against the implementation that drew it.
        "commit_impl": "loop" if args.slow_commit else "batch",
        "canvas": canvas,
        "schedule": schedule,
        "max_new": canvas,
        "n_requested": args.n,
        "model_config": ckpt["config"],
        "note": ("generator B is masked discrete diffusion; its head is 22-way "
                 "(residues + EOS + PAD) and its NLL is an upper bound, not "
                 "comparable to generator A's exact perplexity"),
    }
    fasta, side = write_samples(samples, stats, out, meta)

    print(f"terminated on EOS: {stats['terminated']}/{stats['n']} "
          f"({stats['terminated_frac']:.1%})")
    print(f"length min/median/mean/max: {stats['length_min']}/"
          f"{stats['length_median']}/{stats['length_mean']:.0f}/{stats['length_max']}")
    print(f"unique: {stats['n_unique']}/{stats['n']}")
    print(f"malformed: {malformed}/{stats['n']} ({stats['malformed_frac']:.1%}) "
          f"{dict(verdicts)}")
    if stats["malformed_frac"] > 0.05:
        print("  ^ above the 5% gate in notes/generator_b_plan.md. Report it, "
              "do not post-process it away.")
    print(f"\nwrote {fasta}\n      {side}")

    for s in samples[:args.show]:
        print(f"\n>{s['length']} residues, {s['verdict']}\n{s['seq'][:120]}"
              + ("..." if len(s["seq"]) > 120 else ""))


if __name__ == "__main__":
    main()
