"""Move arm provenance out of a checkpoint's `config`, where it breaks loading.

What went wrong
---------------
`08_train_diffusion.py` briefly recorded `train_frac`, `subset_seed` and
`train_n` in the checkpoint's `config` dict. `generators.load_generator` splats
`config` straight into the model constructor, so every checkpoint written in
that window raises

    TypeError: SeqGuardDiffusion.__init__() got an unexpected keyword
    argument 'train_frac'

and cannot be loaded at all - not for scoring, not for sampling, not for
`--resume`. The reduced-data arms are the only runs affected, and they are
precisely the runs the ablation needs.

Nothing is wrong with the weights. The fix is to move those three keys from
`config` to `extra["arm"]`, where the trainer now puts them, and rewrite the
file. No retraining.

Why a script and not a one-liner: the arms take 1.6 to 2.6 h each, two were
still training when this was found, and `--resume` reads `last.pt` - so this
has to be re-runnable, safe to apply twice, and safe to apply to a checkpoint
that was already correct.

    python src/13_fix_arm_config.py models/diffusion_frac25/*.pt
    python src/13_fix_arm_config.py --check models/diffusion_frac25/last.pt
"""
import argparse
import sys
from pathlib import Path

import torch

# Exactly the keys the trainer used to misplace. Deliberately a fixed list
# rather than "anything the constructor rejects": this must not quietly
# discard a real model hyperparameter that a future arch does accept.
MISPLACED = ("train_frac", "subset_seed", "train_n")


def fix(path, check_only=False):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})
    found = {k: config[k] for k in MISPLACED if k in config}
    if not found:
        print(f"  ok      {path}  (nothing misplaced)")
        return False
    if check_only:
        print(f"  BROKEN  {path}  config holds {list(found)}")
        return True

    extra = ckpt.setdefault("extra", {})
    arm = extra.setdefault("arm", {})
    for k, v in found.items():
        # Do not overwrite a value the trainer already wrote correctly.
        arm.setdefault(k, v)
        del config[k]
    # Written to a temporary path and moved, so an interrupted save cannot
    # leave a 59 MB checkpoint truncated - these are 1.6 h of GPU each.
    tmp = Path(str(path) + ".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)
    print(f"  fixed   {path}  moved {list(found)} -> extra['arm']")
    return True


def main():
    p = argparse.ArgumentParser(
        description="Repair checkpoints whose config holds arm metadata.")
    p.add_argument("paths", nargs="+")
    p.add_argument("--check", action="store_true",
                   help="report without writing; exits 1 if any are broken")
    args = p.parse_args()

    paths = [Path(x) for x in args.paths]
    missing = [x for x in paths if not x.exists()]
    if missing:
        sys.exit(f"no such checkpoint: {missing[0]}")

    print(f"{'checking' if args.check else 'repairing'} {len(paths)} "
          f"checkpoint(s)")
    hits = sum(fix(x, args.check) for x in paths)
    if args.check:
        print(f"\n{hits} of {len(paths)} need repair")
        sys.exit(1 if hits else 0)
    print(f"\n{hits} repaired, {len(paths) - hits} already fine")

    # Prove it: a repaired checkpoint has to actually load.
    sys.path.insert(0, str(Path(__file__).parent))
    from generators import load_generator
    for x in paths:
        model, tok, ckpt = load_generator(x, map_location="cpu")
        arm = ckpt.get("extra", {}).get("arm", {})
        print(f"  loads   {x}  epoch {ckpt['epoch']}, "
              f"{model.n_params():,} params, train_n={arm.get('train_n')}")


if __name__ == "__main__":
    main()
