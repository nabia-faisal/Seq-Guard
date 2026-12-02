"""
SeqGuard - build and load generator A by name.

One place that knows how to turn the string "transformer" or "lstm" into a
model, and how to rebuild either one from a checkpoint. Everything else -
the training script, the sampler, Person 2's scoring code - goes through
here, so a checkpoint never has to be paired by hand with the right class and
the right constructor arguments.

A checkpoint written by `05_train.py` carries its own config dict, so:

    model, tok, ckpt = load_generator("models/transformer/best.pt")

is enough to get a working model back with no architecture flags repeated.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer import Tokenizer, PAD
from output_space import build_index_maps, build_index_maps_b
from model_transformer import SeqGuardTransformer
from model_lstm import SeqGuardLSTM
from model_diffusion import SeqGuardDiffusion

# arch -> (class, index-map builder, extra embedding rows)
#
# Generator A's two arms share the 21-way output space and embed exactly the
# frozen vocabulary. Generator B differs on both counts and the difference is
# structural, not a setting:
#
#   22-way head   A denoiser labels a fixed-width canvas, so positions past
#                 the end of the sequence need a label too, and that label is
#                 PAD. See output_space.predictable_tokens_b.
#   +1 embedding  B needs a MASK state to denoise from. The tokeniser is
#                 frozen and every A checkpoint bakes in its ids, so the mask
#                 is index len(tok) in B's embedding table only - never a
#                 token, never written into vocab_*.json.
#
# Both are derived here rather than passed in, so no caller can get them
# wrong and no checkpoint has to be paired by hand with the right widths.
ARCHS = {
    "transformer": (SeqGuardTransformer, build_index_maps, 0),
    "lstm": (SeqGuardLSTM, build_index_maps, 0),
    "diffusion": (SeqGuardDiffusion, build_index_maps_b, 1),
}


# Checkpoint-config keys that describe the RUN rather than the model's shape.
# They are recorded so a sample set can be reproduced and so the sampler knows
# what canvas and schedule the weights were trained under, but they are not
# constructor arguments, so they are stripped before the model is built.
# Listed explicitly rather than filtered by signature: a key that belongs to
# neither list is a typo, and it should still fail loudly.
RUN_METADATA_KEYS = ("tokenizer", "tokenizer_k", "canvas", "schedule")


def expected_vocab_size(arch, tokenizer):
    """The embedding width this arch needs for the given tokeniser."""
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}, expected one of {sorted(ARCHS)}")
    return len(tokenizer) + ARCHS[arch][2]


def build_generator(arch, tokenizer=None, **kwargs):
    """A fresh model of the named architecture, sized to the tokeniser.

    vocab_size, n_out and pad_id come from the tokeniser rather than from
    arguments: they are properties of the frozen vocabulary, not choices.
    """
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}, expected one of {sorted(ARCHS)}")
    cls, index_maps, extra_rows = ARCHS[arch]
    tok = tokenizer or Tokenizer("residue")
    _, out_to_vocab = index_maps(tok)
    kwargs.pop("arch", None)
    kwargs.pop("vocab_size", None)
    kwargs.pop("n_out", None)
    kwargs.pop("pad_id", None)
    for key in RUN_METADATA_KEYS:
        kwargs.pop(key, None)
    model = cls(
        vocab_size=len(tok) + extra_rows,
        n_out=len(out_to_vocab),
        pad_id=tok.stoi[PAD],
        **kwargs,
    )
    return model, tok


def load_generator(path, map_location="cpu", tokenizer=None):
    """Rebuild a trained generator from a checkpoint.

    Returns (model, tokenizer, checkpoint). The model is left in eval mode:
    every use of a loaded checkpoint in this project is scoring or sampling,
    and dropout left on would make both nondeterministic.
    """
    import torch

    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    config = dict(ckpt["config"])
    # Popped, not read in place: `tokenizer` would otherwise collide with
    # build_generator's own parameter of that name when config is splatted.
    tok_mode = config.pop("tokenizer", "residue")
    tok_k = config.pop("tokenizer_k", 3)
    tok = tokenizer or (Tokenizer("residue") if tok_mode == "residue"
                        else Tokenizer("kmer", k=tok_k))

    arch = config.pop("arch")
    model, tok = build_generator(arch, tok, **config)
    # Compared against the width this arch expects, not against len(tok)
    # directly: generator B's table is one row wider than the vocabulary by
    # design, so a bare equality check would reject every valid B checkpoint
    # while still catching the thing this guard is for - a vocabulary that
    # moved under a trained model.
    expected = expected_vocab_size(arch, tok)
    if expected != ckpt["config"]["vocab_size"]:
        raise ValueError(
            f"{path} was trained with vocab {ckpt['config']['vocab_size']} but "
            f"a {arch} on the current tokeniser needs {expected} "
            f"(tokeniser has {len(tok)}) - the vocabulary changed and this "
            f"checkpoint is invalid")
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tok, ckpt
