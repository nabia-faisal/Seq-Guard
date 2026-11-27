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
from output_space import build_index_maps
from model_transformer import SeqGuardTransformer
from model_lstm import SeqGuardLSTM

ARCHS = {"transformer": SeqGuardTransformer, "lstm": SeqGuardLSTM}


def build_generator(arch, tokenizer=None, **kwargs):
    """A fresh model of the named architecture, sized to the tokeniser.

    vocab_size, n_out and pad_id come from the tokeniser rather than from
    arguments: they are properties of the frozen vocabulary, not choices.
    """
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}, expected one of {sorted(ARCHS)}")
    tok = tokenizer or Tokenizer("residue")
    _, out_to_vocab = build_index_maps(tok)
    kwargs.pop("arch", None)
    kwargs.pop("vocab_size", None)
    kwargs.pop("n_out", None)
    kwargs.pop("pad_id", None)
    model = ARCHS[arch](
        vocab_size=len(tok),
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
    tok_mode = config.pop("tokenizer", "residue")
    tok_k = config.pop("tokenizer_k", 3)
    tok = tokenizer or (Tokenizer("residue") if tok_mode == "residue"
                        else Tokenizer("kmer", k=tok_k))

    arch = config.pop("arch")
    model, tok = build_generator(arch, tok, **config)
    if len(tok) != ckpt["config"]["vocab_size"]:
        raise ValueError(
            f"{path} was trained with vocab {ckpt['config']['vocab_size']} but "
            f"the tokeniser now has {len(tok)} - the vocabulary changed and "
            f"this checkpoint is invalid")
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tok, ckpt
