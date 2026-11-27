"""
SeqGuard - the 21-way output space, shared by every generator.

The vocabulary has 24 entries but only 21 are legitimate predictions: the 20
residues plus EOS. PAD, BOS and UNK are inputs, never outputs. Both generator
A variants project to 21 rather than 24, so an invalid token is impossible to
generate by construction - nothing relies on someone remembering to mask
three logits at sampling time.

Because the output layer lives in a different index space from the input
embedding, three things have to be converted and all three are easy to get
silently wrong:

  targets        vocab ids (0..23) -> output ids (0..20), keeping IGNORE_INDEX
  samples        output ids (0..20) -> vocab ids (0..23) before feeding back
  weight tying   impossible here, the two spaces differ in size. Do not try.

This is a library. Run it directly to self-test the maps:
    python src/output_space.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer import Tokenizer, PAD, BOS, EOS, UNK
from data import IGNORE_INDEX


def predictable_tokens(tokenizer):
    """The 21 tokens a generator may emit: the residues, then EOS.

    The order is set here, not inherited from the tokeniser - in the
    tokeniser EOS is id 2, among the specials, so filtering alone would put
    it at output slot 0 and interleave the "stop" class in the middle of the
    thing a reader expects to be 20 residues. Pinning EOS last means output
    slots 0..19 are the residues in alphabetical order and slot 20 is EOS,
    which is what every print, histogram and confusion matrix in the report
    assumes.

    Nothing else depends on this order: the index maps convert both ways and
    the n-gram baseline looks its probabilities up by token string, so its
    perplexities stay comparable either way.
    """
    residues = [t for t in tokenizer.tokens if t not in (PAD, BOS, UNK, EOS)]
    return residues + [EOS]


def build_index_maps(tokenizer):
    """Maps between full-vocab ids (0..23) and output ids (0..20).

    Returns (vocab_to_out, out_to_vocab) as LongTensors. vocab_to_out holds
    -1 for tokens with no output slot.
    """
    out_tokens = predictable_tokens(tokenizer)
    out_to_vocab = torch.tensor([tokenizer.stoi[t] for t in out_tokens], dtype=torch.long)
    vocab_to_out = torch.full((len(tokenizer),), -1, dtype=torch.long)
    for out_id, vocab_id in enumerate(out_to_vocab.tolist()):
        vocab_to_out[vocab_id] = out_id
    return vocab_to_out, out_to_vocab


def target_to_output_index(targets, vocab_to_out, ignore_index=IGNORE_INDEX):
    """Targets in vocab-id space -> targets in output-id space.

    `data.collate` emits targets as vocab ids with padded positions set to
    IGNORE_INDEX. Those positions must survive the remap untouched: indexing
    `vocab_to_out` with -100 would either crash or wrap around to a real
    token, and a wrapped one would quietly train the model on garbage.

    A vocab id with no output slot (PAD, BOS, UNK appearing as a target) is
    also mapped to IGNORE_INDEX rather than left at -1. It should never
    happen with the frozen tokeniser, but -1 is a legal negative index in
    torch and would be read as "the last class", so failing quietly here is
    exactly the kind of bug worth closing off.
    """
    vocab_to_out = vocab_to_out.to(targets.device)
    out = torch.full_like(targets, ignore_index)
    real = targets != ignore_index
    out[real] = vocab_to_out[targets[real]]
    out[out == -1] = ignore_index
    return out


# --- self-test -------------------------------------------------------------

def main():
    tok = Tokenizer("residue")
    vocab_to_out, out_to_vocab = build_index_maps(tok)
    out_tokens = predictable_tokens(tok)

    print(f"vocab {len(tok)}, predictable {len(out_tokens)}")
    print(f"output space: {out_tokens}\n")

    assert len(out_tokens) == 21, f"expected 21 predictable tokens, got {len(out_tokens)}"
    assert out_tokens[-1] == EOS, "EOS must be the last output slot"
    for special in (PAD, BOS, UNK):
        assert vocab_to_out[tok.stoi[special]].item() == -1, f"{special} must have no output slot"

    # Round-trip every predictable token: vocab -> out -> vocab.
    for t in out_tokens:
        vid = tok.stoi[t]
        oid = vocab_to_out[vid].item()
        assert 0 <= oid < 21 and out_to_vocab[oid].item() == vid, f"round-trip failed on {t!r}"
    print(f"  index maps round-trip on all {len(out_tokens)} predictable tokens")

    # Remap must preserve IGNORE_INDEX and convert everything else.
    targets = torch.tensor([[tok.stoi["M"], tok.stoi[EOS], IGNORE_INDEX, IGNORE_INDEX]])
    remapped = target_to_output_index(targets, vocab_to_out)
    assert remapped[0, 0].item() == vocab_to_out[tok.stoi["M"]].item()
    assert remapped[0, 1].item() == 20, "EOS should land in the last output slot"
    assert (remapped[0, 2:] == IGNORE_INDEX).all(), "padded targets must stay ignored"
    print(f"  remap ok: {targets.tolist()[0]} -> {remapped.tolist()[0]}")

    # A target that has no output slot must be ignored, not wrapped to -1.
    bad = torch.tensor([[tok.stoi[BOS]]])
    assert target_to_output_index(bad, vocab_to_out)[0, 0].item() == IGNORE_INDEX
    print("  unpredictable targets are ignored, not wrapped")

    print("\nall tests passed")


if __name__ == "__main__":
    main()
