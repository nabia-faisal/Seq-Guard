"""
SeqGuard - generator A, LSTM variant.

Same contract as the Transformer: forward(x) takes (batch, seq) token ids and
returns (batch, seq, n_out) logits, where position i predicts token i+1 and
depends only on positions <= i. Same 21-way output head, same index maps,
same `data.collate` batches. So `05_train.py` and `generate.py` drive it with
no changes, and the only difference between the two arms of the comparison is
the architecture.

Why an LSTM at all
------------------
It is the control. The memorisation and detectability numbers Person 2 and
Person 3 measure are interesting only if they are a property of a trained
generator rather than of attention specifically. A recurrent model with a
comparable parameter count, trained on identical batches with the identical
loop, is what lets us say which of the two it is.

Causality is free here
----------------------
An LSTM reads left to right, so the hidden state at position i cannot contain
position i+1 - there is no causal mask to get wrong. (This holds only because
`bidirectional=False`. Turning it on would make the model see the whole
sequence and the training loss would collapse to near zero while generation
stayed noise, exactly the silent failure the Transformer's causal mask risks.
It is asserted in __init__ rather than left to a comment.)

Padding
-------
Padded positions still get run through the recurrence, but their outputs are
never used: the matching targets are IGNORE_INDEX, so they contribute nothing
to the loss. Padding sits at the END of every row and an LSTM cannot look
forward, so no real position is ever contaminated by it - which is why there
is no pack_padded_sequence here. The padding-invariance test below checks
that claim rather than asserting it.

Run directly for shape, causality and padding tests:
    python src/model_lstm.py
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer import Tokenizer, PAD
from output_space import predictable_tokens, build_index_maps


class SeqGuardLSTM(nn.Module):
    """Embedding -> stacked unidirectional LSTM -> layer norm -> 21-way head."""

    arch = "lstm"

    def __init__(self, vocab_size, n_out, d_model=256, n_layers=2, hidden=600,
                 dropout=0.1, pad_id=0, bidirectional=False):
        # hidden=600 is not a round number by accident: at 2 layers it gives
        # 4.96M parameters against the Transformer default's 4.88M, within
        # 2%. The control has to be matched on capacity, or a difference in
        # memorisation is just a difference in size.
        super().__init__()
        if bidirectional:
            raise ValueError(
                "a bidirectional LSTM is not a language model: it sees the "
                "token it is asked to predict")
        self.vocab_size = vocab_size
        self.n_out = n_out
        self.pad_id = pad_id
        self.hidden = hidden

        # padding_idx keeps PAD's embedding at zero and stops it collecting a
        # gradient, which is the one thing PAD should never learn.
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.ln_f = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):
        """x: (batch, seq) token ids -> (batch, seq, n_out) logits.

        No hidden state is threaded in or out. An LSTM could sample
        incrementally by carrying its state forward, but `generate.py`
        re-runs the full prefix for both architectures: one sampling path
        shared by both arms, and nothing that can drift out of sync. At a
        500-token cap the waste is irrelevant.
        """
        h = self.drop(self.tok_emb(x))
        out, _ = self.lstm(h)
        return self.head(self.ln_f(self.drop(out)))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def config(self):
        """The arguments needed to rebuild this model, for the checkpoint."""
        return {
            "arch": self.arch,
            "vocab_size": self.vocab_size,
            "n_out": self.n_out,
            "d_model": self.tok_emb.embedding_dim,
            "n_layers": self.lstm.num_layers,
            "hidden": self.hidden,
            "pad_id": self.pad_id,
        }


# --- tests -----------------------------------------------------------------

def test_shapes(model, vocab_size, device="cpu"):
    x = torch.randint(0, vocab_size, (4, 37), device=device)
    out = model(x)
    assert out.shape == (4, 37, model.n_out), f"got {tuple(out.shape)}"
    print(f"  shapes ok: {tuple(out.shape)}")


def test_causality(model, vocab_size, device="cpu"):
    """Free for a recurrent model, but worth asserting anyway: it is what
    would break the moment someone sets bidirectional=True."""
    model.eval()
    torch.manual_seed(0)
    x = torch.randint(4, vocab_size, (1, 20), device=device)
    with torch.no_grad():
        a = model(x)
        x2 = x.clone()
        x2[0, 15] = (x2[0, 15] + 1) % vocab_size
        b = model(x2)
    before = (a[0, :15] - b[0, :15]).abs().max().item()
    after = (a[0, 15:] - b[0, 15:]).abs().max().item()
    assert before < 1e-6, f"CAUSALITY VIOLATED: earlier outputs moved {before:.2e}"
    assert after > 0, "changing a token changed nothing downstream - check wiring"
    print(f"  causality ok: earlier positions moved {before:.2e}, later {after:.2e}")


def test_padding_invariance(model, tokenizer, device="cpu"):
    """Trailing padding must not change the logits at real positions."""
    model.eval()
    pad_id = tokenizer.stoi[PAD]
    ids = tokenizer.encode("MKVLATTGWKACDEFH")
    with torch.no_grad():
        a = model(torch.tensor([ids], device=device))
        b = model(torch.tensor([ids + [pad_id] * 11], device=device))[:, :len(ids)]
    gap = (a - b).abs().max().item()
    assert gap < 1e-5, f"PADDING LEAK: logits moved {gap:.2e} when padded"
    print(f"  padding invariance ok: logits moved {gap:.2e}")


def main():
    tok = Tokenizer("residue")
    _, out_to_vocab = build_index_maps(tok)
    n_out = len(out_to_vocab)
    print(f"vocab {len(tok)}, predictable {n_out}: {predictable_tokens(tok)}\n")

    torch.manual_seed(0)
    model = SeqGuardLSTM(len(tok), n_out, pad_id=tok.stoi[PAD])
    print(f"parameters: {model.n_params():,}\n")
    test_shapes(model, len(tok))
    test_causality(model, len(tok))
    test_padding_invariance(model, tok)
    print("\nall tests passed")


if __name__ == "__main__":
    main()
