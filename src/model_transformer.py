"""
SeqGuard - generator A, Transformer variant.

Contract
--------
forward(x) takes token ids of shape (batch, seq_len) and returns logits of
shape (batch, seq_len, n_out). At every position the logits describe what
comes NEXT, so position i must depend only on positions <= i.

Output width
------------
The vocabulary has 24 entries but only 21 are legitimate predictions: the 20
residues plus EOS. PAD, BOS and UNK are inputs, never outputs. Projecting to
21 makes an invalid token impossible to generate, rather than relying on
everyone remembering to mask three logits at sampling time. Target ids must
therefore be remapped into 0..20 - see `output_space.target_to_output_index`.

The two masks
-------------
These do different jobs and you need both.

  causal mask   Position i must not see i+1 onwards. Without it the model
                reads the answer while predicting it: training loss drops
                toward zero, it looks excellent, and generation is noise
                because at sampling time there is no future to read. It
                fails silently - nothing crashes.

  padding mask  Batches are padded to their longest member. Attending to
                padding lets real positions pull in meaningless vectors.

Both masks hide KEYS, not queries. A query sitting on a padded position still
produces an output vector; it is simply never used, because the corresponding
target is IGNORE_INDEX. Masking pad queries as well would leave rows whose
every key is -inf, and softmax over an all--inf row is NaN, which then
poisons the whole batch through the gradient.

Acknowledgement
---------------
The architecture follows Karpathy's nanoGPT (MIT), the canonical minimal
decoder-only Transformer: pre-norm blocks, a fused QKV projection, learned
positional embeddings, GELU feed-forward at 4x width. The attention is
written out by hand here rather than calling
F.scaled_dot_product_attention, because the mask logic is the part of this
project a reader has to be able to check. What is specific to SeqGuard is the
21-way output head, the padding mask, and the causality test below.

Run this file directly to check shapes and to run the causal-mask test,
which is the one that matters:
    python src/model_transformer.py
"""

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer import Tokenizer, PAD, BOS, EOS, SPECIALS
# Re-exported: the index maps are shared with the LSTM variant and with
# Person 2's scoring code, so they live in one module.
from output_space import predictable_tokens, build_index_maps, target_to_output_index


# --- the model -------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """Multi-head self-attention, causally masked.

    Shapes, per head:

        Q, K, V            (batch, heads, seq, head_dim)
        scores = QK^T      (batch, heads, seq, seq)
        scaled              divide by sqrt(head_dim)
        masked              future positions and padding -> -inf
        weights = softmax over the LAST dim
        out = weights @ V  (batch, heads, seq, head_dim)
        then merge heads back to (batch, seq, d_model) and project

    Why the sqrt(head_dim): without it the dot products grow with dimension,
    the softmax saturates, and gradients vanish.

    Masking with -inf before the softmax (not zeroing after) is what makes
    the masked positions contribute exactly zero probability. Zeroing
    afterwards would leave the weights un-normalised.

    Two implementations, one meaning
    --------------------------------
    `fast=True` calls F.scaled_dot_product_attention, which dispatches to a
    fused kernel and never materialises the (batch, heads, T, T) score matrix.
    At T=500 that matrix is what made run 1 take 48 minutes an epoch.

    `fast=False` is the explicit version below: every step written out, every
    mask visible. It is the reference. `test_fast_matches_reference` asserts
    the two agree, and `test_causality` is run against both, so the speed does
    not come at the cost of a path nobody can check.
    """

    def __init__(self, d_model, n_heads, dropout=0.1, fast=True):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout
        self.fast = fast

        # One fused projection for Q, K and V: a single matmul instead of
        # three, split afterwards. Same maths, fewer kernel launches.
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x, pad_mask=None):
        """x: (batch, seq, d_model) -> (batch, seq, d_model)

        pad_mask: (batch, seq) bool, True where the position is padding.
        """
        B, T, C = x.shape

        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.fast:
            # is_causal=True and no explicit padding mask. That is not a
            # shortcut: `data.collate` pads only at the END of a row, so every
            # padded key sits at a position later than every real query, and
            # the causal mask already excludes it. Queries that sit ON padding
            # do attend to real keys, but their outputs are discarded because
            # the matching target is IGNORE_INDEX. The model's forward asserts
            # the trailing-padding property once per batch rather than trusting
            # this comment.
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.dropout_p if self.training else 0.0)
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

            # Causal: position i may attend to positions <= i only. Built here
            # rather than cached as a buffer so a change of sequence length can
            # never silently reuse a stale mask of the wrong size.
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(causal, float("-inf"))

            if pad_mask is not None:
                # (B, T) -> (B, 1, 1, T): hides padded KEYS from every query.
                scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))

            weights = self.attn_dropout(F.softmax(scores, dim=-1))
            out = weights @ v                               # (B, heads, T, head_dim)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(out))


class FeedForward(nn.Module):
    """Position-wise feed-forward: d_model -> d_ff -> d_model, with a
    non-linearity between and dropout after."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class DecoderBlock(nn.Module):
    """One block: attention and feed-forward, each wrapped in a residual
    connection and a layer norm.

    Pre-norm (norm, then sublayer, then add), not post-norm. Pre-norm leaves
    the residual path an unobstructed identity from input to output, so the
    gradient reaches the early layers without passing through a LayerNorm at
    every step; post-norm needs warmup to train stably at this depth. This is
    also what nanoGPT and every current implementation do.
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, fast=True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout, fast=fast)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x, pad_mask=None):
        x = x + self.attn(self.ln1(x), pad_mask)
        x = x + self.ff(self.ln2(x))
        return x


class SeqGuardTransformer(nn.Module):
    """Small GPT-style decoder over protein sequences."""

    arch = "transformer"

    def __init__(self, vocab_size, n_out, d_model=256, n_layers=6, n_heads=8,
                 d_ff=1024, max_len=502, dropout=0.1, pad_id=0, fast=True):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_out = n_out
        self.pad_id = pad_id
        self.max_len = max_len
        self.fast = fast

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        # Learned positions, not sinusoidal: simpler, and at a 502 cap there
        # is no length extrapolation to buy. The filter caps sequences at 500
        # residues, plus BOS and EOS, so 502 is the minimum workable value.
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            DecoderBlock(d_model, n_heads, d_ff, dropout, fast=fast)
            for _ in range(n_layers)
        )
        self.ln_f = nn.LayerNorm(d_model)
        # 21 outputs, not vocab_size. No weight tying with tok_emb: the two
        # spaces are different sizes, so the shapes do not even line up.
        self.head = nn.Linear(d_model, n_out)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        """Normal(0, 0.02), as in GPT-2. Biases zeroed."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x):
        """x: (batch, seq) of token ids -> (batch, seq, n_out) logits."""
        B, T = x.shape
        if T > self.max_len:
            raise ValueError(
                f"sequence length {T} exceeds max_len {self.max_len}; the "
                f"positional embedding has no row for position {T - 1}")

        pos = torch.arange(T, device=x.device)
        h = self.drop(self.tok_emb(x) + self.pos_emb(pos)[None, :, :])

        # Derived here rather than passed in, so no caller can forget it.
        pad_mask = x.eq(self.pad_id)
        if self.fast and bool(pad_mask.any()):
            # The fast path relies on padding being trailing only (see
            # CausalSelfAttention.forward). Checked once per batch, not once
            # per layer: O(B*T) against attention's O(B*T^2), so it is free.
            # If someone ever left-pads, this fails loudly here instead of
            # training a model that quietly attends to padding.
            interior = pad_mask[:, :-1].int() > pad_mask[:, 1:].int()
            if bool(interior.any()):
                raise ValueError(
                    "padding is not trailing: the fast attention path assumes "
                    "every PAD sits after every real token. Build the model "
                    "with fast=False, or fix the batching.")
        for block in self.blocks:
            h = block(h, pad_mask)
        return self.head(self.ln_f(h))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def config(self):
        """The arguments needed to rebuild this model, for the checkpoint."""
        return {
            "arch": self.arch,
            "vocab_size": self.vocab_size,
            "n_out": self.n_out,
            "d_model": self.tok_emb.embedding_dim,
            "n_layers": len(self.blocks),
            "n_heads": self.blocks[0].attn.n_heads,
            "d_ff": self.blocks[0].ff.net[0].out_features,
            "max_len": self.max_len,
            "pad_id": self.pad_id,
        }


# --- tests you should be able to pass --------------------------------------

def test_shapes(model, vocab_size, device="cpu"):
    # Ids 4 and up: the residues. Drawing from 0 would scatter PAD through the
    # middle of the rows, which real batches never do - `data.collate` pads
    # only at the end - and the fast path refuses on purpose.
    x = torch.randint(4, vocab_size, (4, 37), device=device)
    out = model(x)
    assert out.shape[:2] == (4, 37), f"expected (4, 37, n_out), got {tuple(out.shape)}"
    assert out.shape[2] == model.n_out, f"output width should be {model.n_out}"
    print(f"  shapes ok: {tuple(out.shape)}")


def test_causality(model, vocab_size, device="cpu"):
    """The test that matters.

    Change one token late in the sequence. Every output position BEFORE it
    must be bit-identical. If any earlier position moves, information is
    flowing backwards and the causal mask is wrong.
    """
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
    assert before < 1e-6, (
        f"CAUSALITY VIOLATED: changing position 15 moved earlier outputs by "
        f"{before:.2e}. The model can see the future.")
    assert after > 0, "changing a token changed nothing downstream - check wiring"
    print(f"  causality ok: earlier positions moved {before:.2e}, later {after:.2e}")


def test_padding_invariance(model, tokenizer, device="cpu"):
    """Extra padding must not change the answer.

    The same sequence scored alone and scored inside a padded batch has to
    give the same logits at its real positions. If it does not, the padding
    mask is leaking - and because padding depends on batch composition, the
    symptom would be a loss that changes when you only changed the batch
    size.
    """
    model.eval()
    pad_id = tokenizer.stoi[PAD]
    ids = tokenizer.encode("MKVLATTGWKACDEFH")
    short = torch.tensor([ids], device=device)
    padded = torch.tensor([ids + [pad_id] * 11], device=device)
    with torch.no_grad():
        a = model(short)
        b = model(padded)[:, :len(ids)]
    gap = (a - b).abs().max().item()
    assert gap < 1e-5, (
        f"PADDING LEAK: the same sequence moved by {gap:.2e} when padded. "
        f"The padding mask is not doing its job.")
    print(f"  padding invariance ok: logits moved {gap:.2e}")


def test_no_nan_on_full_pad_row(model, tokenizer, device="cpu"):
    """A heavily padded row must not produce NaN.

    Softmax over a row whose every key is -inf is NaN, and one NaN in the
    forward pass takes the whole batch's gradient with it. Position 0 is
    always BOS and never padded, which is what keeps every query row with at
    least one visible key.
    """
    model.eval()
    pad_id = tokenizer.stoi[PAD]
    ids = tokenizer.encode("MKV")
    x = torch.tensor([ids + [pad_id] * 30], device=device)
    with torch.no_grad():
        out = model(x)
    assert torch.isfinite(out).all(), "NaN or inf in the logits of a padded row"
    print("  no NaN on a mostly-padded row")


def test_fast_matches_reference(tokenizer, device="cpu"):
    """The fast path must compute the same function as the written-out one.

    Same weights, same input, both implementations: the logits have to agree
    to floating-point noise. This is what makes it safe to train with the
    fused kernel and still point at the explicit code in the report - if
    F.scaled_dot_product_attention ever disagreed with the masks written
    above, this fails rather than silently training a different model.
    """
    torch.manual_seed(0)
    ref = SeqGuardTransformer(len(tokenizer), 21, d_model=64, n_heads=4,
                              n_layers=2, d_ff=128, dropout=0.0,
                              pad_id=tokenizer.stoi[PAD], fast=False).to(device)
    fast = SeqGuardTransformer(len(tokenizer), 21, d_model=64, n_heads=4,
                               n_layers=2, d_ff=128, dropout=0.0,
                               pad_id=tokenizer.stoi[PAD], fast=True).to(device)
    fast.load_state_dict(ref.state_dict())
    ref.eval(); fast.eval()

    pad_id = tokenizer.stoi[PAD]
    ids = tokenizer.encode("MKVLATTGWKACDEFHIKLMNPQRS")
    real = 12
    batch = torch.tensor([ids, ids[:real] + [pad_id] * (len(ids) - real)], device=device)
    with torch.no_grad():
        a, b = ref(batch), fast(batch)

    # Row 0 has no padding at all: the two paths must agree everywhere.
    whole = (a[0] - b[0]).abs().max().item()
    assert whole < 1e-5, (
        f"fast attention disagrees with the reference by {whole:.2e} on an "
        f"unpadded row - the fused kernel is not computing the masked "
        f"attention written above")

    # Row 1 is padded. The two paths agree at every REAL position, which is
    # the whole claim: a real query cannot reach a padded key under a causal
    # mask when padding is trailing. They deliberately differ at padded
    # positions - the reference hides pad keys from pad queries, the fast path
    # does not - and those outputs are dropped by IGNORE_INDEX before they can
    # reach the loss. Comparing them there would be comparing two different
    # answers to a question nobody asks.
    used = (a[1, :real] - b[1, :real]).abs().max().item()
    unused = (a[1, real:] - b[1, real:]).abs().max().item()
    assert used < 1e-5, (
        f"fast attention disagrees with the reference by {used:.2e} at REAL "
        f"positions of a padded row - padding is leaking into the answer")
    print(f"  fast path matches the reference: {whole:.2e} unpadded, "
          f"{used:.2e} at real positions")
    print(f"    (differs by {unused:.2e} at padded positions, which are "
          f"dropped by IGNORE_INDEX)")


def test_rejects_leading_padding(tokenizer, device="cpu"):
    """Padding anywhere but the end must be refused, not silently attended to."""
    pad_id = tokenizer.stoi[PAD]
    model = SeqGuardTransformer(len(tokenizer), 21, d_model=64, n_heads=4,
                                n_layers=2, d_ff=128, pad_id=pad_id,
                                fast=True).to(device)
    bad = torch.tensor([[pad_id] * 4 + tokenizer.encode("MKVLA")], device=device)
    try:
        model(bad)
    except ValueError as exc:
        print(f"  leading padding rejected: {str(exc).split(':')[0]}")
        return
    raise AssertionError("leading padding was accepted by the fast path")


def main():
    tok = Tokenizer("residue")
    vocab_to_out, out_to_vocab = build_index_maps(tok)
    n_out = len(out_to_vocab)
    print(f"vocab {len(tok)}, predictable {n_out}: {predictable_tokens(tok)}\n")

    for fast in (False, True):
        label = "fast (fused kernel)" if fast else "reference (written out)"
        print(f"{label}:")
        torch.manual_seed(0)
        model = SeqGuardTransformer(len(tok), n_out, pad_id=tok.stoi[PAD], fast=fast)
        if not fast:
            print(f"  parameters: {model.n_params():,}")
        test_shapes(model, len(tok))
        test_causality(model, len(tok))
        test_padding_invariance(model, tok)
        test_no_nan_on_full_pad_row(model, tok)
        print()

    print("both paths:")
    test_fast_matches_reference(tok)
    test_rejects_leading_padding(tok)
    print("\nall tests passed")


if __name__ == "__main__":
    main()
