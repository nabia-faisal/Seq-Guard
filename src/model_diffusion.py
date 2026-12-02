"""
SeqGuard - generator B, the diffusion denoiser.

Contract
--------
forward(x, t) takes token ids of shape (batch, canvas) and a timestep tensor
of shape (batch,) with t in [0, 1], and returns logits of shape
(batch, canvas, 22). At every position the logits describe what belongs THERE -
not what comes next. Position i may depend on every other position, in both
directions. That is the point.

Three differences from generator A's Transformer, and only three
----------------------------------------------------------------
B is deliberately the same model as `model_transformer.SeqGuardTransformer`
everywhere it can be. The memorisation audit compares A and B, and that
comparison only means something if the differences between them are the ones
under test. Same d_model, n_layers, n_heads, d_ff, max_len, dropout, same
initialisation, same pre-norm blocks, same fused-QKV attention.

  1. No causal mask. Attention is bidirectional, which is what makes this a
     denoiser rather than a language model.

  2. Timestep conditioning. The model has to know how corrupted its input is:
     at t near 1 almost everything is masked and only the marginal statistics
     are available, at t near 0 it has most of the sequence as context. A
     sinusoidal embedding of t through a 2-layer MLP, added to the token and
     position embeddings. AdaLN would be the fancier choice and is not worth
     the parameters at this scale.

  3. A 22-way head (residues + EOS + PAD) and an embedding table one row wider
     than the vocabulary, for the mask state. See `output_space` and
     `diffusion.mask_id`.

The test that matters here is the mirror image of A's
-----------------------------------------------------
A's `test_causality` asserts that a late token cannot change an early output.
B's `test_bidirectionality` asserts the opposite: a late token MUST change an
early output. An accidentally-causal denoiser does not crash and does not
look broken - it trains, the loss falls, and it samples. It has simply become
a worse autoregressive model, and the architectural contrast the entire
project rests on has quietly disappeared. Nothing else in the pipeline would
catch that, so it is checked here on every run.

Why there is no padding mask
----------------------------
There isn't any padding. B trains and samples on a fixed-width canvas where
every row is exactly `canvas` wide, and the PAD tokens in the tail are
*content* - positions the model is asked to label PAD, not positions to be
hidden. Masking them in attention would remove the only evidence of where the
sequence ended. So attention runs over the whole canvas with no mask at all,
which is also the fastest path through F.scaled_dot_product_attention.

Acknowledgement
---------------
The block structure follows Karpathy's nanoGPT (MIT), as generator A's does,
with the causal mask removed. The timestep embedding is the standard
sinusoidal conditioning from Ho et al.'s DDPM, and the absorbing-state process
it conditions follows D3PM (Austin et al.) and the masked diffusion language
models that came after it.

Run this file directly for shape, bidirectionality, conditioning and
parameter-count tests:
    python src/model_diffusion.py
"""

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer import Tokenizer, PAD
from output_space import predictable_tokens_b, build_index_maps_b

# Generator A's Transformer, read back out of its checkpoint by Person 1. B is
# matched to this, and the self-test fails if it drifts: a memorisation
# comparison between models of different capacity is not a comparison of
# architectures, and the confound is unfixable once B is trained.
A_TRANSFORMER_PARAMS = 4_879_125


def timestep_embedding(t, dim, max_period=10_000):
    """Sinusoidal embedding of continuous t in [0, 1]. Shape (batch, dim).

    The usual DDPM embedding, with t scaled by 1000 first. t lives in [0, 1]
    here rather than in integer steps, and without the scaling the whole input
    range would sit inside the first fraction of a period of even the fastest
    frequency - every t would embed to almost the same vector and the model
    would be blind to its own noise level.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.float()[:, None] * 1000.0 * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class BidirectionalSelfAttention(nn.Module):
    """Multi-head self-attention with no mask of any kind.

    Identical to `model_transformer.CausalSelfAttention` except that nothing
    is hidden: no causal mask, no padding mask. See the module docstring for
    why there is no padding to mask.

    Two implementations, one meaning, as in generator A. `fast=True` calls
    F.scaled_dot_product_attention, which dispatches to a fused kernel and
    never materialises the (batch, heads, T, T) score matrix - at T=502 that
    matrix is ~129 MB per layer at batch 16, which is the difference between
    fitting in 6 GB of VRAM and not. `fast=False` writes every step out and is
    the reference; `test_fast_matches_reference` asserts the two agree, so the
    speed does not come at the cost of a path nobody can check.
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

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        """x: (batch, seq, d_model) -> (batch, seq, d_model)"""
        B, T, C = x.shape

        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.fast:
            # is_causal=False is the whole difference from generator A. Spelled
            # out rather than left to the default, because the default flipping
            # would turn B into an autoregressive model without any error.
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, is_causal=False,
                dropout_p=self.dropout_p if self.training else 0.0)
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            weights = self.attn_dropout(F.softmax(scores, dim=-1))
            out = weights @ v

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(out))


class FeedForward(nn.Module):
    """Position-wise feed-forward: d_model -> d_ff -> d_model."""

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


class DenoiserBlock(nn.Module):
    """One pre-norm block: bidirectional attention, then feed-forward.

    Pre-norm for the same reason generator A uses it: the residual path stays
    an unobstructed identity, so the gradient reaches the early layers without
    passing through a LayerNorm at every step.
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, fast=True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = BidirectionalSelfAttention(d_model, n_heads, dropout, fast=fast)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class SeqGuardDiffusion(nn.Module):
    """Small bidirectional Transformer denoiser over a fixed protein canvas.

    `vocab_size` is the full embedding width including the mask row, i.e.
    len(tokenizer) + 1. `generators.build_generator` works that out from the
    tokeniser so no caller has to remember the +1.
    """

    arch = "diffusion"

    def __init__(self, vocab_size, n_out, d_model=256, n_layers=6, n_heads=8,
                 d_ff=1024, max_len=502, dropout=0.1, pad_id=0, d_t=128,
                 fast=True):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_out = n_out
        self.pad_id = pad_id
        self.max_len = max_len
        self.d_t = d_t
        self.fast = fast

        # One row wider than the frozen vocabulary: the last row is the mask
        # state. It is an input the model reads and never an output it
        # predicts, which is why n_out is 22 and not 23.
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)

        # Timestep conditioning. The bottleneck at d_t=128 rather than d_model
        # is a capacity decision, not an architectural one: at d_t=256 this MLP
        # is 131,584 parameters and pushes B 2.7% above A, at 128 it is 65,920
        # and B lands 1.4% above. Matching A's count is worth more than the
        # extra width, because an unmatched count confounds the whole audit.
        self.t_mlp = nn.Sequential(
            nn.Linear(d_model, d_t),
            nn.SiLU(),
            nn.Linear(d_t, d_model),
        )

        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            DenoiserBlock(d_model, n_heads, d_ff, dropout, fast=fast)
            for _ in range(n_layers)
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_out)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        """Normal(0, 0.02), as in GPT-2 and as in generator A. Biases zeroed."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x, t):
        """x: (batch, seq) ids incl. the mask state, t: (batch,) in [0, 1].

        Returns (batch, seq, n_out) logits describing what belongs at each
        position.
        """
        B, T = x.shape
        if T > self.max_len:
            raise ValueError(
                f"canvas width {T} exceeds max_len {self.max_len}; the "
                f"positional embedding has no row for position {T - 1}")
        if t.shape != (B,):
            raise ValueError(
                f"t must be one value per sequence, shape ({B},), got {tuple(t.shape)}")
        if int(x.max()) >= self.vocab_size:
            raise ValueError(
                f"token id {int(x.max())} is outside the embedding table "
                f"({self.vocab_size} rows) - the mask state and the table "
                f"width disagree")

        pos = torch.arange(T, device=x.device)
        d_model = self.tok_emb.embedding_dim
        # Broadcast over positions: the timestep is a property of the whole
        # canvas, not of any one position.
        t_emb = self.t_mlp(timestep_embedding(t, d_model))[:, None, :]
        h = self.drop(self.tok_emb(x) + self.pos_emb(pos)[None, :, :] + t_emb)

        for block in self.blocks:
            h = block(h)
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
            "d_t": self.d_t,
        }


# --- tests you should be able to pass --------------------------------------

def _t(batch, value=0.5, device="cpu"):
    return torch.full((batch,), value, device=device)


def test_shapes(model, vocab_size, device="cpu"):
    x = torch.randint(0, vocab_size, (4, 37), device=device)
    out = model(x, _t(4, device=device))
    assert out.shape[:2] == (4, 37), f"expected (4, 37, n_out), got {tuple(out.shape)}"
    assert out.shape[2] == model.n_out, f"output width should be {model.n_out}"
    print(f"  shapes ok: {tuple(out.shape)}")

    # The mask row must be addressable: it is the last row of the table and
    # the only id the denoiser ever sees at t=1.
    allmask = torch.full((2, 16), vocab_size - 1, dtype=torch.long, device=device)
    assert torch.isfinite(model(allmask, _t(2, 1.0, device))).all(), \
        "an entirely masked canvas produced non-finite logits"
    print("  an all-MASK canvas gives finite logits")

    # And an id past the end must fail loudly rather than index-error deep in
    # the embedding call.
    try:
        model(torch.full((1, 4), vocab_size, dtype=torch.long, device=device), _t(1, device=device))
    except ValueError:
        print("  an out-of-range token id is refused")
    else:
        raise AssertionError("an id past the embedding table was accepted")


def test_bidirectionality(model, vocab_size, device="cpu"):
    """The test that matters. The mirror image of A's `test_causality`.

    Change one token late in the canvas. Output positions BEFORE it must
    MOVE. If they do not, information is not flowing backwards, the model is
    accidentally causal, and the architectural contrast between A and B has
    silently disappeared - while everything still trains and samples.
    """
    model.eval()
    torch.manual_seed(0)
    x = torch.randint(0, vocab_size, (1, 20), device=device)
    t = _t(1, device=device)
    with torch.no_grad():
        a = model(x, t)
        x2 = x.clone()
        x2[0, 15] = (x2[0, 15] + 1) % vocab_size
        b = model(x2, t)

    before = (a[0, :15] - b[0, :15]).abs().max().item()
    at = (a[0, 15] - b[0, 15]).abs().max().item()
    assert before > 1e-6, (
        f"NOT BIDIRECTIONAL: changing position 15 moved earlier outputs by only "
        f"{before:.2e}. The denoiser cannot see the future, so it is an "
        f"autoregressive model wearing a diffusion loss, and the A-vs-B "
        f"architectural contrast does not exist.")
    assert at > 1e-6, "changing a token did not change its own position - check wiring"
    print(f"  bidirectionality ok: earlier positions moved {before:.2e}")

    # Position 0 specifically: the hardest case, with no left context at all.
    first = (a[0, 0] - b[0, 0]).abs().max().item()
    assert first > 1e-6, (
        f"position 0 moved by only {first:.2e} when position 15 changed - the "
        f"first position is not reading the rest of the canvas")
    print(f"  position 0 reads position 15: moved {first:.2e}")


def test_timestep_conditioning(model, vocab_size, device="cpu"):
    """Different t on the same input must give different logits.

    If it does not, the timestep embedding is not reaching the blocks and the
    model is a plain masked language model. It would still train and still
    sample - worse, and for a reason nothing else would surface.
    """
    model.eval()
    torch.manual_seed(0)
    x = torch.randint(0, vocab_size, (1, 24), device=device)
    with torch.no_grad():
        lo = model(x, _t(1, 0.05, device))
        hi = model(x, _t(1, 0.95, device))
    gap = (lo - hi).abs().max().item()
    assert gap > 1e-6, (
        f"t=0.05 and t=0.95 gave logits differing by {gap:.2e} - the timestep "
        f"is not conditioning the model")
    print(f"  timestep conditioning ok: t=0.05 vs t=0.95 moved logits {gap:.2e}")

    # Per-sequence t: two rows of one batch with different t must differ, or
    # the embedding is being broadcast from a single value.
    xx = x.repeat(2, 1)
    tt = torch.tensor([0.05, 0.95], device=device)
    with torch.no_grad():
        out = model(xx, tt)
    row_gap = (out[0] - out[1]).abs().max().item()
    assert row_gap > 1e-6, "rows of one batch with different t gave identical logits"
    print(f"  t is per-sequence, not per-batch: rows differ by {row_gap:.2e}")

    # The embedding itself must separate neighbouring t, which is what the
    # x1000 scaling is for.
    e = timestep_embedding(torch.tensor([0.10, 0.11]), 256)
    assert (e[0] - e[1]).abs().max().item() > 1e-3, \
        "t=0.10 and t=0.11 embed almost identically - the frequency scaling is wrong"
    print("  neighbouring t values embed distinguishably")


def test_no_pad_special_casing(model, vocab_size, tokenizer, device="cpu"):
    """PAD is content for B, so it must change the answer like any other token.

    If PAD were masked out of attention, the tail of the canvas would be
    invisible and the model could not learn where the sequence ended.
    """
    model.eval()
    pad_id = tokenizer.stoi[PAD]
    torch.manual_seed(0)
    x = torch.randint(4, len(tokenizer), (1, 20), device=device)
    x2 = x.clone()
    x2[0, 18] = pad_id
    with torch.no_grad():
        gap = (model(x, _t(1, device=device)) - model(x2, _t(1, device=device))).abs().max().item()
    assert gap > 1e-6, (
        "writing PAD into the canvas changed nothing - PAD is being hidden "
        "from attention, so B cannot learn where sequences end")
    print(f"  PAD is attended to as content: logits moved {gap:.2e}")


def test_fast_matches_reference(tokenizer, device="cpu"):
    """The fused kernel must compute the same function as the written-out one."""
    vocab = len(tokenizer) + 1
    torch.manual_seed(0)
    ref = SeqGuardDiffusion(vocab, 22, d_model=64, n_heads=4, n_layers=2,
                            d_ff=128, dropout=0.0, pad_id=tokenizer.stoi[PAD],
                            d_t=32, fast=False).to(device)
    fast = SeqGuardDiffusion(vocab, 22, d_model=64, n_heads=4, n_layers=2,
                             d_ff=128, dropout=0.0, pad_id=tokenizer.stoi[PAD],
                             d_t=32, fast=True).to(device)
    fast.load_state_dict(ref.state_dict())
    ref.eval(); fast.eval()

    x = torch.randint(0, vocab, (2, 25), device=device)
    t = torch.tensor([0.2, 0.8], device=device)
    with torch.no_grad():
        gap = (ref(x, t) - fast(x, t)).abs().max().item()
    assert gap < 1e-5, (
        f"fast attention disagrees with the reference by {gap:.2e} - the fused "
        f"kernel is not computing the unmasked attention written above")
    print(f"  fast path matches the reference: {gap:.2e}")


def test_param_match(model):
    """B's capacity must match A's Transformer, or the audit is confounded."""
    n = model.n_params()
    delta = (n - A_TRANSFORMER_PARAMS) / A_TRANSFORMER_PARAMS
    assert abs(delta) < 0.05, (
        f"B has {n:,} parameters against A's {A_TRANSFORMER_PARAMS:,} "
        f"({delta:+.1%}) - outside the 5% gate. A memorisation comparison "
        f"between models of different capacity is not a comparison of "
        f"architectures, and this cannot be fixed after training.")
    print(f"  parameters: {n:,} vs A's {A_TRANSFORMER_PARAMS:,} ({delta:+.2%})")


def test_config_roundtrip(tokenizer):
    """config() must be enough to rebuild the same model."""
    vocab = len(tokenizer) + 1
    torch.manual_seed(0)
    model = SeqGuardDiffusion(vocab, 22, pad_id=tokenizer.stoi[PAD])
    cfg = dict(model.config())
    assert cfg["arch"] == "diffusion"
    assert cfg["vocab_size"] == vocab == len(tokenizer) + 1, \
        "the embedding table must be one row wider than the vocabulary"
    assert cfg["n_out"] == 22
    cfg.pop("arch")
    rebuilt = SeqGuardDiffusion(**cfg)
    assert rebuilt.n_params() == model.n_params(), "config() does not rebuild the same shape"
    rebuilt.load_state_dict(model.state_dict())
    print(f"  config() round-trips: {cfg['vocab_size']} rows, {cfg['n_out']}-way head, "
          f"d_t={cfg['d_t']}")


def main():
    tok = Tokenizer("residue")
    _, out_to_vocab_b = build_index_maps_b(tok)
    n_out = len(out_to_vocab_b)
    vocab = len(tok) + 1
    print(f"vocab {len(tok)} + 1 mask row = {vocab}, predictable {n_out}: "
          f"{predictable_tokens_b(tok)}\n")

    assert n_out == 22, f"B's head must be 22-way, got {n_out}"

    for fast in (False, True):
        label = "fast (fused kernel)" if fast else "reference (written out)"
        print(f"{label}:")
        torch.manual_seed(0)
        model = SeqGuardDiffusion(vocab, n_out, pad_id=tok.stoi[PAD], fast=fast)
        if not fast:
            test_param_match(model)
        test_shapes(model, vocab)
        test_bidirectionality(model, vocab)
        test_timestep_conditioning(model, vocab)
        test_no_pad_special_casing(model, vocab, tok)
        print()

    print("both paths:")
    test_fast_matches_reference(tok)
    test_config_roundtrip(tok)
    print("\nall tests passed")


if __name__ == "__main__":
    main()
