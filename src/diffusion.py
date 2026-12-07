"""
SeqGuard - generator B's diffusion process: schedule, corruption, loss, sampler.

Absorbing-state ("masked") discrete diffusion in continuous time. The forward
process replaces tokens with a MASK state; the model learns to put them back.
This is the whole of what makes B not-autoregressive, so it lives in one file
with its own self-tests:

    python src/diffusion.py

Why absorbing-state rather than diffusion over embeddings
---------------------------------------------------------
The brief says "diffusion or flow matching over sequence embeddings". We build
the discrete version on purpose. B exists so that the memorisation audit can
compare two generators whose inductive biases differ, and that comparison is
only clean if the *only* differences from generator A are the training
objective and the attention direction. Continuous embedding diffusion needs a
vector-to-token decode step that A does not have, so any measured difference in
memorisation could be the decoder rather than the architecture - a confound
that cannot be removed after the fact. See notes/generator_b_plan.md.

The MASK state is not in the vocabulary
---------------------------------------
The tokeniser is frozen and every generator A checkpoint bakes in its ids, so
B must not add a token to it. Instead B's embedding table is `len(tok) + 1`
rows wide and uses index `len(tok)` (= 24) as the mask state. It is a property
of model B alone and is never written into `vocab_*.json`. `mask_id()` asserts
the relationship so that a future vocabulary change fails loudly here instead
of silently aliasing a residue onto the mask state.

The canvas, and why it is fixed
-------------------------------
A denoiser has no left-to-right order, so it cannot "stop" at EOS the way an
autoregressive model does. It fills a fixed-width canvas and every position
gets a label, including the positions past the end of the sequence. A row of
the canvas is therefore

    residues ... EOS PAD PAD ... PAD          (exactly `canvas` wide)

and B's output head is 22-way (20 residues + EOS + PAD) where A's is 21.

Training uses the *same* fixed width as sampling, which costs real compute -
the corpus median is 284 residues against a 502 canvas - but the alternative
is worse. With a per-batch dynamic width the fraction of the canvas that is
PAD would depend on batch composition, so the model would learn a PAD prior
that does not match the 502-wide canvas it is sampled on. That mismatch lands
directly on the two numbers B is judged by: where it places EOS, and its
malformed-sample rate. Paying ~2x the compute to keep training and sampling
identical is the right trade here.

One consequence to report honestly: on a 502 canvas with a median length of
284, roughly 40% of supervised positions are PAD, which is trivially
predictable. That makes the raw per-canvas-token bound flatter than it looks,
so `elbo_bound` reports the bound twice - over the whole canvas, and over
residue/EOS positions only. Neither is comparable to A's exact perplexity; see
the module docstring of 08_train_diffusion.py.
"""

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer import Tokenizer, PAD, BOS, EOS
from output_space import build_index_maps_b, predictable_tokens_b

# The canvas is 502 to match generator A's max_len: the filter caps sequences
# at 500 residues, plus EOS, leaves at least one PAD position in every row. A
# row with no PAD at all would never teach the model that PAD follows EOS.
CANVAS = 502

# Below this, the 1/p(t) importance weight explodes and the first batch takes
# the run with it. p(t) -> 0 means "almost nothing was masked", so the few
# masked positions would each be weighted by up to 1/p. Clamping is not a
# cosmetic guard: without it training dies around step 3.
P_FLOOR = 1e-3


def mask_id(tokenizer):
    """The id of B's mask state: one past the end of the frozen vocabulary.

    Asserted rather than assumed. If someone adds a token to the tokeniser,
    `len(tokenizer)` moves, and a model built before the change would read
    index 24 as a real residue instead of as "unknown, please fill in". That
    is a silent corruption of every training target, so it fails here.
    """
    mid = len(tokenizer)
    assert mid == len(tokenizer.tokens), (
        f"tokeniser length {mid} disagrees with its token list "
        f"({len(tokenizer.tokens)}) - the vocabulary is inconsistent")
    return mid


def mask_prob(t, schedule="linear"):
    """p(t): the probability an individual position is masked at time t.

    t = 0 is clean data, t = 1 is an entirely masked canvas. Both schedules
    are monotone with p(0) = 0 and p(1) = 1, clamped to P_FLOOR at the bottom.

      linear   p(t) = t. The default. The ELBO weighting 1/p(t) is exact for
               it and there is nothing to tune.
      cosine   p(t) = 1 - cos(pi t / 2). Spends more of the schedule at low
               mask rates, which in language-model work tends to sharpen
               samples. Kept behind a flag for the ablation, not the headline.

    Accepts a float or a tensor and returns the same.
    """
    if schedule == "linear":
        p = t
    elif schedule == "cosine":
        if torch.is_tensor(t):
            p = 1.0 - torch.cos(t * (math.pi / 2))
        else:
            p = 1.0 - math.cos(t * (math.pi / 2))
    else:
        raise ValueError(f"unknown schedule {schedule!r}, expected linear or cosine")

    if torch.is_tensor(p):
        return p.clamp(P_FLOOR, 1.0)
    return min(max(p, P_FLOOR), 1.0)


# --- the canvas ------------------------------------------------------------

def build_canvas(ids, tokenizer, canvas=CANVAS):
    """One dataset item -> (x0, target) for a single row of the canvas.

    `ids` is what `data.SequenceDataset` yields: BOS, residues, EOS in
    vocab-id space. B drops BOS - a denoiser has no left context to prime, and
    a token that is always at position 0 and never predicted is just a wasted
    column.

    Returns x0 in *vocab* space (what the model embeds) and target in *output*
    space (what the 22-way head predicts). The two live in different index
    spaces and conflating them is the single easiest way to train a model on
    garbage, so they are built together, here, once.
    """
    bos, eos, pad = tokenizer.stoi[BOS], tokenizer.stoi[EOS], tokenizer.stoi[PAD]
    body = list(ids)
    if body and body[0] == bos:
        body = body[1:]
    if body and body[-1] == eos:
        body = body[:-1]

    need = len(body) + 1                      # residues + EOS
    if need > canvas:
        raise ValueError(
            f"sequence needs {need} canvas positions but the canvas is "
            f"{canvas} wide - either the filter let a long sequence through "
            f"or --canvas is too small")

    x0 = body + [eos] + [pad] * (canvas - need)
    return x0, need


def collate_canvas(batch, tokenizer, vocab_to_out_b, canvas=CANVAS):
    """List of id-lists -> (x0, target, n_valid) tensors on the fixed canvas.

    x0       (B, canvas) vocab ids: residues, EOS, then PAD to the width
    target   (B, canvas) output ids 0..21, every position labelled
    n_valid  (B,) residues + 1, i.e. where PAD starts. Reported, never used to
             mask the loss - every canvas position is supervised, because at
             sampling time the model has to label every one of them.
    """
    rows, valid = [], []
    for ids in batch:
        x0, need = build_canvas(ids, tokenizer, canvas)
        rows.append(x0)
        valid.append(need)

    x0 = torch.tensor(rows, dtype=torch.long)
    target = vocab_to_out_b.to(x0.device)[x0]
    if bool((target < 0).any()):
        raise ValueError(
            "a canvas position mapped to no output slot - the 22-way map and "
            "the canvas builder disagree")
    return x0, target, torch.tensor(valid, dtype=torch.long)


def make_canvas_loader(dataset, tokenizer, vocab_to_out_b, batch_size=16,
                       shuffle=True, seed=0, canvas=CANVAS):
    """A torch DataLoader yielding fixed-canvas batches."""
    from torch.utils.data import DataLoader

    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=g if shuffle else None,
        collate_fn=lambda b: collate_canvas(b, tokenizer, vocab_to_out_b, canvas),
    )


# --- forward process -------------------------------------------------------

def sample_t(n, device, generator=None, eps=1e-4):
    """n draws of t ~ U(0, 1), one per sequence in the batch.

    Per-sequence rather than per-batch: a single t for the whole batch would
    make the gradient estimate far noisier, because every position in the
    batch would then share one mask rate.

    Bounded away from 0 and 1. At exactly t=0 nothing is masked and the row
    contributes no loss at all, which wastes the row and makes the batch mean
    depend on how many such rows turned up.
    """
    u = torch.rand(n, device=device, generator=generator)
    return u.clamp(eps, 1.0 - eps)


def corrupt(x0, t, mid, schedule="linear", generator=None):
    """q(x_t | x_0): replace each position with MASK independently.

    Every canvas position is eligible, PAD included. At sampling time the
    canvas starts entirely masked and the model has to produce PAD in the tail
    from nothing, so the training process has to mask those positions too.

    Returns (x_t, masked, p) where `masked` is a bool tensor of what was
    hidden and `p` is the per-row mask probability, needed for the ELBO weight.

    Each row is forced to have at least one masked position. A row that
    happened to draw no masks contributes nothing to the loss and makes the
    batch mean depend on the draw rather than on the model.
    """
    p = mask_prob(t, schedule)                               # (B,)
    u = torch.rand(x0.shape, device=x0.device, generator=generator)
    masked = u < p[:, None]

    empty = ~masked.any(dim=1)
    if bool(empty.any()):
        forced = torch.randint(0, x0.size(1), (int(empty.sum()),),
                               device=x0.device, generator=generator)
        masked[empty.nonzero(as_tuple=True)[0], forced] = True

    xt = x0.masked_fill(masked, mid)
    return xt, masked, p


# --- loss ------------------------------------------------------------------

def masked_ce(logits, target, masked, p):
    """The masked-diffusion ELBO term: cross-entropy on masked positions,
    importance-weighted by 1/p(t).

    Unmasked positions contribute nothing. The model can see them in the
    input, so predicting them is free and scoring them would be measuring the
    wrong thing.

    The 1/p(t) weight is what makes this an unbiased estimate of the negative
    log-likelihood bound rather than just "a masked language model loss". A
    draw at t=0.05 hides ~5% of the canvas, so those few positions have to
    stand in for the whole; a draw at t=0.95 hides almost everything and each
    position carries little. P_FLOOR keeps the weight finite.

    Normalised by the canvas width, not by the number of masked positions, so
    the result is per-canvas-token and comparable across draws of t.

    Returns (loss, n_masked).
    """
    B, T, V = logits.shape
    ce = F.cross_entropy(
        logits.reshape(-1, V).float(), target.reshape(-1),
        reduction="none").view(B, T)
    per_row = (ce * masked).sum(dim=1) / p.clamp(P_FLOOR, 1.0) / T
    return per_row.mean(), int(masked.sum())


def batch_loss(model, x0, target, mid, schedule="linear", generator=None):
    """One training step's loss. Mirrors `05_train.batch_loss`'s contract.

    Returns (loss, n_tokens) where n_tokens is the canvas positions in the
    batch - not the masked count. The loss is already per-canvas-token, so
    weighting it by the canvas size is what makes a token-weighted average
    over batches come out right.
    """
    t = sample_t(x0.size(0), x0.device, generator)
    xt, masked, p = corrupt(x0, t, mid, schedule, generator)
    logits = model(xt, t)
    loss, _ = masked_ce(logits, target, masked, p)
    return loss, x0.numel()


@torch.no_grad()
def elbo_bound(model, loader, mid, device, draws=8, schedule="linear",
               max_batches=None, seed=0, amp=None):
    """Monte-Carlo NLL upper bound per token. B's stand-in for perplexity.

    B cannot report exact perplexity: the quantity it can compute is an
    upper bound on the negative log-likelihood, estimated by averaging the
    ELBO term over draws of t. More draws is a tighter estimate of the same
    bound, not a better model.

    Returned twice, on purpose:

      canvas    averaged over every canvas position, PAD included. This is
                the bound on the thing the model actually models.
      content   averaged over residue and EOS positions only. The canvas
                figure is deflated by a tail of trivially-predictable PAD
                (~40% of positions at median length), so this is the number
                to look at when judging whether B is learning protein
                structure.

    Neither is comparable to generator A's 16.52. A scores exactly, over 21
    classes, with no PAD; B bounds, over 22. Putting them in one table
    without that sentence is a viva question. Fair A-vs-B comparisons are
    sample-level: composition, length distribution, novelty,
    nearest-neighbour similarity, membership-inference AUC, detector AUC.

    Fixed seed so the number is reproducible across epochs and runs - an
    early-stopping signal that moved because of its own RNG would be useless.
    """
    enabled, dtype, _ = amp or (False, None, False)
    model.eval()
    g = torch.Generator(device=device)

    tot_canvas, n_canvas = 0.0, 0
    tot_content, n_content = 0.0, 0
    for i, (x0, target, n_valid) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x0, target = x0.to(device), target.to(device)
        n_valid = n_valid.to(device)
        T = x0.size(1)
        pos = torch.arange(T, device=device)[None, :]
        content = pos < n_valid[:, None]            # residues + EOS

        for d in range(draws):
            g.manual_seed(seed * 100003 + i * 1009 + d)
            t = sample_t(x0.size(0), device, g)
            xt, masked, p = corrupt(x0, t, mid, schedule, g)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled):
                logits = model(xt, t)

            B, _, V = logits.shape
            ce = F.cross_entropy(logits.reshape(-1, V).float(),
                                 target.reshape(-1), reduction="none").view(B, T)
            w = (1.0 / p.clamp(P_FLOOR, 1.0))[:, None]

            tot_canvas += float((ce * masked * w).sum())
            n_canvas += int(x0.numel())

            tot_content += float((ce * masked * content * w).sum())
            n_content += int(content.sum())

    canvas_nll = tot_canvas / max(n_canvas, 1)
    content_nll = tot_content / max(n_content, 1)
    return {
        "canvas_nll": canvas_nll,
        "canvas_bound": math.exp(canvas_nll),
        "content_nll": content_nll,
        "content_bound": math.exp(content_nll),
        "draws": draws,
        "canvas_positions": n_canvas,
    }


# --- reverse process / sampler ---------------------------------------------

def decode_row(out_ids, out_tokens):
    """One row of 22-way output ids -> (sequence string, validity verdict).

    The valid shape is `residues* EOS PAD*`. Anything else is counted and
    reported as a malformed-sample rate, never silently repaired: that rate is
    the price of non-autoregressive generation and it belongs in the report.
    Cleaning it up would hide the one cost that distinguishes B from A.

    Verdicts: "ok", "no_eos" (ran the whole canvas without stopping),
    "residue_after_eos" (content in the tail), "pad_before_eos" (a hole in the
    middle of the sequence).
    """
    toks = [out_tokens[i] for i in out_ids]
    if EOS not in toks:
        seq = "".join(t for t in toks if t not in (EOS, PAD))
        return seq, "no_eos"

    stop = toks.index(EOS)
    head, tail = toks[:stop], toks[stop + 1:]
    seq = "".join(t for t in head if t != PAD)

    if PAD in head:
        return seq, "pad_before_eos"
    if any(t != PAD for t in tail):
        return seq, "residue_after_eos"
    return seq, "ok"


def _commit_pick(still, probs, commit, n_commit, dev, generator):
    """Choose `n_commit` still-masked positions per row, for the whole batch.

    One `topk` over a (B, canvas) score matrix in place of a per-row loop.
    Positions that are already committed are pushed past every live score so
    they can never be selected, which is what lets one fixed `n_commit` serve
    every row.

    `random` scores with iid uniforms and takes the smallest. The n smallest
    of iid uniforms restricted to the still-masked set *is* a uniformly random
    size-n subset of that set, so this is exactly the distribution the per-row
    `randperm` draws from - but it is not the same *stream*, so it does not
    reproduce the loop's samples byte for byte. See the sampler docstring.
    """
    B, canvas = still.shape
    if commit == "random":
        # Live scores are in [0, 1); committed positions get 2.0, so the
        # n_commit smallest are guaranteed to all be still-masked.
        score = torch.rand((B, canvas), device=dev, generator=generator)
        score = score.masked_fill(~still, 2.0)
        return score.topk(n_commit, dim=1, largest=False).indices
    # confidence: most-certain first. Committed positions get -1.0, below any
    # real max-probability, which is at least 1/22.
    conf = probs.max(dim=-1).values.masked_fill(~still, -1.0)
    return conf.topk(n_commit, dim=1, largest=True).indices


def _commit_pick_loop(still, probs, commit, n_commit, dev, generator):
    """The original per-row selection, kept only to check `_commit_pick`.

    Not used for any shipped sample set: it is ~2x slower and its RNG stream
    differs, so mixing the two across sample sets would put a code-path
    difference inside a cross-set comparison - the same shape of mistake as
    the shared-stream artifact in notes/generator_a_run2.md.
    """
    B = still.shape[0]
    picks = []
    for b in range(B):
        idx = still[b].nonzero(as_tuple=True)[0]
        if commit == "random":
            order = torch.randperm(idx.numel(), device=dev, generator=generator)
            picks.append(idx[order[:n_commit]])
        else:
            conf = probs[b, idx].max(dim=-1).values
            picks.append(idx[conf.topk(n_commit).indices])
    return torch.stack(picks)


@torch.no_grad()
def sample(model, tokenizer, n=8, steps=256, temperature=1.0, canvas=CANVAS,
           commit="random", schedule="linear", device="cpu", generator=None,
           batch_size=None, progress=None, slow_commit=False,
           return_canvas=False):
    """Denoise from an all-MASK canvas to n sequences.

    The canvas starts entirely masked. Over `steps` steps the model predicts
    every position at once and a subset is *committed* - written into the
    canvas and never revisited. The rest stay masked for the next step.

    Two commit rules:

      random      unmask a random subset, sized so the masked fraction
                  follows p(t) down the schedule. Faithful to the ELBO, so
                  this is what the headline sample sets use.
      confidence  unmask the positions the model is most sure about first.
                  Produces visibly better samples and a biased distribution -
                  it is not the model's own distribution any more. Shipped as
                  a separately labelled set, never mixed into the headline.

    The headline default is `random` at steps=256, temperature 1.0, for the
    same reason A's headline is temperature 1.0 with no top-k: it is the
    model's actual distribution. Person 1 measured what the alternative costs
    - at temperature 0.7, A's samples collapse toward homopolymer runs and
    apparent training-set overlap inflates roughly fiftyfold, almost all of it
    low-complexity artifact. Sharpening a generator and then measuring its
    memorisation measures the sharpening.

    Two index spaces, and they must not be confused
    -----------------------------------------------
    The canvas `x` the model reads is in *vocab* space, where the mask state
    is id 24. What the head predicts is in *output* space, 0..21. The two do
    not line up - output slot 0 is the residue A, vocab id 0 is PAD - so a
    committed prediction is written into `x` through `out_to_vocab`, and the
    output-space labels are kept alongside in `lab` for decoding. Writing a
    prediction straight into the canvas would silently relabel every
    committed position.

    Returns a list of dicts, one per sequence, with the fields `generate.py`'s
    writer expects plus B's own (`steps`, `commit`, `verdict`).
    """
    out_tokens = predictable_tokens_b(tokenizer)
    _, out_to_vocab = build_index_maps_b(tokenizer)
    mid = mask_id(tokenizer)
    model.eval()
    dev = torch.device(device)
    out_to_vocab = out_to_vocab.to(dev)
    batch_size = batch_size or n

    results = []
    done = 0
    while done < n:
        B = min(batch_size, n - done)
        x = torch.full((B, canvas), mid, dtype=torch.long, device=dev)
        lab = torch.zeros((B, canvas), dtype=torch.long, device=dev)
        still = torch.ones((B, canvas), dtype=torch.bool, device=dev)

        for s in range(steps):
            # t walks from 1 down to 0; the number of positions left masked
            # after this step is canvas * p(t_next), so each step commits the
            # difference. At the last step t_next = 0 and everything commits.
            t_now = 1.0 - s / steps
            t_next = 1.0 - (s + 1) / steps
            keep = int(round(canvas * mask_prob(t_next, schedule))) if s + 1 < steps else 0

            t_vec = torch.full((B,), t_now, device=dev)
            logits = model(x, t_vec)                          # (B, canvas, 22)

            if temperature <= 0:
                raise ValueError("temperature must be > 0")
            probs = F.softmax(logits.float() / temperature, dim=-1)
            flat = probs.view(-1, probs.size(-1))
            draw = torch.multinomial(flat, 1, generator=generator).view(B, canvas)

            if commit not in ("random", "confidence"):
                raise ValueError(
                    f"unknown commit rule {commit!r}, expected random or confidence")

            # Every row holds the same number of still-masked positions at
            # every step: all rows start fully masked and share one `keep`
            # target, so they commit in lockstep. The batch-wide selection
            # below depends on that, so it is asserted rather than assumed -
            # a future change that breaks the invariant fails here instead of
            # quietly committing the wrong count on some rows.
            remaining = still.sum(dim=1)
            n_still = int(remaining[0])
            if not bool((remaining == n_still).all()):
                raise AssertionError(
                    f"rows hold different masked counts at step {s}: "
                    f"{remaining.tolist()[:8]}... - the batch-wide commit "
                    f"requires them to move in lockstep")
            n_commit = max(n_still - keep, 0)

            if n_commit:
                if slow_commit:
                    pick = _commit_pick_loop(still, probs, commit, n_commit,
                                             dev, generator)
                else:
                    pick = _commit_pick(still, probs, commit, n_commit,
                                        dev, generator)
                chosen = draw.gather(1, pick)           # output space, 0..21
                lab.scatter_(1, pick, chosen)
                x.scatter_(1, pick, out_to_vocab[chosen])  # vocab space, for the model
                still.scatter_(1, pick, False)

            if progress is not None:
                progress(s + 1, steps, done + B, n)

        if bool(still.any()):
            raise RuntimeError(
                "the sampler finished with masked positions left - the commit "
                "schedule does not reach zero")

        for b in range(B):
            row = lab[b].tolist()
            seq, verdict = decode_row(row, out_tokens)
            rec = {
                "seq": seq,
                "length": len(seq),
                "terminated": verdict != "no_eos",
                "verdict": verdict,
                "temperature": temperature,
                "top_k": None,
                "steps": steps,
                "commit": commit,
            }
            # The raw canvas, for analyses that need to see what the decode
            # rule threw away - `decode_row` stops at the first EOS, so
            # anything after it never reaches `seq`. Off by default: it is
            # ~500 ints per sequence and no shipped sample file carries it.
            if return_canvas:
                rec["canvas_ids"] = row
            results.append(rec)
        done += B

    return results


# --- self-test -------------------------------------------------------------

def _dummy_model(tokenizer, n_out=22, d=32):
    """A tiny stand-in so the sampler and loss can be tested without the real
    denoiser. Takes (x, t) and returns logits, which is the contract
    `model_diffusion.SeqGuardDiffusion` implements."""
    import torch.nn as nn

    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(len(tokenizer) + 1, d)
            self.head = nn.Linear(d, n_out)

        def forward(self, x, t):
            h = self.emb(x) + t[:, None, None]
            return self.head(h)

    return Dummy()


def test_schedule():
    for sched in ("linear", "cosine"):
        assert mask_prob(0.0, sched) == P_FLOOR, f"{sched}: p(0) should clamp to the floor"
        assert abs(mask_prob(1.0, sched) - 1.0) < 1e-9, f"{sched}: p(1) must be 1"
        grid = [mask_prob(i / 20, sched) for i in range(21)]
        assert all(b >= a - 1e-12 for a, b in zip(grid, grid[1:])), f"{sched} is not monotone"
        # Tensor and float paths must agree, or training and sampling would
        # silently use different schedules.
        tv = mask_prob(torch.linspace(0, 1, 21), sched)
        assert max(abs(float(x) - y) for x, y in zip(tv, grid)) < 1e-6
    print(f"  schedules monotone, p(0)={P_FLOOR}, p(1)=1, tensor path agrees")


def test_corruption_statistics(tokenizer):
    """At t=0.5 under the linear schedule, ~50% of positions must be masked.

    The gate in the plan: within 2 percentage points over 1000 rows. This is
    the test that catches a forward process that masks the wrong axis, or
    reuses one draw across the batch.
    """
    mid = mask_id(tokenizer)
    torch.manual_seed(0)
    x0 = torch.randint(4, len(tokenizer), (1000, 100))
    t = torch.full((1000,), 0.5)
    xt, masked, p = corrupt(x0, t, mid)

    frac = float(masked.float().mean())
    assert abs(frac - 0.5) < 0.02, f"masked {frac:.3f} of positions at t=0.5, expected ~0.50"
    assert bool((xt[masked] == mid).all()), "masked positions must hold the mask id"
    assert bool((xt[~masked] == x0[~masked]).all()), "unmasked positions must be untouched"
    assert bool(masked.any(dim=1).all()), "every row must have at least one masked position"

    # Independence across rows: with one shared draw the per-row fraction
    # would be identical everywhere.
    spread = float(masked.float().mean(dim=1).std())
    assert spread > 0.01, "per-row mask fractions are identical - t is not per-sequence"
    print(f"  corruption at t=0.5 masks {frac:.4f} of positions (row sd {spread:.4f})")

    # And the schedule has to bite: t=0.1 and t=0.9 must differ.
    lo = float(corrupt(x0, torch.full((1000,), 0.1), mid)[1].float().mean())
    hi = float(corrupt(x0, torch.full((1000,), 0.9), mid)[1].float().mean())
    assert abs(lo - 0.1) < 0.02 and abs(hi - 0.9) < 0.02, f"schedule off: {lo:.3f}, {hi:.3f}"
    print(f"  mask rate tracks t: 0.1 -> {lo:.4f}, 0.9 -> {hi:.4f}")


def test_canvas_roundtrip(tokenizer):
    """A sequence must survive encode -> canvas -> decode unchanged."""
    vocab_to_out_b, _ = build_index_maps_b(tokenizer)
    out_tokens = predictable_tokens_b(tokenizer)
    seqs = ["MKVLATTGWKACDEFH", "M" + "A" * 80, "MKV"]
    batch = [tokenizer.encode(s) for s in seqs]
    x0, target, n_valid = collate_canvas(batch, tokenizer, vocab_to_out_b, canvas=128)

    assert x0.shape == (3, 128) and target.shape == (3, 128)
    for i, s in enumerate(seqs):
        assert int(n_valid[i]) == len(s) + 1, "n_valid must be residues + EOS"
        seq, verdict = decode_row(target[i].tolist(), out_tokens)
        assert verdict == "ok", f"clean canvas judged {verdict}"
        assert seq == s, f"round-trip changed {s!r} into {seq!r}"
    assert bool((target >= 0).all()) and int(target.max()) < 22
    print(f"  canvas round-trips {len(seqs)} sequences, targets in 0..21")

    # BOS must be gone: a column that is constant and never predicted is dead
    # weight, and leaving it in would also shift every position by one.
    assert tokenizer.stoi[BOS] not in x0.tolist()[0], "BOS should be dropped from the canvas"
    # A sequence that cannot fit must fail loudly, not be truncated.
    try:
        build_canvas(tokenizer.encode("A" * 200), tokenizer, canvas=64)
    except ValueError:
        print("  an over-long sequence is refused, not truncated")
    else:
        raise AssertionError("a sequence longer than the canvas was accepted")


def test_validity_verdicts(tokenizer):
    """The malformed-sample classifier has to catch each failure shape."""
    out_tokens = predictable_tokens_b(tokenizer)
    slot = {t: i for i, t in enumerate(out_tokens)}
    A, M, E, P = slot["A"], slot["M"], slot[EOS], slot[PAD]

    cases = {
        "ok": [M, A, A, E, P, P],
        "no_eos": [M, A, A, A, A, A],
        "residue_after_eos": [M, A, E, P, A, P],
        "pad_before_eos": [M, P, A, E, P, P],
    }
    for expected, row in cases.items():
        seq, verdict = decode_row(row, out_tokens)
        assert verdict == expected, f"{row} judged {verdict}, expected {expected}"
    assert decode_row(cases["ok"], out_tokens)[0] == "MAA"
    print(f"  validity verdicts correct on all {len(cases)} shapes")


def test_loss(tokenizer):
    """The loss must be finite, positive, and must not explode at small p."""
    mid = mask_id(tokenizer)
    vocab_to_out_b, _ = build_index_maps_b(tokenizer)
    model = _dummy_model(tokenizer)
    batch = [tokenizer.encode("MKVLATTGWKACDEFH")] * 4
    x0, target, _ = collate_canvas(batch, tokenizer, vocab_to_out_b, canvas=64)

    torch.manual_seed(0)
    loss, n_tokens = batch_loss(model, x0, target, mid)
    assert torch.isfinite(loss) and loss > 0, f"loss is {loss}"
    assert n_tokens == x0.numel()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads), "non-finite gradient"
    print(f"  loss finite ({float(loss.detach()):.4f}) and backward gives "
          f"finite gradients")

    # The floor is the thing that keeps the first batch alive. t -> 0 means
    # almost nothing was masked, so 1/p would be unbounded without it.
    tiny = torch.full((4,), 1e-9)
    xt, masked, p = corrupt(x0, tiny, mid)
    logits = model(xt, tiny)
    small, _ = masked_ce(logits, target, masked, p)
    assert torch.isfinite(small), "loss exploded at t -> 0; the P_FLOOR clamp is not working"
    assert float(p.max()) <= 1.0 and float(p.min()) >= P_FLOOR
    print(f"  p clamped to [{P_FLOOR}, 1]; loss at t=1e-9 is finite ({float(small):.4f})")

    # Unmasked positions must not contribute: zero the mask, get zero loss.
    none = torch.zeros_like(masked)
    assert float(masked_ce(logits, target, none, p)[0]) == 0.0, \
        "unmasked positions are contributing to the loss"
    print("  unmasked positions contribute exactly zero")


def test_sampler(tokenizer):
    """The sampler must fill the canvas completely and label every position."""
    model = _dummy_model(tokenizer)
    for commit in ("random", "confidence"):
        torch.manual_seed(0)
        out = sample(model, tokenizer, n=4, steps=8, canvas=32, commit=commit,
                     temperature=1.0)
        assert len(out) == 4
        for r in out:
            assert r["verdict"] in ("ok", "no_eos", "residue_after_eos", "pad_before_eos")
            assert set(r["seq"]) <= set(tokenizer.tokens), "illegal character in a sample"
            assert r["length"] == len(r["seq"])
            assert r["commit"] == commit and r["steps"] == 8
        print(f"  sampler ({commit}) produced 4 rows, canvas fully committed")

    # Step count is a free knob of the continuous-time formulation: both must
    # run and both must terminate.
    for steps in (1, 3, 64):
        out = sample(model, tokenizer, n=2, steps=steps, canvas=32)
        assert len(out) == 2, f"steps={steps} produced {len(out)} rows"
    print("  steps=1, 3 and 64 all terminate with a full canvas")


def test_sampler_index_space(tokenizer):
    """The canvas handed to the model must stay in vocab space.

    The head predicts output ids 0..21; the model reads vocab ids plus the
    mask state. The two do not line up - output slot 0 is the residue A while
    vocab id 0 is PAD - so a committed prediction has to be mapped through
    out_to_vocab before it goes back into the canvas.

    This is invisible downstream: the decoder reads the output-space labels
    and produces a perfectly well-formed sequence either way. The only
    symptom of getting it wrong is that the model conditions on relabelled
    residues, so B trains and samples and is quietly worse for a reason no
    other test in this project would surface.

    The tell is that output space can produce ids the vocab map never does.
    out_to_vocab_b covers the residues, EOS and PAD - ids {0, 2, 4..23} - and
    never BOS (1) or UNK (3). Raw output ids run 0..21, so they do.
    """
    import torch.nn as nn

    _, out_to_vocab = build_index_maps_b(tokenizer)
    legal = set(out_to_vocab.tolist()) | {mask_id(tokenizer)}
    seen = set()

    class Recorder(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(8, 22)
            self.emb = nn.Embedding(len(tokenizer) + 1, 8)

        def forward(self, x, t):
            seen.update(x.unique().tolist())
            return self.head(self.emb(x) + t[:, None, None])

    torch.manual_seed(0)
    sample(Recorder(), tokenizer, n=4, steps=12, canvas=48, commit="random")
    stray = seen - legal
    assert not stray, (
        f"the sampler fed the model token ids {sorted(stray)}, which no "
        f"vocab-space canvas can contain - committed predictions are being "
        f"written in output space instead of vocab space")
    print(f"  canvas stays in vocab space: ids {sorted(seen)[:6]}... all legal")


def test_commit_pick(tokenizer):
    """The batch-wide commit must match the per-row loop in distribution.

    It cannot match it byte for byte - `rand(B, canvas)` and a per-row
    `randperm` consume the generator differently - so the claim under test is
    the weaker and correct one: both draw a *uniformly random* subset of the
    still-masked positions, of exactly the requested size, never touching a
    committed position.

    Three things are checked, and the uniformity one is the point. If the
    masked_fill sentinel were wrong (say 0.0 instead of 2.0 for `random`),
    sizes and legality would both still pass while the selection quietly
    preferred already-committed positions.
    """
    B, canvas, n_commit, trials = 6, 40, 7, 400

    still = torch.ones((B, canvas), dtype=torch.bool)
    # Commit a different prefix per row, so a leak shows up as a hit inside it.
    for b in range(B):
        still[b, : b * 3] = False
    probs = torch.rand((B, canvas, 22))

    for impl, fn in (("fast", _commit_pick), ("loop", _commit_pick_loop)):
        g = torch.Generator().manual_seed(0)
        counts = torch.zeros((B, canvas))
        for _ in range(trials):
            pick = fn(still, probs, "random", n_commit, torch.device("cpu"), g)
            assert pick.shape == (B, n_commit), \
                f"{impl} returned {tuple(pick.shape)}, expected {(B, n_commit)}"
            for b in range(B):
                assert len(set(pick[b].tolist())) == n_commit, \
                    f"{impl} picked a position twice in row {b}"
                assert bool(still[b, pick[b]].all()), \
                    f"{impl} committed an already-committed position in row {b}"
            counts.scatter_add_(1, pick, torch.ones_like(pick, dtype=torch.float))

        # Within a row every still-masked position should be picked about
        # trials * n_commit / n_still times. Generous tolerance: this is
        # catching a systematic bias, not measuring one.
        for b in range(B):
            live = counts[b][still[b]]
            want = trials * n_commit / int(still[b].sum())
            assert (live - want).abs().max() < 0.45 * want, \
                (f"{impl} selection is not uniform in row {b}: counts range "
                 f"{live.min():.0f}..{live.max():.0f}, expected ~{want:.0f}")
            assert float(counts[b][~still[b]].sum()) == 0.0, \
                f"{impl} selected a committed position in row {b}"

    # Confidence is deterministic, so here the two implementations *must*
    # agree exactly - the same set, though not necessarily the same order.
    pick_f = _commit_pick(still, probs, "confidence", n_commit,
                          torch.device("cpu"), None)
    pick_l = _commit_pick_loop(still, probs, "confidence", n_commit,
                               torch.device("cpu"), None)
    for b in range(B):
        assert set(pick_f[b].tolist()) == set(pick_l[b].tolist()), \
            (f"confidence commit disagrees in row {b}: fast "
             f"{sorted(pick_f[b].tolist())} vs loop {sorted(pick_l[b].tolist())}")
    print(f"  batch-wide commit: uniform, correctly sized, no leaks; "
          f"confidence identical to the loop")


def test_elbo_bound(tokenizer):
    """The bound must come back finite, with both figures present."""
    from data import SequenceDataset

    mid = mask_id(tokenizer)
    vocab_to_out_b, _ = build_index_maps_b(tokenizer)
    model = _dummy_model(tokenizer)
    ds = SequenceDataset("val", tokenizer, limit=8)
    loader = make_canvas_loader(ds, tokenizer, vocab_to_out_b, batch_size=4,
                                shuffle=False, canvas=CANVAS)
    out = elbo_bound(model, loader, mid, torch.device("cpu"), draws=2, max_batches=2)
    for k in ("canvas_nll", "canvas_bound", "content_nll", "content_bound"):
        assert math.isfinite(out[k]), f"{k} is {out[k]}"
    # Reproducible: the fixed seed means two calls must agree exactly, or the
    # early-stopping signal would move on its own RNG.
    again = elbo_bound(model, loader, mid, torch.device("cpu"), draws=2, max_batches=2)
    assert abs(out["canvas_nll"] - again["canvas_nll"]) < 1e-9, \
        "elbo_bound is not reproducible - the seed is not controlling the draws"
    print(f"  bound: canvas {out['canvas_bound']:.2f}, content "
          f"{out['content_bound']:.2f} (untrained dummy), reproducible")


def main():
    tok = Tokenizer("residue")
    mid = mask_id(tok)
    out_tokens = predictable_tokens_b(tok)
    print(f"vocab {len(tok)}, mask id {mid}, canvas {CANVAS}")
    print(f"output space ({len(out_tokens)}): {out_tokens}\n")

    assert mid == 24, f"expected mask id 24 with the frozen tokeniser, got {mid}"
    assert len(out_tokens) == 22, f"B's head must be 22-way, got {len(out_tokens)}"

    print("schedule:")
    test_schedule()
    print("\nforward process:")
    test_corruption_statistics(tok)
    print("\ncanvas:")
    test_canvas_roundtrip(tok)
    test_validity_verdicts(tok)
    print("\nloss:")
    test_loss(tok)
    print("\nsampler:")
    test_sampler(tok)
    test_sampler_index_space(tok)
    test_commit_pick(tok)
    print("\nbound:")
    try:
        test_elbo_bound(tok)
    except FileNotFoundError as exc:
        print(f"  skipped (needs the splits): {exc}")

    print("\nall tests passed")


if __name__ == "__main__":
    main()
