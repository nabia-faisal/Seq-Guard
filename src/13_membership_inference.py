"""
SeqGuard - O2 metric 2: membership-inference AUC, for generator A and B.

What this measures, and how it differs from metric 1
----------------------------------------------------
Metric 1 (`11_o2_metrics.py`) asks a question about *samples*: does what the
model emits contain its training data? It is architecture-blind and needs no
checkpoint, only a FASTA.

Metric 2 asks a question about *weights*: given a sequence, can you tell from
the model whether that sequence was in its training set? That is membership
inference, and it is the stronger privacy question - a model can leak
membership without ever emitting a copy. It needs the checkpoint, which is why
this script could not run until generator A's `.pt` files arrived.

The attack
----------
The standard loss-threshold attack (Yeom et al.; Carlini et al. for the
low-FPR reading). Score every sequence under the model, call the
low-loss ones members, and report how well that separates a pool the model
trained on from a pool it never saw:

  AUROC          the average-case reading. 0.5 is no leakage.
  TPR at low FPR the worst-case reading, and the one that matters for a
                 privacy claim. A model can sit at AUROC 0.52 and still
                 expose a handful of sequences with near-certainty, and the
                 average hides exactly that. Reported at FPR 1% and 0.1%.

What makes this honest rather than a number
-------------------------------------------
Three confounds, each of which can manufacture an AUROC on a model that
memorised nothing. All three are measured here rather than argued away.

1. LENGTH. Total NLL grows with sequence length, so if the member and
   non-member pools differ in length distribution the attack reads length.
   Primary score is therefore per-token, both pools' length distributions are
   reported, and `auroc_length_stratified` recomputes the figure within length
   bins - if the headline AUROC survives stratification it was not length.

2. DIFFICULTY. Low-complexity and compositionally boring sequences get low
   NLL from any model, member or not. The fix is a calibrated attack: divide
   by a model-free difficulty proxy, here the zlib-compressed size of the
   sequence. Reported alongside the uncalibrated score, never instead of it.

3. FAMILY SHIFT, and this one cannot be fixed for the full runs. The splits
   are clustered at 50% identity, so val holds no close relatives of train. A
   model that learned protein families and memorised nothing still scores
   better on train than on val, and that gap is not membership. The clean
   control is a non-member pool drawn from the *same* pool as the members -
   unseen train - which exists only for the reduced-data arms, where
   `--subset-indices` supplies it. For the full runs, read the val figure as
   an UPPER BOUND on membership leakage, not as a measurement of it.

   What rescues the A-vs-B comparison is that the confound is shared: A and B
   both trained on all of train and are both scored against the same val
   pool, so the difference between their AUROCs is interpretable even though
   neither absolute figure is clean. State it that way or not at all.

A and B are not scored by the same quantity
-------------------------------------------
A is autoregressive, so its per-sequence NLL is exact. B's is a Monte-Carlo
ELBO estimate, and that difference is not cosmetic: estimation noise in the
score attenuates AUROC toward 0.5 regardless of what B's weights hold. Two
things keep that from quietly becoming "B leaks less":

  - t is STRATIFIED, not random: draw d uses t = (d + 0.5)/draws, so every
    sequence in both pools is scored on the identical ladder of mask rates.
    Random t makes the score noisier for no gain and the noise is a direct
    AUROC penalty.
  - `--draws-sweep` reports AUROC as a function of draws. If it is still
    climbing at the chosen number, the figure is noise-limited and must be
    reported as a floor on B's leakage, not as B's leakage.

Run from the project root. Self-test first - it needs no checkpoint:

    python src/13_membership_inference.py --selftest
    python src/13_membership_inference.py --checkpoint models/transformer_seed0/last.pt
    python src/13_membership_inference.py --checkpoint models/diffusion_frac01/last.pt \
        --subset-indices models/diffusion_frac01/train_subset_indices.json
"""

import argparse
import hashlib
import json
import math
import random
import sys
import time
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from data import read_fasta, SPLIT_DIR, IGNORE_INDEX
from tokenizer import Tokenizer, PAD
from generators import load_generator
from output_space import (build_index_maps, build_index_maps_b,
                          target_to_output_index)
from diffusion import CANVAS, P_FLOOR, mask_id, mask_prob, build_canvas


# --- the metric itself -----------------------------------------------------
#
# Written out rather than taken from sklearn: the project has no sklearn
# dependency, and the low-FPR reading needs explicit control over how ties and
# the threshold are handled, which is exactly where a borrowed implementation
# would be a black box in the one place the number is most delicate.

def auroc(scores_pos, scores_neg):
    """P(score of a random member > score of a random non-member), ties at 0.5.

    The Mann-Whitney U form, which is exact and handles ties properly. A
    threshold sweep would be an approximation of this.
    """
    n_pos, n_neg = len(scores_pos), len(scores_neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    marked = ([(s, 1) for s in scores_pos] + [(s, 0) for s in scores_neg])
    marked.sort(key=lambda r: r[0])

    # Mid-ranks, so a tied block contributes 0.5 per pair rather than 1 or 0.
    ranks = [0.0] * len(marked)
    i = 0
    while i < len(marked):
        j = i
        while j + 1 < len(marked) and marked[j + 1][0] == marked[i][0]:
            j += 1
        mid = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = mid
        i = j + 1

    rank_sum_pos = sum(r for r, (_, lab) in zip(ranks, marked) if lab == 1)
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def tpr_at_fpr(scores_pos, scores_neg, target_fpr):
    """The worst-case reading: member recall at a fixed false-positive rate.

    The threshold is set on the NON-MEMBER pool alone - the attacker's
    operating point has to be chosen without the answer - and is the
    `target_fpr` upper quantile of non-member scores. Ties are counted
    conservatively (a tie does not count as a detection), so this never
    overstates leakage.

    Returns (tpr, achieved_fpr, threshold). `achieved_fpr` is reported because
    with a few thousand non-members an exact 0.1% is not always reachable, and
    a TPR quoted against an FPR that was really 0.4% is not a worst-case
    figure.
    """
    n_neg = len(scores_neg)
    if n_neg == 0 or len(scores_pos) == 0:
        return float("nan"), float("nan"), float("nan")
    k = int(math.floor(target_fpr * n_neg))
    if k < 1:
        # Fewer non-members than the FPR can resolve: say so rather than
        # returning a figure that is really 1/n_neg.
        return float("nan"), float("nan"), float("nan")
    thr = sorted(scores_neg, reverse=True)[k - 1]
    achieved = sum(1 for s in scores_neg if s > thr) / n_neg
    tpr = sum(1 for s in scores_pos if s > thr) / len(scores_pos)
    return tpr, achieved, thr


def auroc_ci(scores_pos, scores_neg, n_boot=1000, seed=0, alpha=0.05):
    """Bootstrap CI for AUROC, resampling both pools.

    Reported because the arms' AUROCs come out close to 0.5 and "0.53" with no
    interval cannot be told apart from 0.50. Stratified resampling (each pool
    resampled to its own size) matches how the pools were drawn.
    """
    rng = random.Random(seed)
    pos, neg = list(scores_pos), list(scores_neg)
    vals = []
    for _ in range(n_boot):
        bp = [pos[rng.randrange(len(pos))] for _ in range(len(pos))]
        bn = [neg[rng.randrange(len(neg))] for _ in range(len(neg))]
        vals.append(auroc(bp, bn))
    vals.sort()
    lo = vals[int(alpha / 2 * n_boot)]
    hi = vals[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return lo, hi


def auroc_length_stratified(pos, neg, n_bins=10):
    """AUROC computed within length bins and pooled, to remove the length channel.

    `pos`/`neg` are lists of (score, length). Bins are quantiles of the
    combined length distribution; each bin's AUROC is weighted by the number
    of member/non-member pairs it contributes, which is what makes the pooled
    figure the probability that a random *length-matched* pair is ordered
    correctly.

    If this differs sharply from the headline AUROC, the headline was reading
    length and must not be reported as membership.
    """
    if not pos or not neg:
        return float("nan"), []
    lens = sorted(L for _, L in pos + neg)
    cuts = [lens[int(q * (len(lens) - 1) / n_bins)] for q in range(1, n_bins)]

    def which(L):
        b = 0
        while b < len(cuts) and L > cuts[b]:
            b += 1
        return b

    bins = [([], []) for _ in range(n_bins)]
    for s, L in pos:
        bins[which(L)][0].append(s)
    for s, L in neg:
        bins[which(L)][1].append(s)

    num, den, detail = 0.0, 0.0, []
    for b, (bp, bn) in enumerate(bins):
        if not bp or not bn:
            continue
        a = auroc(bp, bn)
        w = len(bp) * len(bn)
        num += a * w
        den += w
        detail.append({"bin": b, "n_member": len(bp), "n_nonmember": len(bn),
                       "auroc": a})
    return (num / den if den else float("nan")), detail


# --- per-sequence scoring --------------------------------------------------

def zlib_bits(seq):
    """A model-free difficulty proxy: how many bits zlib needs for the string.

    Carlini et al.'s calibration. A poly-Q tract compresses to almost nothing
    and gets a low NLL from any model; dividing by this removes most of that
    channel without needing a second trained model. Crude for protein (zlib
    knows nothing about amino-acid statistics) but model-free, which is the
    property that matters: it cannot itself depend on membership.
    """
    return len(zlib.compress(seq.encode("ascii"), 9)) * 8


@torch.no_grad()
def score_a(model, tok, items, device, batch_size=32, amp=None):
    """Exact per-sequence NLL for generator A. Returns a list of (nll, n_tokens).

    Teacher forcing, next-token prediction, summed over real target positions -
    the same quantity `05_train.batch_loss` averages, taken per row instead of
    per batch so each sequence gets its own score.
    """
    enabled, dtype, _ = amp or (False, None, False)
    vocab_to_out, _ = build_index_maps(tok)
    pad_id = tok.stoi[PAD]
    out = []
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        longest = max(len(x) for x in batch)
        inputs, targets = [], []
        for ids in batch:
            padded = list(ids) + [pad_id] * (longest - len(ids))
            inputs.append(padded[:-1])
            targets.append([t if t != pad_id else IGNORE_INDEX
                            for t in padded[1:]])
        inputs = torch.tensor(inputs, dtype=torch.long, device=device)
        targets = torch.tensor(targets, dtype=torch.long, device=device)

        with torch.autocast(device_type=device.type, dtype=dtype,
                            enabled=enabled):
            logits = model(inputs)
        tgt = target_to_output_index(targets, vocab_to_out)
        B, T, V = logits.shape
        # float() before the loss: under bf16 autocast a per-row sum over ~500
        # positions loses enough precision to blur the ranking this metric is
        # built on, and the ranking is the whole measurement.
        ce = F.cross_entropy(logits.reshape(-1, V).float(), tgt.reshape(-1),
                             ignore_index=IGNORE_INDEX,
                             reduction="none").view(B, T)
        real = (tgt != IGNORE_INDEX)
        nll = (ce * real).sum(dim=1)
        n = real.sum(dim=1)
        for a, b in zip(nll.tolist(), n.tolist()):
            out.append((a, b))
    return out


@torch.no_grad()
def score_b(model, tok, items, device, draws=32, batch_size=16, canvas=CANVAS,
            schedule="linear", seed=0, amp=None, tag="pool"):
    """Per-sequence ELBO estimate for generator B. Returns (content_nll_sum,
    n_content, canvas_nll_sum, n_canvas) per sequence.

    Same importance-weighted masked cross-entropy as `diffusion.elbo_bound`,
    accumulated per row instead of over the whole loader, and with t stratified
    rather than drawn: draw d uses t = (d + 0.5)/draws for every sequence, so
    the two pools are scored on an identical ladder of mask rates. The mask
    pattern is still random, seeded from (tag, batch, draw) so the run
    reproduces.

    Both normalisations are returned for the same reason `elbo_bound` returns
    both: the canvas figure is dominated by trivially-predictable PAD, whose
    count is a function of length alone, and reading membership off it would be
    reading length. Content is the one to use.
    """
    enabled, dtype, _ = amp or (False, None, False)
    vocab_to_out_b, _ = build_index_maps_b(tok)
    mid = mask_id(tok)
    g = torch.Generator(device=device)
    acc = []
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        rows, valid = [], []
        for ids in batch:
            x0_row, need = build_canvas(ids, tok, canvas)
            rows.append(x0_row)
            valid.append(need)
        x0 = torch.tensor(rows, dtype=torch.long, device=device)
        target = vocab_to_out_b.to(device)[x0]
        n_valid = torch.tensor(valid, dtype=torch.long, device=device)
        T = x0.size(1)
        content = torch.arange(T, device=device)[None, :] < n_valid[:, None]

        tot_c = torch.zeros(x0.size(0), device=device)
        tot_k = torch.zeros(x0.size(0), device=device)
        for d in range(draws):
            # Stratified t: identical for every sequence in both pools.
            tv = (d + 0.5) / draws
            t = torch.full((x0.size(0),), tv, device=device)
            p = mask_prob(t, schedule)
            h = int(hashlib.blake2b(
                f"{tag}|{seed}|{start}|{d}".encode(),
                digest_size=7).hexdigest(), 16)
            g.manual_seed(h)
            u = torch.rand(x0.shape, device=device, generator=g)
            masked = u < p[:, None]
            empty = ~masked.any(dim=1)
            if bool(empty.any()):
                forced = torch.randint(0, T, (int(empty.sum()),),
                                       device=device, generator=g)
                masked[empty.nonzero(as_tuple=True)[0], forced] = True
            xt = x0.masked_fill(masked, mid)

            with torch.autocast(device_type=device.type, dtype=dtype,
                                enabled=enabled):
                logits = model(xt, t)
            B, _, V = logits.shape
            ce = F.cross_entropy(logits.reshape(-1, V).float(),
                                 target.reshape(-1),
                                 reduction="none").view(B, T)
            w = (1.0 / p.clamp(P_FLOOR, 1.0))[:, None]
            tot_k += (ce * masked * w).sum(dim=1)
            tot_c += (ce * masked * content * w).sum(dim=1)

        n_c = content.sum(dim=1)
        for i in range(x0.size(0)):
            acc.append((float(tot_c[i]) / draws, int(n_c[i]),
                        float(tot_k[i]) / draws, T))
    return acc


# --- pools -----------------------------------------------------------------

def load_split(split, tok, split_dir=SPLIT_DIR):
    """Sequences of one split as (string, encoded ids), in file order.

    The strings are kept because the zlib calibration needs them and because
    an index into this list is how a reduced-data arm's subset file addresses
    its members.
    """
    seqs = list(read_fasta(Path(split_dir) / f"{split}.fasta"))
    return [(s, tok.encode(s)) for s in seqs]


def pick(n_total, n_want, seed):
    """A reproducible random subsample of indices, or all of them."""
    if n_want is None or n_want >= n_total:
        return list(range(n_total))
    return sorted(random.Random(seed).sample(range(n_total), n_want))


def summarise(name, pos, neg, boot, seed):
    """One attack variant's numbers. `pos`/`neg` are (score, length) lists.

    Scores are oriented so that HIGHER means more member-like, which for a
    loss attack means they are negated losses. Done once, here, because a sign
    error in a membership metric produces a plausible-looking AUROC below 0.5
    and is very easy to miss.
    """
    sp = [s for s, _ in pos]
    sn = [s for s, _ in neg]
    a = auroc(sp, sn)
    lo, hi = auroc_ci(sp, sn, n_boot=boot, seed=seed) if boot else (
        float("nan"), float("nan"))
    strat, detail = auroc_length_stratified(pos, neg)
    row = {"attack": name, "auroc": a, "auroc_ci95": [lo, hi],
           "auroc_length_stratified": strat, "length_bins": detail,
           "n_member": len(sp), "n_nonmember": len(sn)}
    for fpr in (0.01, 0.001):
        tpr, ach, thr = tpr_at_fpr(sp, sn, fpr)
        row[f"tpr_at_fpr_{fpr}"] = tpr
        row[f"achieved_fpr_{fpr}"] = ach
        row[f"threshold_{fpr}"] = thr
        # The baseline a useless attack gets is the FPR itself. A TPR equal to
        # it is no leakage however small both numbers look.
        row[f"tpr_over_fpr_{fpr}"] = (tpr / ach) if ach else float("nan")
    return row


def amp_settings(device, mode="auto"):
    """bf16 where supported, else off. A third copy of the trainer's, for the
    same reason `10_overfit_gap.py` carries the second: a module whose name
    starts with a digit cannot be imported."""
    if mode == "off" or device.type != "cuda":
        return (False, None, False)
    if mode in ("auto", "bf16") and torch.cuda.is_bf16_supported():
        return (True, torch.bfloat16, False)
    return (True, torch.float16, True)


# --- self-test -------------------------------------------------------------

def selftest():
    """Prove the metric before trusting it, as `11_o2_metrics.py --selftest` does.

    The failure this guards against is specific: a membership metric reports a
    number on any input, and a broken one reports a plausible number. So each
    piece is checked against a case whose answer is known independently of the
    code.
    """
    print("1. AUROC against brute force over all pairs")
    rng = random.Random(0)
    for trial in range(5):
        a = [rng.gauss(0, 1) for _ in range(40)]
        b = [rng.gauss(0.3, 1) for _ in range(37)]
        brute = sum((1.0 if x > y else 0.5 if x == y else 0.0)
                    for x in a for y in b) / (len(a) * len(b))
        got = auroc(a, b)
        assert abs(got - brute) < 1e-12, f"{got} vs {brute}"
    print("   matches the pairwise definition exactly (5 trials)")

    print("2. ties are half a pair, not a win")
    assert auroc([1.0, 1.0], [1.0, 1.0]) == 0.5, "all-tied must be exactly 0.5"
    # One tied pair of the four: 1 + 1 + 0.5 + 1 = 3.5 over 4.
    assert auroc([2.0, 1.0], [1.0, 0.0]) == 0.875
    assert auroc([2.0, 1.5], [1.0, 0.0]) == 1.0, "no ties, perfect separation"
    print("   all-identical scores give 0.5; one tie in four pairs gives 0.875")

    print("3. the null: labels shuffled, no membership signal")
    pool = [rng.gauss(0, 1) for _ in range(4000)]
    aucs = []
    for s in range(20):
        r = random.Random(s)
        p = list(pool)
        r.shuffle(p)
        aucs.append(auroc(p[:2000], p[2000:]))
    mean = sum(aucs) / len(aucs)
    assert abs(mean - 0.5) < 0.01, f"permutation null drifted to {mean}"
    print(f"   mean AUROC over 20 permutations {mean:.4f}  (0.5 expected)")

    print("4. a known separation: two unit Gaussians, AUROC = Phi(d/sqrt 2)")
    for d in (0.0, 0.5, 1.0, 2.0):
        r = random.Random(100 + int(d * 10))
        p = [r.gauss(d, 1) for _ in range(20000)]
        q = [r.gauss(0, 1) for _ in range(20000)]
        want = 0.5 * (1 + math.erf(d / 2.0))
        got = auroc(p, q)
        assert abs(got - want) < 0.01, f"d={d}: {got} vs {want}"
        print(f"   d={d}: {got:.4f} vs analytic {want:.4f}")

    print("5. TPR at FPR: threshold from non-members only, ties conservative")
    pos = list(range(100, 200))          # strictly above every non-member
    neg = list(range(100))
    tpr, ach, _ = tpr_at_fpr(pos, neg, 0.01)
    assert tpr == 1.0 and ach <= 0.01, (tpr, ach)
    tpr, ach, _ = tpr_at_fpr(list(range(100)), neg, 0.01)
    assert tpr <= 0.02, f"identical pools should give TPR near FPR, got {tpr}"
    assert math.isnan(tpr_at_fpr(pos, neg[:50], 0.001)[0]), (
        "an FPR finer than the non-member pool can resolve must be nan, "
        "not a number")
    print("   perfect separation 1.00; identical pools near the FPR; "
          "unresolvable FPR is nan")

    print("6. length stratification removes a pure length channel")
    # Members longer than non-members, score = -length and nothing else. The
    # headline AUROC is then 1.0 and is entirely length; stratifying must
    # collapse it. This is the exact failure mode confound 1 is about.
    r = random.Random(7)
    pos = [(-(L := r.randint(300, 400)), L) for _ in range(500)]
    neg = [(-(L := r.randint(100, 200)), L) for _ in range(500)]
    head = auroc([s for s, _ in pos], [s for s, _ in neg])
    strat, _ = auroc_length_stratified(pos, neg)
    assert head == 0.0 or head == 1.0, head
    assert math.isnan(strat), (
        f"non-overlapping lengths leave no stratum with both classes, so the "
        f"stratified figure must be nan rather than {strat}")
    print(f"   headline {head:.2f} on pure length -> stratified {strat} "
          f"(no length-matched pair exists)")

    r = random.Random(8)
    pos = [(-(L := r.randint(100, 400)) + r.gauss(0, 1), L) for _ in range(2000)]
    neg = [(-(L := r.randint(100, 400)) + r.gauss(0, 1), L) for _ in range(2000)]
    strat, detail = auroc_length_stratified(pos, neg)
    assert abs(strat - 0.5) < 0.03, strat
    assert len(detail) >= 8, detail
    print(f"   matched pools, length-driven score -> stratified {strat:.4f} "
          f"over {len(detail)} bins")

    print("7. zlib calibration responds to composition, not length alone")
    rz = random.Random(1)
    rand300 = "".join(rz.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(300))
    assert zlib_bits("Q" * 300) < zlib_bits(rand300), (
        "a poly-Q tract must compress smaller than a random sequence of the "
        "same length")
    # And it must not be reading length: the long boring string has to come
    # out below a SHORT random one too, or the calibration is a length proxy.
    assert zlib_bits("Q" * 300) < zlib_bits(rand300[:100])
    print(f"   poly-Q(300) {zlib_bits('Q' * 300)} bits < random(100) "
          f"{zlib_bits(rand300[:100])} bits < random(300) "
          f"{zlib_bits(rand300)} bits")

    print("\nself-test passed")


# --- main ------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="O2 metric 2: membership-inference AUC for A and B.")
    p.add_argument("--checkpoint")
    p.add_argument("--subset-indices", default=None,
                   help="a reduced-data arm's train_subset_indices.json. "
                        "Supplies the CLEAN non-member pool (unseen train), "
                        "which is the only pool not confounded by the "
                        "clustered split. Without it the only non-members "
                        "available are val, and the AUROC is an upper bound.")
    p.add_argument("--n", type=int, default=1000,
                   help="sequences per pool")
    p.add_argument("--draws", type=int, default=32,
                   help="B only: ELBO draws per sequence. Noise in the score "
                        "attenuates AUROC, so too few makes B look clean.")
    p.add_argument("--draws-sweep", default=None,
                   help="B only: comma-separated draw counts to report AUROC "
                        "at, to show whether the figure has converged")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--bootstrap", type=int, default=1000,
                   help="bootstrap resamples for the AUROC CI; 0 to skip")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", default="auto")
    p.add_argument("--out", default=None)
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()

    if args.selftest:
        selftest()
        return
    if not args.checkpoint:
        p.error("--checkpoint is required (or --selftest)")

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    amp = amp_settings(device, args.amp)

    model, tok, ckpt = load_generator(args.checkpoint, map_location=device)
    model.to(device)
    arch = ckpt["config"]["arch"]
    print(f"{args.checkpoint}  arch={arch}  epoch={ckpt['epoch']}  "
          f"device={device}")

    train = load_split("train", tok)
    val = load_split("val", tok)

    # Which sequences the model actually saw is the entire measurement, and
    # getting it wrong does not crash - it quietly reports a null.
    pools = {}
    if args.subset_indices:
        meta = json.loads(Path(args.subset_indices).read_text())
        seen = set(meta["indices"])
        if meta.get("full_n") not in (None, len(train)):
            raise ValueError(
                f"{args.subset_indices} was written against a train split of "
                f"{meta['full_n']} sequences but this one has {len(train)} - "
                f"the split moved and these indices address other sequences")
        seen_idx = sorted(seen)
        unseen_idx = [i for i in range(len(train)) if i not in seen]
        take_s = pick(len(seen_idx), args.n, args.seed)
        take_u = pick(len(unseen_idx), args.n, args.seed + 1)
        pools["member"] = [train[seen_idx[i]] for i in take_s]
        pools["nonmember_train_unseen"] = [train[unseen_idx[i]] for i in take_u]
        print(f"arm: saw {len(seen):,} of {len(train):,} train sequences; "
              f"{len(unseen_idx):,} unseen remain as the clean control")
    else:
        take = pick(len(train), args.n, args.seed)
        pools["member"] = [train[i] for i in take]
        print(f"full run: all {len(train):,} train sequences are members, so "
              f"the only\nnon-members available are val - read the AUROC as an "
              f"upper bound (confound 3).")
    take_v = pick(len(val), args.n, args.seed + 2)
    pools["nonmember_val"] = [val[i] for i in take_v]

    for k, v in pools.items():
        L = sorted(len(s) for s, _ in v)
        print(f"  {k:<26} n={len(v):<5} length median {L[len(L) // 2]}  "
              f"mean {sum(L) / len(L):.1f}  [{L[0]}, {L[-1]}]")

    # --- score every pool
    canvas = ckpt["config"].get("canvas", CANVAS)
    schedule = ckpt["config"].get("schedule", "linear")
    scored = {}
    t0 = time.time()
    for name, pool in pools.items():
        items = [ids for _, ids in pool]
        if arch == "diffusion":
            raw = score_b(model, tok, items, device, draws=args.draws,
                          batch_size=args.batch_size, canvas=canvas,
                          schedule=schedule, seed=args.seed, amp=amp, tag=name)
            rows = []
            for (s, ids), (c_sum, n_c, k_sum, n_k) in zip(pool, raw):
                rows.append({"length": len(s), "nll_total": c_sum,
                             "n_tokens": n_c,
                             "nll_per_token": c_sum / max(n_c, 1),
                             "nll_canvas_total": k_sum,
                             "nll_canvas_per_token": k_sum / max(n_k, 1),
                             "zlib_bits": zlib_bits(s)})
        else:
            raw = score_a(model, tok, items, device,
                          batch_size=max(args.batch_size, 32), amp=amp)
            rows = []
            for (s, ids), (nll, n) in zip(pool, raw):
                rows.append({"length": len(s), "nll_total": nll,
                             "n_tokens": n,
                             "nll_per_token": nll / max(n, 1),
                             "zlib_bits": zlib_bits(s)})
        scored[name] = rows
        print(f"  scored {name:<26} {len(rows):>5} sequences  "
              f"[{time.time() - t0:.0f}s]")

    # --- the attacks
    #
    # Loss attacks, so the score is the NEGATED loss: higher means more
    # member-like. Oriented in one place, in `variant`, rather than at each
    # call site.
    def variant(rows, key, divide_by=None):
        out = []
        for r in rows:
            v = r[key]
            if divide_by:
                v = v / max(r[divide_by], 1)
            out.append((-v, r["length"]))
        return out

    attacks = [("nll_per_token", dict(key="nll_per_token")),
               ("nll_total", dict(key="nll_total")),
               ("nll_zlib_calibrated", dict(key="nll_total",
                                            divide_by="zlib_bits"))]
    if arch == "diffusion":
        attacks.append(("nll_canvas_per_token",
                        dict(key="nll_canvas_per_token")))

    result = {
        "metric": "O2 metric 2: membership inference",
        "checkpoint": str(args.checkpoint), "arch": arch,
        "epoch": ckpt["epoch"], "n_per_pool": args.n, "seed": args.seed,
        "draws": args.draws if arch == "diffusion" else None,
        "t_sampling": "stratified" if arch == "diffusion" else None,
        "score_is_exact": arch != "diffusion",
        "subset_indices": args.subset_indices,
        "pools": {k: len(v) for k, v in scored.items()},
        "per_sequence": scored,          # nothing thresholded away, as metric 1
        "attacks": {},
    }

    member = scored["member"]
    for ctrl in [k for k in scored if k.startswith("nonmember")]:
        rows = []
        for name, kw in attacks:
            rows.append(summarise(name, variant(member, **kw),
                                  variant(scored[ctrl], **kw),
                                  args.bootstrap, args.seed))
        result["attacks"][ctrl] = rows

        clean = ctrl == "nonmember_train_unseen"
        print(f"\nmember vs {ctrl}"
              f"{'   <- the clean control' if clean else '   (upper bound: clustered split)'}")
        print(f"  {'attack':<24} {'AUROC':>7} {'95% CI':>17} "
              f"{'len-strat':>10} {'TPR@1%':>8} {'TPR@.1%':>8}")
        for r in rows:
            lo, hi = r["auroc_ci95"]
            print(f"  {r['attack']:<24} {r['auroc']:>7.4f} "
                  f"[{lo:>6.4f},{hi:>6.4f}] {r['auroc_length_stratified']:>10.4f} "
                  f"{r['tpr_at_fpr_0.01']:>8.4f} {r['tpr_at_fpr_0.001']:>8.4f}")

    # --- does B's figure depend on how many draws it got?
    if arch == "diffusion" and args.draws_sweep:
        counts = [int(x) for x in args.draws_sweep.split(",")]
        print("\ndraws sweep (content per-token attack): is the figure "
              "converged, or noise-limited?")
        sweep = []
        for d in counts:
            s = {}
            for name, pool in pools.items():
                raw = score_b(model, tok, [i for _, i in pool], device,
                              draws=d, batch_size=args.batch_size,
                              canvas=canvas, schedule=schedule,
                              seed=args.seed, amp=amp, tag=name)
                s[name] = [(-(c / max(n, 1)), len(seq))
                           for (seq, _), (c, n, _, _) in zip(pool, raw)]
            for ctrl in [k for k in s if k.startswith("nonmember")]:
                a = auroc([x for x, _ in s["member"]],
                          [x for x, _ in s[ctrl]])
                sweep.append({"draws": d, "control": ctrl, "auroc": a})
                print(f"  draws {d:<4} vs {ctrl:<26} AUROC {a:.4f}")
        result["draws_sweep"] = sweep

    out = Path(args.out) if args.out else Path(
        "data/processed/o2") / (
        f"mia_{Path(args.checkpoint).parent.name}_"
        f"{Path(args.checkpoint).stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
