# The regularisation ablation: what reduces membership leakage

Session of 2026-12-12. Person 2. Phase 5 of `notes/generator_b_plan.md`, which
asks for dropout / early stopping / L2 / training-set size, one factor at a
time, across **both** generators.

Measured with O2 metric 2 (`src/13_membership_inference.py`), so read
`notes/generator_b_o2.md` Part 2 first - every caveat there applies here, and
§9.5's three confounds are what make these numbers readable at all.

Everything is reproducible:

    IDX=models/diffusion_frac25/train_subset_indices.json
    python src/05_train.py --arch lstm --subset-indices $IDX --epochs 20 \
        --dropout 0.3 --weight-decay 0.01 --out models/abl_lstm_drop03
    python src/13_membership_inference.py --checkpoint models/abl_lstm_drop03/last.pt \
        --subset-indices models/abl_lstm_drop03/train_subset_indices.json --n 2000

Results in `data/processed/o2/mia_abl_*.json`.

---

## 0. The design, and the one thing that makes these numbers clean

**Every arm trains on the same 11,365 sequences** - the 25% subset B's
`frac25` arm saw. `05_train.py` gained `--train-frac` / `--subset-indices`
this session (a copy of `08_train_diffusion.py`'s block) and its draw at
subset seed 0 is **byte-identical** to B's, so A and B are paired rather than
merely similar.

**Running at 25% is what makes the measurement clean, and that is the main
reason for it, not cost.** A model trained on all of train leaves no unseen
sequences from the same pool, so metric 2's only non-members are the
cluster-separated val split and every figure is an upper bound inflated by
family shift (§9.5, confound 3). At 25% the other 34,096 train sequences are
same-pool, same-family, simply unseen. **Every AUROC in this note is the clean
figure against unseen train**, not an upper bound. That is a different and
better quantity than the A figures in §9.4.

Why a prefix would not do: `train.fasta` is in corpus order, and measured on
this corpus the first 25% is 5% YEAST / 4% ECOLI against the full set's
7% / 6%, mammals correspondingly over. Mild, but a random draw matches the
full distribution exactly and costs nothing, so there is nothing to defend.

**Two checkpoints per arm, always.** `best.pt` (lowest val loss) and
`last.pt` (epoch 20, or 60 for B). Early stopping is one of the four factors,
so this doubles the data points at no training cost - and comparing one arm's
`best` against another's `last` is meaningless, which is why both are always
quoted.

**A free noise estimate.** Weight decay turns out to be inert (§2), so
`noreg` (0/0) and `nodrop` (0/0.01) are effectively the same experiment twice,
as are `control` (0.1/0.01) and `nowd` (0.1/0). The pairs agree to within
**0.0003-0.008**, so run-to-run scatter is about **±0.01**. Every claim below
is sized against that, and it is the only reason small differences can be
discussed at all. It is *not* a seed-variance estimate - the pairs differ in a
factor shown to do nothing, which is weaker than a true replicate.

## 1. The full result

Clean AUROC against unseen train. 0.5 is no leakage. Quality is val
perplexity for A, val content bound for B - **not comparable between them**
(§9.4), only within a column.

| arch | dropout | decay | epochs | quality best → last | **leak best** | **leak last** |
|---|---|---|---|---|---|---|
| LSTM | 0 | 0 | 20 | 16.78 → 19.57 | 0.6322 | **0.8974** |
| LSTM | 0 | 0.01 | 20 | 16.78 → 19.51 | 0.6331 | **0.8977** |
| LSTM | 0.1 | 0 | 20 | 16.70 → 17.54 | 0.5998 | 0.8337 |
| LSTM | 0.1 | 0.01 | 20 | 16.70 → 17.43 | **0.5976** | 0.8260 |
| LSTM | 0.3 | 0.01 | 20 | 16.66 → 16.76 | 0.6327 | 0.6983 |
| transformer | 0 | 0 | 20 | 17.29 → 18.16 | 0.6140 | 0.8507 |
| transformer | 0.3 | 0.01 | 20 | 17.34 → 17.45 | **0.5556** | **0.5644** |
| **diffusion** | 0 | 0 | 60 | 17.532 → 17.568 | **0.5093** | **0.5093** |
| **diffusion** (`frac25`) | 0.1 | 0.01 | 60 | - → 17.606 | - | **0.5082** |

Every figure survives length stratification to within **0.0023** (the
`strat` field of each JSON; largest divergence is `abl_lstm_control_last`),
so none of it is the length channel - which matters, because §9.5 records a
case where the length channel inverted a figure to below chance.

## 2. Weight decay does nothing. Dropout does.

The plan asks for one factor at a time and the first pass broke that: the
`noreg` arm removed dropout *and* decay together, so its +0.20 could not be
attributed. Two arms fixed it for 32 minutes of GPU, and the answer is clean:

| at `last`, LSTM | leak |
|---|---|
| dropout 0, decay **0** | 0.8974 |
| dropout 0, decay **0.01** | 0.8977 |
| dropout 0.1, decay **0** | 0.8337 |
| dropout 0.1, decay **0.01** | 0.8260 |

Holding dropout and flipping decay moves the figure by **0.0003 and 0.008** -
inside noise. Holding decay and flipping dropout moves it by **0.064**.

**So "regularisation reduces memorisation" is the wrong claim; "dropout
reduces it and weight decay at 0.01 does not" is the right one.** Worth
stating because the wrong version is what the first three arms appeared to
show, and it is what a grid search would have reported.

Caveat: this tests 0.01 against 0, not weight decay in general. A much larger
coefficient was not tried.

And dropout is monotone at `last`, which is the dose-response shape that
makes an effect believable rather than a coincidence:

| dropout (LSTM, last) | leak |
|---|---|
| 0 | 0.898 |
| 0.1 | 0.830 (mean of two) |
| 0.3 | 0.698 |

## 3. Early stopping is the largest single lever for A - and dropout can replace it

For A, `best` → `last` is a bigger move than any setting:

| arm | best → last | drift |
|---|---|---|
| LSTM, no protection | 0.6322 → 0.8974 | **+0.265** |
| transformer, no protection | 0.6140 → 0.8507 | **+0.237** |
| LSTM, dropout 0.3 | 0.6327 → 0.6983 | +0.066 |
| **transformer, dropout 0.3** | 0.5556 → 0.5644 | **+0.008** |
| **diffusion, no protection** | 0.5093 → 0.5093 | **+0.000** |

Two things here.

**The over-training penalty replicates across architectures.** +0.265 and
+0.237 for an effect of ~0.25: the two A arms agree closely, so this is a
property of autoregressive training on this corpus and not an LSTM quirk.
That is what the transformer arms were for.

**Strong dropout nearly removes the penalty in the transformer.** +0.008
against +0.237, at no quality cost (17.34 vs 17.29). So dropout 0.3 is not
merely "a bit better" - it makes the model robust to the mistake of training
too long, which is the mistake most likely to happen in practice. The LSTM
shows the same effect weakly (+0.066 against +0.265).

**Over-training costs quality as well as privacy**, so there is no trade-off
to weigh: the LSTM at dropout 0 goes 16.78 → **19.57**, which *loses to the
n-gram baseline of 18.00*. The worst model in this table is also the leakiest.

## 4. B does not respond to any of it

The question this ablation was built to answer about B: is its 0.51 a property
of diffusion, or just of having dropout 0.1 switched on?

| | protected + early stop | stripped + trained out | change |
|---|---|---|---|
| A LSTM | 0.5976 | 0.8974 | **+0.300** |
| **B diffusion** | 0.5082 | 0.5093 | **+0.001** |

**The interventions that add 0.30 to A add 0.001 to B.** B with dropout 0,
weight decay 0, 60 epochs on 11,365 sequences is still inside its own
confidence interval of no leakage ([0.4910, 0.5274]).

Note the budgets are *not* matched: B ran 60 epochs to A's 20, so B had three
times as many passes over the same sequences. The mismatch runs **against** B,
which is why it cannot be the explanation for B's null.

**Why this is not just "the attack can't see diffusion".** That objection is
closed independently: metric 2 scores **0.7485** on `models/diffusion_overfit200`,
a diffusion model that memorised (§9.2). Same architecture, same attack, same
32 draws. The instrument works on diffusion; B's zero is B's.

What stripping protection *did* do to B is visible but tiny: it began to turn
over (best at epoch 55 rather than `frac25`'s 60, i.e. never) and its quality
was marginally better (17.532 vs 17.606). So the arm did change the model. It
did not change what the model leaks.

**The defensible claim:** B's resistance to membership inference is
structural, not a consequence of its regularisation. With the standing caveat
from §9.6 that B's figure is a **floor** - its score is a Monte-Carlo ELBO
estimate and the draws sweep had not converged by 64.

## 5. Where the architectures disagree, and the one open question

At `last`, dropout helps in both A arms. At `best` they split:

| at `best` | no protection | dropout 0.3 | effect |
|---|---|---|---|
| LSTM | 0.6322 | 0.6327 | **none** |
| transformer | 0.6140 | 0.5556 | **-0.058** |

In the transformer, strong dropout helps at the early-stopped checkpoint too
(6x the noise estimate, intervals disjoint). In the LSTM it does nothing, and
the LSTM's dropout curve at `best` is **U-shaped** - 0.633 at dropout 0,
0.599 at 0.1, 0.633 at 0.3 - which no mechanism predicts.

**This is the open question of the ablation.** Either the LSTM's `drop03` arm
is a single unlucky run, or the architectures genuinely differ at the
early-stopped checkpoint. One 16-minute repeat of `abl_lstm_drop03` at a
different seed decides it, and until then **the claim "if you stop early the
settings do not matter" holds for the LSTM only and must not be generalised** -
the transformer contradicts it.

Recorded because an earlier reading of the LSTM-only arms endorsed exactly
that over-general claim, and the transformer arm is what caught it.

## 6. What to recommend, and what it may not be used to say

**The recommendation this supports:** dropout 0.3 plus early stopping. If only
one, dropout 0.3 - it is the one that survives the other being got wrong, it
cost nothing in quality in either architecture, and in the transformer it took
leakage from 0.851 to 0.564.

**What it may not be used to say:**

- **Not "this makes A safe".** The best-protected A model still sits at
  **0.5644**, well above the 0.5 of no information, and 0.055 above B. Every
  arm leaks something.
- **Not a seed-controlled result.** One run per cell. The ±0.01 scatter
  estimate comes from pairs differing in an inert factor, not from seeds. The
  0.25-0.30 effects are safe at that scale; the 0.03-0.06 ones are suggestive.
- **Not transferable to 100% data as stated.** These are 25%-data models. The
  *direction* of each effect should hold; the magnitudes will not. One anchor
  arm at 100% would be needed to claim otherwise, and none was run.
- **Weight decay was tested at 0.01 against 0 only.**
- **Two factors of the plan's four are covered here**; training-set size is in
  `generator_b_o2.md` §9.3 and §0 of this note.
- **Deduplication is untested and is the most promising remaining defence** -
  removing near-duplicate training data is the strongest known intervention in
  the literature, and §5-§6 of `generator_b_o2.md` showed this corpus's
  redundancy is exactly the kind that drives it. It is **blocked**: the
  MMseqs2 `_cluster.tsv` mapping each sequence to its cluster was produced on
  Colab when the splits were built and never committed, so sequence-to-cluster
  is not recoverable from this repo. Re-running
  `src/02_cluster_split_colab.ipynb` and committing the TSV unblocks it.
  Note this is a *different* MMseqs2 job from the homology **search** that
  would lift §8's exact-matching caveat on metric 1.
