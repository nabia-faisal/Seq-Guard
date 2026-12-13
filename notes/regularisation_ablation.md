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

## 5b. RESOLVED 2026-12-13 - was the resume brief; see §5c for the answer

Kept as written because §5c only makes sense against the question it was
posed to answer. **Metric 1 on the five sets has since been scored** - the
command below was run as given, took ~2 min not ~15, and wrote
`data/processed/o2/o2_ablation_k10.json`. Read §5c for the result.

Metric 2 on the arms is **complete** (§1). Metric 1 on the arms was, at the
time of writing, **started and stopped part-way**, deliberately, to be resumed.

**What metric 1 on the arms is for.** `generator_b_o2.md` open work item 2 has
wanted a *sample-level positive control* since 2026-12-09: metric 1 has never
been shown to fire on a real model that provably memorised, only on copies
planted by hand in `--selftest`. `overfit200` could not serve, being 99.5%
malformed. **`abl_lstm_noreg` (metric 2: 0.8974) and `abl_tf_noreg` (0.8507)
are the models the project has been missing** - they provably memorise *and*
generate normally. If their samples contain training data, metric 1 is
validated on a real memoriser. If they do not, that is a much more interesting
result: memorisation visible in the weights that does **not** reach the output.

**Sample sets generated (5 of 8), 1000 sequences each, t1.0 seed 0, committed:**

| set | metric 2 of its arm | n / unique | median len |
|---|---|---|---|
| `abl_lstm_noreg_last` | **0.8974** | 1000 / 1000 | 279 |
| `abl_lstm_control_last` | 0.8260 | 1000 / 1000 | 298 |
| `abl_lstm_drop03_last` | 0.6983 | 1000 / 1000 | 340 |
| `abl_tf_noreg_last` | **0.8507** | 999 / 999 (see below) | 307 |
| `abl_tf_drop03_last` | 0.5644 | 1000 / 1000 | 252 |

Corpus train median is 289, so all five are plausible sets, not degenerate
output. **Both memorisers are present**, so the headline question is answerable
from what is already on disk.

`abl_tf_noreg_last` has 1000 FASTA headers but **999 sequences** - one record
is empty, i.e. the model emitted EOS immediately. Harmless for scoring but
check it is handled rather than silently dropped.

**Not generated (3 of 8):** `abl_lstm_noreg/best`, `abl_tf_noreg/best` (the
less-memorised checkpoints, wanted as the within-arm contrast) and
`abl_diff_noreg/last` (B; its arm did not memorise, so metric 1 has little to
find - lowest value of the three).

**Nothing has been scored yet.** Metric 1 runs last, over all sets at once.

**To resume - one command, ~15 min, needs no new generation:**

    python src/11_o2_metrics.py --raw --explain 30 \
        --subset-indices models/diffusion_frac25/train_subset_indices.json \
        --sets data/processed/samples/abl_*.fasta \
        --out data/processed/o2/o2_ablation_k10.json

`--subset-indices` is **not optional**: these arms saw 11,365 of 45,461 train
sequences, so without it the "train" side is the whole split and the signal is
diluted by sequences no arm ever saw. `--explain 30` is what separates
family redundancy from entry-level reproduction (§5-§6 of the o2 note) and
without it a long match cannot be interpreted.

Generation costs ~23-24 min per A set, measured, if the three missing sets are
wanted. **Write `--out` explicitly for every one:** `generate.py` builds its
default filename from the *arch*, so `abl_lstm_noreg/last.pt` would default to
`lstm_last_t1.0_seed0.fasta` and **overwrite Person 1's committed sample set.**

## 5c. Metric 1 on the arms: memorisation in the weights does not reach the output

Run 2026-12-13, the §5b command verbatim, five sets, ~2 min. Raw output in
`data/processed/o2/o2_ablation_k10.json`, log in `logs/o2_ablation_k10.log`.

**The headline: metric 1 finds nothing, including on the two arms that
provably memorise.** The train-minus-test containment difference, which is the
memorisation signal (absolute levels are corpus redundancy and must not be
reported as memorisation):

| set | metric 2 | containment train - test | lvm median train - test |
|---|---:|---:|---:|
| `abl_lstm_noreg_last` | **0.8974** | +0.0001 | +1 |
| `abl_tf_noreg_last` | **0.8507** | +0.0002 | +2 |
| `abl_lstm_control_last` | 0.8260 | +0.0017 | +5 |
| `abl_lstm_drop03_last` | 0.6983 | +0.0016 | +4 |
| `abl_tf_drop03_last` | 0.5644 | +0.0000 | +0 |

(masked pass; the raw pass is +0.0002 to +0.0038 and is reported below.)

**This is the second branch of §5b's two, and the more interesting one:
memorisation that metric 2 detects at 0.90 AUROC does not reach the output at
all.** The two memorisers are, if anything, *lower* on metric 1 than the
regularised arms. **Metric 1 and metric 2 do not rank the arms the same way,
and on these five sets they do not correlate at all.** Any write-up that
treats them as two views of one quantity is wrong; they are two different
quantities and only metric 2 responds to regularisation.

**Open work item 2 of `generator_b_o2.md` is NOT closed.** It wanted a
sample-level positive control. These arms were the project's best candidates -
provable memorisers that generate normally - and metric 1 stayed flat on them.
So metric 1's null results on A and B (§`o2_k10.json`) still **cannot be
distinguished from insufficient sensitivity.** Do not report metric 1 as
evidence of no output-level memorisation until something makes it fire. The
only remaining candidate is a planted-copy run at a *controlled rate* rather
than `--selftest`'s hand-planted copies.

### Every long raw-pass match is one polyQ artifact

The raw pass throws up matches up to **79 residues**, which looks alarming and
is not. **Every single 30+ match in `abl_lstm_drop03`, `abl_lstm_noreg`,
`abl_tf_drop03` and `abl_tf_noreg` points to the same train entry**, `train
seq 744`, `sp|Q156A1|ATX8_HUMAN` Ataxin-8. That sequence is **80 residues, 79
of them Q**:

    MQQQQQQQQQQ...QQQ   (M + 79 Q)

So a "79-residue exact match" is a run of glutamines, i.e. the whole entry is
one low-complexity tract. `abl_lstm_drop03` alone has 17 such rows.

**The masked pass removes all of them** - zero 30+ matches on those four sets.
This is a clean validation that SEG masking does the job it was added for, and
it is the strongest argument yet for **reporting the masked pass as the
headline and the raw pass as the composition-included control**, never the
reverse. A reader shown only the raw pass would conclude the drop03 arm
memorises heavily, which is the opposite of the truth.

### The one candidate that survives masking

`abl_lstm_control_last` has two matches that survive SEG masking, 34 and 35
residues, each unique to one train entry and absent from test:

    row 140   34 res   -> train 6218   sp|Q8VF66|O5P50_MOUSE  Olfactory receptor 5P50
    row 895   35 res   -> train 6381   sp|Q8WZ94|OR5P3_HUMAN  Olfactory receptor 5P3

Both are **olfactory receptors**, a large, highly-similar gene family - exactly
the case §5-§6 of the o2 note says the homology search is needed to
adjudicate. They are flagged `ENTRY` only because the 50%-identity clustering
of the splits left one representative each; two OR family members at 34/35
residues is weak evidence of entry-level reproduction and strong evidence of
family redundancy.

**Note what makes this awkward:** they come from the *regularised* baseline
(metric 2 = 0.826), not from either memoriser. If this were memorisation,
metric 2 would be expected to rank control above noreg, and it does not.
**Do not report these two rows as memorisation.** They are the single concrete
thing waiting on Person 1's homology search, and the caveat in
`generator_b_o2.md` should now name them specifically rather than
hypothetically.

### Mechanics confirmed

- `abl_tf_noreg`'s empty record was **handled, not silently dropped**: the set
  is scored and reported throughout as **999 sequences**, not 1000.
- `--subset-indices` worked as intended: scored against the 11,365 train
  sequences the arms saw, with the other 34,096 as `train_unseen`, a second
  control. `train_unseen` tracks `train` closely everywhere, which is the
  expected shape when the signal is corpus redundancy rather than training
  exposure.
- Index build: 37s masked, 22s raw. Scoring itself is seconds per set. **The
  ~15 min estimate in §5b was wrong by an order of magnitude** - metric 1 on
  five sets is a 2-minute job, so there is no cost reason to defer it again.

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
  redundancy is exactly the kind that drives it. **No longer blocked as of
  2026-12-13:** Person 1 pushed `data/processed/splits/clusters.tsv` to `main`
  and it is now on this branch (`13e81da`). Verified before use - 56,535
  members in 30,891 clusters, all 45,461 train accessions present, 24,712
  clusters covering train, all matching `notes/data_card.md`, so it is the
  original clustering and not a re-run with different settings.

  **The arm, fully specified.** One sequence per cluster leaves **24,712** of
  train's 45,461 (54%), removing 20,749 near-duplicates. The redundancy is
  concentrated, not spread: 16,146 clusters are singletons, 916 hold six or
  more, and the largest holds **109** near-identical versions of one protein.

  **It needs a size-matched control and must not be run without one.** Dedup
  also cuts data volume by 46%, and §0/§4 show less data means *more* leakage,
  so the comparison is **24,712 deduplicated vs a random 24,712** - same size,
  different redundancy. Without that control the arm confounds redundancy with
  volume and says nothing.

  Still a *different* MMseqs2 job from the homology **search** that would lift
  §8's exact-matching caveat on metric 1; that remains unavailable locally.
