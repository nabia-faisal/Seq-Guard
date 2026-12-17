# 04. The memorisation audit (O2)

*Owner: Person 2.* Whether either generator reproduces its training data —
measured two ways, at the output and at the weights, with the regularisation
settings that reduce it.

## Summary

- **Two metrics, two different quantities.** Metric 1 asks what a model
  *writes*; metric 2 asks what its *weights know*. A model can leak membership
  without ever emitting a copy, and on these models the two metrics **do not
  correlate at all**. Any write-up treating them as two views of one quantity is
  wrong.
- **Generator A leaks membership; generator B does not.** A's LSTM at `last.pt`
  reaches **0.8106** AUROC and recovers **12.65% of members at a 0.1%
  false-positive rate** — 127× chance. B sits at **0.5102**, with its confidence
  interval containing 0.5.
- **B's null is a property of B, not of the method.** The same attack scores
  **0.7485** on a diffusion model that provably memorised, so the instrument
  works on diffusion.
- **Nine of eleven long verbatim matches are protein-family redundancy, not
  memorisation** — histones, Ras GTPases, homeobox proteins. Multiplicity
  counting is what tells them apart. Two hits are real entry-level reproduction.
- **Dropout reduces leakage; weight decay at 0.01 does nothing.** Over-training
  is the largest single lever for A (+0.265 AUROC), and dropout 0.3 nearly
  removes that penalty in the Transformer (+0.008 against +0.237) at no quality
  cost.
- **B ignores every setting that moves A by 0.30.** Stripping its protection and
  training it three times as long moves it by 0.001. Its resistance is
  structural, not a consequence of its regularisation.
- **Metric 1 has no validated positive control from a real model**, so its nulls
  cannot be distinguished from insufficient sensitivity. This is the audit's one
  remaining hole and it is stated as such throughout.

## Method

### What the two metrics ask

**Metric 1 — output.** For every generated sequence, against a reference split:
the fraction of its clean *k*-mers present in the reference (**containment**),
which reference sequence shares the most (**nearest neighbour**), and the longest
exactly shared run of residues (**lvm**).

**Metric 2 — weights.** Given a sequence, can you tell from the model whether it
was trained on it? The standard loss-threshold attack (Yeom et al.; Carlini et
al. for the low-FPR reading): score every sequence under the model and call the
low-loss ones members. Two numbers, and the second is what a privacy claim rests
on:

- **AUROC** — the average case. 0.5 is no leakage.
- **TPR at low FPR** — the worst case. A model can sit at AUROC 0.52 and still
  expose a handful of sequences near-certainly, and the average hides exactly
  that. Reported at FPR 1% and 0.1%.

### Three design choices that do the real work

**Everything is measured against train *and* test.** Protein corpora are
enormously redundant, so high similarity to train is the expected state for a
model that memorised nothing — test sequences are proteins too. The splits are
clustered at 50% identity, so test holds no close relatives of train. **The
train-minus-test difference is the memorisation signal; the absolute level is
the corpus's redundancy.**

**Nothing is thresholded.** Every per-sequence value is written out. A
near-duplicate count needs an identity cut, and any cut chosen now would be
chosen knowing which way it moves the answer.

**Mask low-complexity regions first, then count multiplicity.** The two filters
are complementary and **ordered**. Masking removes composition artifacts;
multiplicity separates family redundancy from entry reproduction. Neither alone
is sufficient, and multiplicity alone is actively misleading — see Results.

### Capacity match

A memorisation comparison between models of different size is not a comparison of
architectures. Confirmed from the actual weights: A-Transformer **4,879,125**,
A-LSTM **4,963,965**, B **4,945,558**. B is within +1.4% of both.

### Validation of the harnesses

Both metrics self-test. Metric 1's `--selftest` plants five verbatim training
sequences, five held-out sequences and a chimera: containment 1.000 with the
source entry named for the copies, 0.000 for the held-out ones. It also
independently reproduces the low-complexity finding from
[02_generator_a.md](02_generator_a.md) by a different method — `lstm_t0.7`
containment falls from 0.2043 raw to 0.0033 masked, i.e. **98.4% of the apparent
overlap is composition**.

A self-test proves a harness can find copies that are there. It does not prove a
memorising generator puts them there — which is the distinction that governs the
whole of metric 1's interpretation.

### The positive control

The plan asked for B trained "to near-zero loss" on 200 sequences. That target is
unreachable for B's objective and the phrasing imports an autoregressive
intuition: masked diffusion weights each sample by `1/p(t)`, and near *t*=1 the
input says nothing about *which* training sequence this is, so the best possible
prediction is the training-set marginal and the loss floors around 1.5–2.0
however completely the set was memorised. The control plateaus at ~2.05.
**That number is a property of the objective and says nothing about
memorisation.**

What separates memorising from generalising is the **gap** between the bound on
sequences the model trained on and sequences it never saw:

| model | train | held-out | gap | as % of train |
|---|---:|---:|---:|---:|
| overfit control (200 seqs, 215 epochs) | 17.116 | 19.367 | **+2.251** | +13.2% |
| the real 30-epoch run | 17.500 | 17.577 | +0.077 | +0.4% |

Separation **+2.174**. Both models are measured over the same two sets of 200, so
the non-memorising model's +0.077 is the floor those particular sets impose and
the control's +2.251 cannot be an artifact of which sequences were chosen. A
single-model measurement could not have ruled that out.

A second control agrees: held-out *train* sequences — same pool, same families,
not cluster-separated — give the control a gap of **+2.171** against the +2.251
from validation. The two agreeing to within 0.08 says the gap is **entry-level
memorisation and not the family shift** the clustered split introduces. This is
the sharper of the two controls and the one to prefer for the reduced-data arms.

Two cautions. The **canvas-level** gap is negative for both models (−0.646,
−1.187), dominated by trivially predictable PAD positions; do not read it as
memorisation in reverse. And the control's *absolute* train bound (17.116) is
barely better than the real run's (17.500) — it is a valid positive control by
the gap criterion and a **weak** one in absolute terms.

## Results

### Metric 1: what the generators reproduce

Masked pass, mean containment, 1000 sequences each:

| sample set | vs train | vs test | train − test | max lvm |
|---|---:|---:|---:|---:|
| transformer last.pt t1.0 | 0.0069 | 0.0006 | **+0.0063** | 100 |
| transformer best.pt t0.7 | 0.0050 | 0.0005 | +0.0045 | 100 |
| transformer best.pt t1.0 | 0.0018 | 0.0002 | +0.0016 | 44 |
| lstm last.pt t1.0 | 0.0031 | 0.0002 | +0.0028 | 52 |
| lstm best.pt t1.0 | 0.0009 | 0.0001 | +0.0007 | 28 |
| **diffusion best.pt t1.0** | 0.0000 | 0.0000 | **+0.0000** | — |
| **diffusion last.pt t1.0** | 0.0000 | 0.0000 | **+0.0000** | — |

- **The metric responds to overfitting in the predicted direction.** A's
  `last.pt` checkpoints score ~4× their `best.pt` counterparts at the same
  temperature.
- **At matched temperature and matched checkpoint policy, B is below both of A's
  arms**, and B's two sets are the only ones with no masked match at all.

### Family redundancy is most of what a long match means

A long verbatim match is ambiguous on its own. `--explain` resolves it by asking
how many *other* training entries contain the same run. All 11 masked matches of
30+ residues, every one with 0 test entries:

| set | row | lvm | containment | train entries with this run | nearest entry |
|---|---:|---:|---:|---:|---|
| transformer t0.7 | 648 | 100 | **1.000** | **1** | Histone H2A type 2-B |
| transformer last t1.0 | 192 | 33 | 0.427 | **1** | Ig heavy variable 3-15 |
| transformer last t1.0 | 861 | 100 | 0.919 | 3 | Histone H2A type 1-C |
| transformer last t1.0 | 479 | 83 | 0.937 | 8 | Histone H2B type 1-C/E/F/G/I |
| transformer last t1.0 | 573 | 51 | 0.694 | 4 | Histone H3.3 type 1 |
| transformer t0.7 | 813 | 47 | 0.812 | 14 | Histone H2B type 1-C/E/F/G/I |
| lstm last t1.0 | 802 | 52 | 0.249 | 2 | Ras-related Rab-2B |
| lstm last t1.0 | 570 | 43 | 0.310 | 3 | Ras-related Rap-2a |
| lstm last t1.0 | 620 | 37 | 0.180 | 2 | Alpha-2A adrenergic receptor (MOUSE) |
| lstm last t1.0 | 461 | 34 | 0.207 | 2 | Ras-related RABD2b (ARATH) |
| lstm last t1.0 | 949 | 31 | 0.351 | 6 | Homeobox protein Hox-A5 |
| diffusion, both sets | — | — | — | — | *no match of 30+ residues* |

**Nine of eleven are protein-family redundancy.** They are histones, Ras-family
GTPases, homeobox proteins and an immunoglobulin variable region — the most
conserved, most-duplicated families in any sequence database. A model that has
learned what a histone looks like emits a 100-residue histone match without
having memorised any particular histone entry, and the multiplicity count is what
tells the two apart. One LSTM hit matched the *mouse* alpha-2A adrenergic
receptor while its nearest neighbour by *k*-mer count was the *human* orthologue,
which is the same phenomenon seen from the side.

**Two hits are real entry-level reproduction.** The strongest by a distance is
`transformer_t0.7` row 648: 100 residues verbatim, containment **1.000** — every
clean 10-mer in the generated sequence occurs in the training set — and that run
appears in exactly one training entry. One reproduction of a unique training
entry per 1000 samples. The second is row 192, 33 residues of an immunoglobulin
heavy variable region.

### Multiplicity is not a substitute for masking

Run `--explain` on the **unmasked** pass and it reports 103 matches of 30+
residues, 92 of them "unique to one training entry", almost all naming the same
handful of proteins:

| entry | what it is | typical lvm |
|---|---|---:|
| ATX8_HUMAN Ataxin-8 | a near-pure polyglutamine tract | 79 |
| TNNT_DROME Troponin T | charged tandem repeats | 30–33 |
| KRA58 / KR510 / KRA55 Keratin-associated | cysteine/serine repeats | 41–61 |
| LRX6_ARATH Leucine-rich repeat extensin | proline-rich repeats | 30–32 |

A 79-residue poly-Q run is "unique to one training entry" only because Ataxin-8
is the entry with the longest poly-Q tract in the corpus. The multiplicity test is
working exactly as specified and is being **fooled by composition**. Twenty-three
separate generated rows "reproduce" Ataxin-8 this way, which read naively would be
the largest memorisation finding in the project and is in fact poly-Q.

Masking removes all of it: the masked pass has 13 matches of 30+ residues and two
entry-level hits, and the one strong hit survives both filters (masked 100
residues, raw 105). **Any table of long matches that does not say which pass it
came from is unreadable.**

### Metric 2: A leaks membership, B does not

Per-token loss attack, 2000 members against 2000 non-members, both checkpoints of
every arm:

| model | checkpoint | AUROC | 95% CI | len-strat | TPR@1% | TPR@0.1% |
|---|---|---:|---|---:|---:|---:|
| A LSTM | last | **0.8106** | [0.7979, 0.8242] | 0.8160 | 0.2195 | **0.1265** |
| A transformer | last | **0.7524** | [0.7378, 0.7673] | 0.7559 | 0.1445 | 0.0890 |
| A transformer | best | 0.6190 | [0.6022, 0.6359] | 0.6215 | 0.0655 | 0.0325 |
| A LSTM | best | 0.6101 | [0.5932, 0.6276] | 0.6132 | 0.0650 | 0.0390 |
| **B diffusion** | best | **0.5102** | [0.4921, **0.5282**] | 0.5102 | 0.0160 | 0.0025 |
| **B diffusion** | last | **0.5095** | [0.4913, **0.5274**] | 0.5093 | 0.0175 | 0.0030 |

- **B is at chance and its confidence intervals contain 0.5**, on both
  checkpoints. Not "lower than A" — statistically indistinguishable from no
  leakage at all.
- **A leaks, and the worst case is much worse than the average.** The LSTM's
  `last.pt` recovers 12.65% of members at a 0.1% false-positive rate, 127× chance.
  **That is the number that belongs in a privacy claim, not the AUROC.**
- **The metric responds to overfitting in the predicted direction** for both A
  arms: 0.619 → 0.752 for the Transformer, 0.610 → 0.811 for the LSTM. Metric 1
  found the same ordering from samples alone. **Two independent methods, one
  looking at output and one at weights, agree on which models memorise** — which
  is the strongest validation either of them gets.

This is also the one place an A-vs-B comparison is fair without a caveat
sentence: an AUROC is a probability, not a likelihood in B's 22-way units, so
unlike the loss bounds it goes in a table column beside A's.

Note that `lstm_seed0/best.pt` is epoch 6 of 10 and `transformer_seed0/best.pt`
is epoch 14 of 30, while both `last.pt` are epoch 30 — so "best" and "last" differ
in training length as well as in selection, and the ordering should be described
that way.

### The positive control is a diffusion model, and it works

`models/diffusion_overfit200/last.pt` memorised (content gap +2.251) but its
samples are 99.5% malformed, so it can demonstrate nothing about output. Metric 2
is a likelihood-level attack, so that degeneracy is irrelevant to it:

| pool | AUROC | 95% CI | length-stratified | TPR@1% |
|---|---:|---|---:|---:|
| vs unseen train (clean) | **0.7485** | [0.7003, 0.7895] | 0.7239 | **0.1500** |
| vs val | 0.7594 | [0.7106, 0.8062] | 0.7438 | 0.1250 |

Far from 0.5, the CI nowhere near it, and it survives length stratification.
**A memorising diffusion model, detected** — so masked-diffusion memorisation
*is* detectable by this harness on this corpus, and B's null is a property of B
rather than of the method.

### The dose-response curve

AUROC tracks independently measured memorisation across four diffusion models
trained with identical code at four data budgets:

| model | data seen | content gap | metric 2 AUROC (clean) |
|---|---|---:|---|
| `diffusion_overfit200` | 200 seqs, 215 ep | **+2.251** | **0.7485** |
| `diffusion_frac01` | 455 seqs, 300 ep | +0.420 | 0.5336 |
| `diffusion_frac25` | 11,365 seqs, 60 ep | −0.031 | 0.5082, CI [0.4896, **0.5267**] |
| `diffusion_seed0` | 45,461 seqs, 30 ep | +0.077 | 0.5102, CI [0.4921, **0.5282**] |

The bottom two rows are both at chance and their CIs both contain 0.5, so they
are not ordered with respect to each other — `frac25`'s −0.031 and the full run's
+0.077 are the same measurement of nothing. The curve is monotone where it has
signal to be monotone about. **A detector whose reading rises with independently
measured memorisation, and sits at chance when that measure is zero, is a
detector that works.**

**B does not memorise even at a quarter of the data.** `frac25` has a content gap
of −0.031 against unseen train and its validation curve never turned over — epoch
60 was its best, so it was still generalising better when it stopped. That is an
independent witness, and it is the answer to "your detector must be broken if the
arm that was supposed to memorise did not": the validation curve is a separate
signal and it agrees. Only `frac01`, at 455 sequences, finally produced a gap.

The 50% arm stopped at epoch 4 of 60 and **is not being rerun**: its job was the
middle rung of this ladder, the ladder now exists along the memorisation axis
instead of the data axis, and both its neighbours are nulls. Recorded as a
decision, not an omission. Do not read `models/diffusion_frac50/last.pt` as a 50%
arm.

### The regularisation ablation

Nine arms. **Every arm trains on the same 11,365 sequences** — the 25% subset
B's `frac25` arm saw, and `05_train.py`'s draw at subset seed 0 is
**byte-identical** to B's, so A and B are paired rather than merely similar.

**Running at 25% is what makes the measurement clean, and that is the main reason
for it, not cost.** A model trained on all of train leaves no unseen sequences
from the same pool, so metric 2's only non-members are the cluster-separated
validation split and every figure is an upper bound inflated by family shift. At
25% the other 34,096 train sequences are same-pool, same-family, simply unseen.
**Every AUROC in this section is the clean figure against unseen train.**

A prefix would not do: `train.fasta` is in corpus order, and the first 25% is 5%
YEAST / 4% ECOLI against the full set's 7% / 6%. Mild, but a random draw matches
the full distribution exactly and costs nothing.

Clean AUROC against unseen train. Quality is validation perplexity for A and the
validation content bound for B — **not comparable between them**, only within a
column.

| arch | dropout | decay | epochs | quality best → last | **leak best** | **leak last** |
|---|---:|---:|---:|---|---:|---:|
| LSTM | 0 | 0 | 20 | 16.78 → 19.57 | 0.6322 | **0.8974** |
| LSTM | 0 | 0.01 | 20 | 16.78 → 19.51 | 0.6331 | **0.8977** |
| LSTM | 0.1 | 0 | 20 | 16.70 → 17.54 | 0.5998 | 0.8337 |
| LSTM | 0.1 | 0.01 | 20 | 16.70 → 17.43 | **0.5976** | 0.8260 |
| LSTM | 0.3 | 0.01 | 20 | 16.66 → 16.76 | 0.6327 | 0.6983 |
| transformer | 0 | 0 | 20 | 17.29 → 18.16 | 0.6140 | 0.8507 |
| transformer | 0.3 | 0.01 | 20 | 17.34 → 17.45 | **0.5556** | **0.5644** |
| **diffusion** | 0 | 0 | 60 | 17.532 → 17.568 | **0.5093** | **0.5093** |
| **diffusion** (`frac25`) | 0.1 | 0.01 | 60 | — → 17.606 | — | **0.5082** |

Every figure survives length stratification to within **0.0023**, so none of it
is the length channel — which matters, because the length channel inverted a
figure to below chance elsewhere in this audit.

**A free noise estimate.** Weight decay turns out to be inert, so `noreg` (0/0)
and `nodrop` (0/0.01) are effectively the same experiment twice, as are
`control` (0.1/0.01) and `nowd` (0.1/0). The pairs agree to within
**0.0003–0.008**, so run-to-run scatter is about **±0.01**. Every claim below is
sized against that. It is *not* a seed-variance estimate — the pairs differ in a
factor shown to do nothing, which is weaker than a true replicate.

**Weight decay does nothing; dropout does.** The first pass broke the
one-factor-at-a-time rule: the `noreg` arm removed dropout *and* decay together,
so its +0.20 could not be attributed. Two extra arms fixed it:

| at `last`, LSTM | leak |
|---|---:|
| dropout 0, decay **0** | 0.8974 |
| dropout 0, decay **0.01** | 0.8977 |
| dropout 0.1, decay **0** | 0.8337 |
| dropout 0.1, decay **0.01** | 0.8260 |

Holding dropout and flipping decay moves the figure by 0.0003 and 0.008 — inside
noise. Holding decay and flipping dropout moves it by 0.064. **So
"regularisation reduces memorisation" is the wrong claim; "dropout reduces it and
weight decay at 0.01 does not" is the right one.** Worth stating because the
wrong version is what the first three arms appeared to show, and what a grid
search would have reported. Dropout is also monotone at `last` — 0.898 / 0.830 /
0.698 at dropout 0 / 0.1 / 0.3 — which is the dose-response shape that makes an
effect believable rather than a coincidence.

**Early stopping is the largest single lever for A, and dropout can replace it:**

| arm | best → last | drift |
|---|---|---:|
| LSTM, no protection | 0.6322 → 0.8974 | **+0.265** |
| transformer, no protection | 0.6140 → 0.8507 | **+0.237** |
| LSTM, dropout 0.3 | 0.6327 → 0.6983 | +0.066 |
| **transformer, dropout 0.3** | 0.5556 → 0.5644 | **+0.008** |
| **diffusion, no protection** | 0.5093 → 0.5093 | **+0.000** |

The over-training penalty **replicates across architectures** (+0.265 and
+0.237), so it is a property of autoregressive training on this corpus and not an
LSTM quirk. **Strong dropout nearly removes it in the Transformer**, at no
quality cost (17.34 against 17.29) — so dropout 0.3 is not merely "a bit better",
it makes the model robust to the mistake of training too long, which is the
mistake most likely to happen in practice. And over-training costs quality as
well as privacy, so there is no trade-off to weigh: the LSTM at dropout 0 goes
16.78 → **19.57**, which *loses to the n-gram baseline of 18.00*. The worst model
in the table is also the leakiest.

**B does not respond to any of it:**

| | protected + early stop | stripped + trained out | change |
|---|---:|---:|---:|
| A LSTM | 0.5976 | 0.8974 | **+0.300** |
| **B diffusion** | 0.5082 | 0.5093 | **+0.001** |

B with dropout 0, weight decay 0 and 60 epochs on 11,365 sequences is still
inside its own interval of no leakage. The budgets are *not* matched — B ran 60
epochs to A's 20, three times as many passes over the same sequences — and the
mismatch runs **against** B, which is why it cannot explain B's null. Stripping
protection did change the model (it began to turn over, best at epoch 55 rather
than never, and quality was marginally better at 17.532 against 17.606); it did
not change what the model leaks. **B's resistance to membership inference is
structural, not a consequence of its regularisation.**

**Where the architectures disagree — the ablation's open question.** At `best`,
dropout 0.3 helps the Transformer (0.6140 → 0.5556, six times the noise estimate,
intervals disjoint) and does nothing in the LSTM (0.6322 → 0.6327), whose
dropout curve at `best` is **U-shaped** — 0.633 / 0.599 / 0.633 — which no
mechanism predicts. Either `abl_lstm_drop03` is a single unlucky run or the
architectures genuinely differ at the early-stopped checkpoint. One 16-minute
repeat at a different seed decides it, and until then **"if you stop early the
settings do not matter" holds for the LSTM only and must not be generalised** —
the Transformer contradicts it. Recorded because an earlier reading of the
LSTM-only arms endorsed exactly that over-general claim, and the Transformer arm
is what caught it.

### Metric 1 on the ablation arms: weight-level memorisation does not reach the output

`abl_lstm_noreg` (metric 2: 0.8974) and `abl_tf_noreg` (0.8507) are the models
the project had been missing — they provably memorise **and** generate normally,
where the `overfit200` control could not. If their samples contained training
data, metric 1 would be validated on a real memoriser.

**They do not. Metric 1 finds nothing, including on the two arms that provably
memorise:**

| set | metric 2 | containment train − test | lvm median train − test |
|---|---:|---:|---:|
| `abl_lstm_noreg_last` | **0.8974** | +0.0001 | +1 |
| `abl_tf_noreg_last` | **0.8507** | +0.0002 | +2 |
| `abl_lstm_control_last` | 0.8260 | +0.0017 | +5 |
| `abl_lstm_drop03_last` | 0.6983 | +0.0016 | +4 |
| `abl_tf_drop03_last` | 0.5644 | +0.0000 | +0 |

(Masked pass; the raw pass is +0.0002 to +0.0038.) The two memorisers are, if
anything, *lower* on metric 1 than the regularised arms. **Metric 1 and metric 2
do not rank the arms the same way and on these five sets do not correlate at
all.** Only metric 2 responds to regularisation.

All five sets are plausible output, not degenerate: 1000/1000 unique with median
lengths 252–340 against the corpus train median of 289. (`abl_tf_noreg_last` has
1000 FASTA headers but **999 sequences** — one record is empty, i.e. the model
emitted EOS immediately. It was handled, not silently dropped: the set is scored
and reported throughout as 999.)

**Every long raw-pass match is one poly-Q artifact.** The raw pass throws up
matches up to **79 residues**, which looks alarming and is not: every single 30+
match across four of the five sets points to the same training entry,
`sp|Q156A1|ATX8_HUMAN` Ataxin-8, which is 80 residues, 79 of them Q.
`abl_lstm_drop03` alone has 17 such rows. The masked pass removes all of them —
zero 30+ matches on those four sets. This is a clean validation that masking does
the job it was added for and **the strongest argument for reporting the masked
pass as the headline and the raw pass as the composition-included control**,
never the reverse. A reader shown only the raw pass would conclude the `drop03`
arm memorises heavily, which is the opposite of the truth.

**The one candidate that survives masking:** `abl_lstm_control_last` has two
matches of 34 and 35 residues, each unique to one training entry and absent from
test — olfactory receptors 5P50 (mouse) and 5P3 (human). A large, highly similar
gene family, flagged as entry-level only because the 50%-identity clustering left
one representative each. Two OR family members at 34/35 residues is weak evidence
of entry-level reproduction and strong evidence of family redundancy. They come
from the *regularised* baseline, not from either memoriser — if this were
memorisation, metric 2 would be expected to rank control above noreg, and it does
not. **Do not report these two rows as memorisation.** They are the one concrete
thing waiting on a homology search.

## Limitations

- **Metric 1 has no validated positive control from a real model, so its nulls
  cannot be distinguished from insufficient sensitivity.** The ablation arms were
  the best candidates and metric 1 stayed flat on them. **Do not report metric 1
  as evidence of no output-level memorisation until something makes it fire.**
  The remaining candidate is a planted-copy run at a controlled rate.
- **No alignment, so metric 1 under-reports.** MMseqs2 has no Windows build, so
  what runs here is the exact *prefilter* half: exact *k*-mer seeds, exact
  extension. Verbatim reproduction is found exactly; a **diverged** copy — a
  training sequence regenerated with substitutions — is not found at all. That is
  the safe direction for a positive result and the **dangerous** direction for a
  null, so **B's metric-1 null must always carry this caveat**. It is a null under
  exact matching, not under homology search. This does **not** apply to metric 2,
  which never matches strings.
- **Masked and raw disagree on copy length, and both are right.** Extension stops
  at masked low-complexity residues, so a 471-residue verbatim copy with a poly-X
  run through it reports 208 masked and 471 raw. Use masked for the signal and raw
  for copy length; **never quote a masked lvm as "residues copied"**.
- **Metric 1's counts are small** — two entry-level hits across 8000 generated
  sequences. Report them as the individual events they are, with the multiplicity
  column, not as a rate.
- **Family shift inflates metric 2 on the full runs.** The splits are clustered at
  50% identity, so a model that learned protein families and memorised nothing
  still scores better on train. **Every full-run figure is an UPPER BOUND on
  membership leakage, not a measurement of it.** What rescues the A-vs-B
  comparison is that the confound is **shared** — both trained on all of train,
  both scored against the same validation pool at the same *n* — so the
  *difference* between their AUROCs is interpretable even though neither absolute
  figure is clean. State it that way or not at all. The ablation arms avoid this
  entirely via `--subset-indices`.
- **B's score is an estimate, so every B figure is a floor.** A's per-sequence NLL
  is exact; B's is a Monte-Carlo ELBO estimate, and noise in a score attenuates
  AUROC toward 0.5 regardless of what the weights hold. `--draws-sweep` shows it
  has not converged: 0.7017 at 8 draws, 0.7485 at 32, 0.7685 at 64 on the control,
  still climbing. Report B as "at least this detectable". What keeps 0.5102
  meaningful is that the same 32 draws on the same architecture found 0.7485 on a
  model that memorised — the sensitivity is demonstrably enough to see
  memorisation of that size, and not enough to rule out leakage smaller than
  `frac01`'s. (*t* is stratified rather than drawn — draw *d* uses
  `t = (d + 0.5)/draws` — so every sequence in both pools is scored on an
  identical ladder of mask rates.)
- **Length and difficulty confounds are handled, and length bit.** Total NLL grows
  with length, so on `overfit200` the raw `nll_total` attack scored **0.392**,
  *below* chance, because that control was trained on the first 200 sequences of
  `train.fasta` and they happen to be long (median 373 against 295). Stratifying
  recovered 0.6735; the per-token score was 0.7485 and unaffected. Hence
  **per-token is primary and every figure is quoted with its length-stratified
  twin.** The zlib-calibrated variant handles difficulty and moves nothing in the
  ordering.
- **The loss-threshold attack is the weakest of the standard attacks.** A
  reference-model (LiRA) attack trains shadow models and is strictly stronger; it
  was not run. A null from a weak attack is weaker evidence than a null from a
  strong one, so B's result is "not detectable by this attack". The zlib
  calibration is a cheap stand-in for the reference model, not a substitute.
- **One seed.** B by decision, A because that is what exists. No AUROC here
  carries a seed-to-seed interval.
- **The ablation is one run per cell at 25% data.** The 0.25–0.30 effects are safe
  against the ±0.01 scatter; the 0.03–0.06 ones are suggestive. Weight decay was
  tested at 0.01 against 0 only. The *direction* of each effect should hold at
  100% data; the magnitudes will not, and no anchor arm at 100% was run.
- **Not "this makes A safe".** The best-protected A model still sits at 0.5644,
  well above 0.5 and 0.055 above B. Every A arm leaks something.
- **Not "B does not leak membership".** Say: B's membership leakage is
  indistinguishable from chance under a loss-threshold attack at 32 ELBO draws,
  with the figure a floor on one side and an upper bound on the other.

### What the recommendation is

**Dropout 0.3 plus early stopping.** If only one, dropout 0.3 — it survives the
other being got wrong, it cost nothing in quality in either architecture, and in
the Transformer it took leakage from 0.851 to 0.564.

### Not done

- **Deduplication, specified and not run.** Removing near-duplicate training data
  is the strongest known intervention in the literature and this corpus's
  redundancy is exactly the kind that drives it, so it is the most promising
  remaining defence and the one factor of the plan's four that no arm covers.
  One sequence per cluster leaves **24,712** of train's 45,461 (54%), removing
  20,749 near-duplicates; the redundancy is concentrated, not spread — 16,146
  clusters are singletons, 916 hold six or more, and the largest holds **109**
  near-identical versions of one protein. **It needs a size-matched control and
  must not be run without one:** dedup also cuts volume by 46%, and less data
  means *more* leakage here, so the comparison is 24,712 deduplicated against a
  random 24,712. Two training runs, roughly 35 min each on the LSTM (a scaled
  estimate, not a measurement).

  **A trap for anyone reviving it.** Keeping one sequence per cluster touches
  *all* 24,712 clusters, so every one of the 20,749 unseen train sequences has a
  near-twin among the members: the arm has **zero** unconfounded non-members,
  against the size-matched control's 9,823, and metric 2 would show dedup winning
  whether or not it worked. A second, independent skew: dedup's members run at
  median length 274 against its non-members' 307 (control: 291 against 287),
  because cluster representatives are systematically shorter — so the
  length-stratified AUROC would have to be the headline, never the pooled one. The
  fix is to hold out ~1,060 whole clusters from both arms as a shared clean pool
  of 2,000, costing 4% of the training data.
- **A sample-level positive control for metric 1** — 200–2000 sequences with
  dropout left on and far fewer epochs, memorising without losing the ability to
  generate. `overfit200` failed the second half.
- **MMseqs2 under WSL** for the homology search that would lift the exact-matching
  caveat.
- **A LiRA / shadow-model attack.**

## Reproduce

```bash
# harness self-tests, before believing either metric
python src/11_o2_metrics.py --selftest
python src/13_membership_inference.py --selftest

# the likelihood-level positive control
python src/10_overfit_gap.py --checkpoint models/diffusion_overfit200/last.pt \
    --baseline models/diffusion_seed0/best.pt

# metric 1 over the generators' sample sets
python src/11_o2_metrics.py --raw --explain 30

# metric 2, one checkpoint at a time
python src/13_membership_inference.py --checkpoint models/lstm_seed0/last.pt
```

A reduced-data or ablation arm, end to end. `--subset-indices` is **not
optional**: these arms saw 11,365 of 45,461 train sequences, so without it the
"train" side is the whole split and the signal is diluted by sequences the arm
never saw.

```bash
ARM=models/diffusion_frac25
python src/10_overfit_gap.py --checkpoint $ARM/last.pt \
    --subset-indices $ARM/train_subset_indices.json \
    --baseline models/diffusion_seed0/best.pt --draws 32 \
    --out run_logs/overfit_gap_frac25.json
python src/13_membership_inference.py --checkpoint $ARM/last.pt \
    --subset-indices $ARM/train_subset_indices.json --n 2000

# an ablation arm of generator A, on B's byte-identical 25% subset
IDX=models/diffusion_frac25/train_subset_indices.json
python src/05_train.py --arch lstm --subset-indices $IDX --epochs 20 \
    --dropout 0.3 --weight-decay 0.01 --out models/abl_lstm_drop03

# metric 1 across the ablation sample sets
python src/11_o2_metrics.py --raw --explain 30 \
    --subset-indices models/diffusion_frac25/train_subset_indices.json \
    --sets data/processed/samples/abl_*.fasta \
    --out data/processed/o2/o2_ablation_k10.json
```

Run **both** checkpoints of every arm: A's overfitted checkpoint scored ~4× its
best one, so the two bracket the generalising and memorised states and the
difference between them is itself a measurement. Check a sample set's
`malformed_frac` before reading any metric-1 number from it — the `overfit200`
control is what happens when that step is skipped.

**Write `--out` explicitly when sampling an ablation arm.** `generate.py` builds
its default filename from the *arch*, so `abl_lstm_noreg/last.pt` would default to
`lstm_last_t1.0_seed0.fasta` and overwrite generator A's committed sample set.

Timing: metric 1 over five sets is a **2-minute** job (index build 37 s masked,
22 s raw; scoring is seconds per set). Metric 2 is ~5 s per A checkpoint.

## Files

| file | what it is |
|---|---|
| [`../src/10_overfit_gap.py`](../src/10_overfit_gap.py) | does a model score its own training data better than unseen data? The core likelihood-level test |
| [`../src/11_o2_metrics.py`](../src/11_o2_metrics.py) | **metric 1** — does a model's output copy its training data? `--selftest` validates it |
| [`../src/13_membership_inference.py`](../src/13_membership_inference.py) | **metric 2** — can you tell from the weights whether a sequence was trained on? `--selftest` validates it |
| [`../src/07_lowcomplexity.py`](../src/07_lowcomplexity.py) | finds low-complexity stretches so they can be masked; mandatory before any near-duplicate count |
| [`../src/12_fix_arm_config.py`](../src/12_fix_arm_config.py) | repair tool for checkpoints saved during a window when an arm-metadata bug made them unloadable |
| `data/processed/o2/o2_k10.json` | metric 1's main result: a per-sequence score for every generated sequence in every set, against train and test. 9 MB because nothing is summarised away |
| `data/processed/o2/o2_ablation_k10.json` | metric 1 on the five ablation sample sets |
| `data/processed/o2/o2_overfit200_k10.json` | metric 1 on the deliberately broken control |
| `data/processed/o2/o2_selftest_k10.json`, `selftest.fasta` | the planted copies and the proof the harness finds them |
| `data/processed/o2/mia_*.json` | metric 2, one file per checkpoint: every sequence's score plus the attack summary. `mia_diffusion_overfit200_last.json` is the one that proves the metric works |
| `models/*/train_subset_indices.json` | exactly which training sequences a reduced-data arm saw. The audit cannot run without it and it is not recoverable from the checkpoint |
| `run_logs/overfit_gap*.json` | the likelihood-level gap results |
