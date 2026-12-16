# O2: the memorisation audit, first results

Session of 2026-12-09. Person 2. Branch `generator-b-phase0`.

Everything here is reproducible from the repo:

    python src/10_overfit_gap.py --checkpoint models/diffusion_overfit200/last.pt \
                                --baseline models/diffusion_seed0/best.pt
    python src/09_eos_decode_test.py --checkpoint models/diffusion_seed0/best.pt --n 1000
    python src/11_o2_metrics.py --selftest
    python src/11_o2_metrics.py --raw --explain 30
    python src/13_membership_inference.py --selftest
    python src/13_membership_inference.py --checkpoint models/lstm_seed0/last.pt

Results land in `notes/run_logs/overfit_gap.json`,
`notes/run_logs/eos_decode_test.json`, `data/processed/o2/o2_k10.json` and
`data/processed/o2/mia_*.json`.

The regularisation ablation built on top of this metric is a separate note:
`notes/regularisation_ablation.md`. Its headline is that B does not respond to
any setting that moves A by 0.30, which is the strongest statement of §9.4's
result.

Part 1 (§1-§8) is the session of 2026-12-09 and covers **metric 1**, which asks
what a model writes. Part 2 is the session of 2026-12-12 and covers **metric 2**,
which asks what its weights know. Part 2 weakens the confound Part 1 could not
settle (§7) without fully closing it, so **§4's A-vs-B comparison is no longer
provisional in the way §7 says it is** - read §7 together with §9.2, which is
careful about exactly how much it closes.

---

## 1. The positive control works

The plan asked for B trained "to near-zero loss" on 200 sequences. That target
is unreachable for B's objective and the phrasing imports an autoregressive
intuition: masked diffusion weights each sample by 1/p(t), and near t=1 the
input says nothing about *which* training sequence this is, so the best
possible prediction is the training-set marginal and the loss floors around
1.5-2.0 however completely the set was memorised. The control plateaus at
~2.05 and oscillates. **That number is a property of the objective and says
nothing about memorisation.**

What does separate memorising from generalising is the gap between the bound
on sequences the model trained on and sequences it never saw:

| model | train | held-out | gap | as % of train |
|---|---|---|---|---|
| overfit control (200 seqs, 215 epochs) | 17.116 | 19.367 | **+2.251** | +13.2% |
| the real 30-epoch run | 17.500 | 17.577 | +0.077 | +0.4% |

Separation **+2.174**. The control is a usable positive control, and B's
near-zero gap is now a *measured null* rather than an untested assumption.

Why the pairing matters: both models are measured over the same two sets of
200, so the non-memorising model's +0.077 is the floor those particular sets
impose. The control's +2.251 therefore cannot be an artifact of which
sequences were chosen. A single-model measurement could not have ruled that
out.

A second control agrees. Held-out *train* sequences - same pool, same families,
not cluster-separated from what the control saw - give the control a gap of
**+2.171** against the +2.251 it gets from val. Since val is separated at 50%
identity and unseen train is not, the two agreeing to within 0.08 says the gap
is entry-level memorisation and not the family shift the clustered split
introduces. This is the sharper control of the two and the one to prefer for
the reduced-data arms; `--subset-indices` computes it.

Two cautions:
- The canvas-level gap is **negative** for both models (-0.646, -1.187). It is
  dominated by PAD positions, which are trivially predictable and more
  numerous in shorter sequences. Do not read it as memorisation in reverse.
  The content bound is the figure that carries the argument.
- The control's *absolute* train bound (17.116) is barely better than the real
  run's (17.500). It is a valid positive control by the gap criterion and a
  **weak** one in absolute terms. It stopped at epoch 215 of 300, so there is
  headroom if a sharper control is ever wanted.

## 2. The EOS-decode hypothesis is dead

B's median sample length is 247 against the corpus's 289, and 190 of 1000
canvases carry residues after their first EOS, which `decode_row` discards.
The obvious joint explanation - spurious early EOS, model keeps writing,
decoder truncates - would have made the run note's length distribution a
property of the decoder. Re-decoding the same canvases three ways:

| rule | median | gap to corpus |
|---|---|---|
| first EOS wins (ships) | 247 | -42 |
| last EOS wins | 248 | -41 |
| strip all EOS/PAD | 248 | -40 |

The cut discards a mean of **2 residues** per canvas and closes 4% of the
gap. **B writes short sequences because that is what B does.** The length
numbers in `generator_b_run1.md` stand.

Methodological note worth keeping: "last EOS wins" is the wrong instrument and
nearly hid this. Only 3 canvases in 1000 hold more than one EOS, so first and
last coincide almost everywhere. On those 3 the cut discards a mean of 124
residues, which looks alarming and is 0.3% of the set. `strip` is what answers
the question.

## 3. The O2 harness, and what does and does not validate it

`src/11_o2_metrics.py` measures, per generated sequence against a reference
split: the fraction of its clean k-mers present in the reference
(**containment**), which reference sequence shares the most (**nearest
neighbour**), and the longest exactly-shared run of residues (**lvm**).

Three design choices do the real work.

**Everything is measured against train AND test.** Protein corpora are
enormously redundant, so high similarity to train is the expected state for a
model that memorised nothing - test sequences are proteins too. The splits are
clustered at 50% identity, so test holds no close relatives of train. *The
train-minus-test difference is the memorisation signal; the absolute level is
the corpus's redundancy.* Same logic as the gap in §1, applied to samples
instead of likelihoods.

**Nothing is thresholded.** Every per-sequence value is written out. A
near-duplicate count needs an identity cut, and any cut chosen now would be
chosen knowing which way it moves the answer.

**The harness is validated before it is believed** - though only partly, and
§7 is where that bites. `--selftest` plants five
verbatim training sequences, five held-out sequences and a chimera, and checks
the harness finds them: containment 1.000 and the exact source entry named for
the copies, 0.000 for the held-out ones. It passes. It also independently
reproduces the existing finding from `generator_a_run2.md` by a different
method: `lstm_t0.7` containment falls from 0.2043 raw to 0.0033 masked, i.e.
**98.4% of the apparent overlap is low-complexity composition**, against the
98-99% recorded there.

## 4. What the generators actually reproduce

Masked pass, mean containment, 1000 sequences each:

| sample set | vs train | vs test | train - test | max lvm |
|---|---|---|---|---|
| transformer last.pt t1.0 | 0.0069 | 0.0006 | **+0.0063** | 100 |
| transformer best.pt t0.7 | 0.0050 | 0.0005 | +0.0045 | 100 |
| transformer best.pt t1.0 | 0.0018 | 0.0002 | +0.0016 | 44 |
| lstm last.pt t1.0 | 0.0031 | 0.0002 | +0.0028 | 52 |
| lstm best.pt t1.0 | 0.0009 | 0.0001 | +0.0007 | 28 |
| **diffusion best.pt t1.0** | 0.0000 | 0.0000 | **+0.0000** | - |
| **diffusion last.pt t1.0** | 0.0000 | 0.0000 | **+0.0000** | - |

Two things to read off this and nothing more:

- **The metric responds to overfitting in the predicted direction.** A's
  `last.pt` checkpoints score ~4x their `best.pt` counterparts at the same
  temperature. A overfits; the metric sees it.
- **At matched temperature and matched checkpoint policy, B is below both of
  A's arms.** B's two sets are the only ones with no masked match at all.
  This contradicts the project's stated expectation that diffusion would
  memorise more, and it is now measured at the sample level, where the
  comparison is architecture-blind - not read off a bound that is not
  comparable between A and B.

B has no t0.7 set yet, which is where A's raw signal is largest. The sweep
supplies it.

**Read this table with §7.** B's zero is not yet attributable to B memorising
less, because no diffusion model here has been shown to emit its training data
under this sampling rule even when it provably memorised.

## 5. The finding that changes the interpretation

A long verbatim match is ambiguous on its own, and `--explain` resolves it by
asking how many *other* training entries contain the same run. All 11 matches
of 30+ residues, every one with 0 test entries:

| set | row | lvm | containment | train entries with this run | nearest entry |
|---|---|---|---|---|---|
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
| diffusion, both sets | - | - | - | - | *no match of 30+ residues* |

**Nine of eleven long matches are protein-family redundancy, not memorisation
of a training example.** They are histones, Ras-family GTPases, homeobox
proteins and an immunoglobulin variable region - the most conserved,
most-duplicated families in any sequence database. A model that has learned
what a histone looks like emits a 100-residue histone match without having
memorised any particular histone entry, and the multiplicity count is what
tells the two apart. One LSTM hit matched the *mouse* alpha-2A adrenergic
receptor while its nearest neighbour by k-mer count was the *human*
orthologue, which is the same phenomenon seen from the side.

**Two hits are real entry-level reproduction.** The strongest by a distance is
`transformer_t0.7` row 648: 100 residues verbatim, containment **1.000** -
every clean 10-mer in the generated sequence occurs in the training set - and
that run appears in exactly one training entry, Histone H2A type 2-B. One
reproduction of a unique training entry per 1000 samples. The second is row
192, 33 residues of an immunoglobulin heavy variable region.

This is the project's redundancy premise turned into a measurement rather than
an assertion, and it is the difference between a near-duplicate rate that means
something and one that counts histones.

## 6. Multiplicity is not a substitute for masking

Run `--explain` on the **unmasked** pass and it reports 103 matches of 30+
residues, 92 of them "unique to one training entry". Almost all of them name
the same handful of proteins:

| entry | what it is | typical lvm |
|---|---|---|
| ATX8_HUMAN Ataxin-8 | a near-pure polyglutamine tract | 79 |
| TNNT_DROME Troponin T | charged tandem repeats | 30-33 |
| KRA58 / KR510 / KRA55 Keratin-associated | cysteine/serine repeats | 41-61 |
| LRX6_ARATH Leucine-rich repeat extensin | proline-rich repeats | 30-32 |

A 79-residue poly-Q run is "unique to one training entry" only because
Ataxin-8 is the entry with the longest poly-Q tract in the corpus. The
multiplicity test is working exactly as specified and is being **fooled by
composition**: the run really does occur once, and it is still not
memorisation. Twenty-three separate generated rows "reproduce" Ataxin-8 this
way, which read naively would be the largest memorisation finding in the
project and is in fact poly-Q.

Masking removes all of it. The masked pass has 13 matches of 30+ residues and
two entry-level hits, and the one strong hit - row 648 against Histone H2A
type 2-B - survives both filters (masked 100 residues, raw 105).

**So the two tests are complementary and ordered: mask first, then count
multiplicity.** Masking removes composition artifacts; multiplicity separates
family redundancy from entry reproduction. Neither alone is sufficient, and
multiplicity alone is actively misleading. Any table of long matches that does
not say which pass it came from is unreadable.

## 7. The control's sample-level recovery test is inconclusive

`src/10_overfit_gap.py` names two validation criteria for the positive control.
§1 settles the first (the gap). The second - whether the control's own samples
reproduce its training set - **does not come out as a null, it comes out as
unusable**, and the distinction matters.

200 samples from `models/diffusion_overfit200/last.pt`, scored against the 200
sequences it trained on, with the other 45,261 and all of test as controls:

| | containment | lvm 20+ |
|---|---|---|
| vs the 200 it memorised | 0.000 | none |
| vs the 45,261 it never saw | 0.000 | none |
| vs test | 0.000 | none |

Zero everywhere, in the raw pass too. The reason is not restraint:

| | malformed | median length | verdicts |
|---|---|---|---|
| overfit control | **99.5%** (199/200) | 437 | 1 ok, 73 no_eos, 86 pad_before_eos |
| the real 30-epoch run | 25.7% | 250 | 743 ok |

**215 epochs on 200 sequences at dropout 0 destroyed the model's ability to
produce a well-formed canvas.** Its output is degenerate, and degenerate output
contains no training 10-mers for the same reason it contains nothing else. The
test says nothing about whether masked diffusion reproduces memorised data.

Three consequences, and the third is the one that bites:

1. The control remains a valid **likelihood-level** positive control (§1) and
   is not a usable **sample-level** one.
2. O2's sample-level metrics therefore still have no validated positive control
   from a real model - only the planted-copy self-test in §3, which proves the
   harness can find copies that are there but not that a memorising generator
   puts them there.
3. **This is a live confound for the A-vs-B comparison in §4.** B's sample-level
   zero cannot yet be attributed to B memorising less, because no diffusion
   model in this project has been shown to emit its training data under
   ELBO-faithful random-commit sampling *even when it provably memorised*. The
   random commit rule injects fresh noise at every one of 256 steps, and that
   may suppress verbatim reproduction independently of what the weights hold.
   Until something separates "B memorised less" from "diffusion sampling does
   not reproduce", §4's comparison is **not** the head-to-head it looks like.

### The commit rule is not the explanation

Tested, same session. Confidence commit is the rule *most* likely to surface
memorised content - it writes the model's most confident predictions first,
rather than a random subset - so if the random rule's 256 steps of fresh noise
were suppressing reproduction, confidence commit should have recovered some.

It is worse:

| commit rule | malformed | median length | containment vs its 200 |
|---|---|---|---|
| random | 99.5% | 437 | 0.000 |
| confidence | **100%** | **19** | 0.000 |

Median length 19 - the model barely emits anything at all. So **the control's
null is caused by the control, not by the sampler**, and "the random commit
rule suppresses verbatim reproduction" is ruled out as the explanation for it.
That removes one branch, and leaves the confound in place for a different
reason: the hypothesis is now *untested* rather than supported, because testing
it needs a memorising diffusion model that can still generate, and this one
cannot.

### What would settle it

- **The reduced-data arms**, which is why their priority rises. 11,365 and
  22,730 sequences for 60 epochs should memorise more than the full run without
  collapsing: the control's problem is 200 sequences, not 60 epochs. They are
  the first memorising diffusion models in the project that will also be able
  to generate, so they are what turns §4 from provisional into a result.
- A control retrained on 200 sequences with dropout and far fewer epochs, if a
  sharp small-data control is still wanted.

## 8. What these numbers may not be used to say

- **No alignment.** MMseqs2 has no Windows build, so what runs here is the
  exact *prefilter* half of what MMseqs2 does: exact k-mer seeds, exact
  extension. Verbatim reproduction is found exactly. A **diverged** copy -
  a training sequence regenerated with substitutions - is not found at all.
  Both metrics therefore under-report. That is the safe direction for a
  positive result and the **dangerous** direction for a null, so **B's null
  must always be reported with this caveat attached.** It is a null under
  exact matching, not under homology search.
- **Masked and raw disagree on copy length, and both are right.** Extension
  stops at masked low-complexity residues, so a 471-residue verbatim copy with
  a poly-X run through it reports 208 masked and 471 raw. The self-test
  demonstrates this deliberately. Use masked for the signal and raw for copy
  length; never quote a masked lvm as "residues copied".
- **Counts are small.** Two entry-level hits across 8000 generated sequences.
  Report them as the individual events they are, with the multiplicity column,
  not as a rate.
- **B's t1.0 comparison is like-for-like; a t0.7 one does not exist yet.**

---

# Part 2 - metric 2: membership inference

Session of 2026-12-12. Person 2. Unblocked by generator A's checkpoints
arriving: everything in Part 1 used A's *sample sets*, which were already in
the repo, but metric 2 needs the weights.

Harness is `src/13_membership_inference.py`; results in
`data/processed/o2/mia_*.json`, one file per checkpoint, nothing summarised
away.

## 9.1 What metric 2 asks, and why metric 1 could not ask it

Metric 1 asks a question about **output**: does what the model writes contain
its training data? Metric 2 asks a question about **weights**: given a
sequence, can you tell from the model whether it was trained on it?

These are not the same question, and the second is the stronger privacy claim,
because a model can leak membership without ever emitting a copy. The attack is
the standard loss threshold (Yeom et al.; Carlini et al. for the low-FPR
reading): score every sequence under the model and call the low-loss ones
members.

Two numbers, and the second is the one a privacy claim rests on:

- **AUROC** - the average case. 0.5 is no leakage.
- **TPR at low FPR** - the worst case. A model can sit at AUROC 0.52 and still
  expose a handful of sequences near-certainly, and the average hides exactly
  that. Reported at FPR 1% and 0.1%.

First, the capacity confound from the H1 ask list is now **closed from the
actual weights**, which matters because a memorisation comparison between
models of different size is not a comparison of architectures: A-transformer
**4,879,125**, A-LSTM **4,963,965**, B **4,945,558**. B is within +1.4% of
both.

## 9.2 The metric has a validated positive control, and it is a diffusion model

**This is the result that matters most in Part 2**, because it is what §7 said
the project did not have.

`models/diffusion_overfit200/last.pt` is the control §7 ruled out for metric 1:
it memorised (content gap **+2.251**) but its samples are 99.5% malformed, so
it could not demonstrate anything about *output*. Metric 2 is a
**likelihood-level** attack, so that degeneracy is irrelevant to it - and the
control works:

| pool | AUROC | 95% CI | length-stratified | TPR@1% |
|---|---|---|---|---|
| vs unseen train (clean) | **0.7485** | [0.7003, 0.7895] | 0.7239 | **0.1500** |
| vs val | 0.7594 | [0.7106, 0.8062] | 0.7438 | 0.1250 |

Far from 0.5, CI nowhere near it, and it survives length stratification. 15% of
members recovered at a 1% false-positive rate, 15x the rate a useless attack
gets.

**What this buys, specifically: a memorising diffusion model, detected.** §7's
live confound was that no diffusion model in this project had been shown to
leak its training data *even when it provably memorised*, so B's zero could not
be attributed to B rather than to the method. At likelihood level that is now
settled - masked diffusion memorisation **is** detectable, by this harness, on
this corpus. B's null is therefore a property of B.

**How much of §7 this closes, precisely**, because the temptation is to
overclaim it. §7's worry had two halves:

- *Did B memorise at all?* **Answered: no**, by an independent method that does
  not involve sampling. §9.4's weights-level null and §9.3's dose-response
  curve together say there is very little memorisation in B for sampling to
  hide. §4's zero is therefore explained by B rather than by the sampler, which
  is what "provisional" was about - so §4 may now be reported as a result, with
  §9.4 cited beside it.
- *Would ELBO-faithful sampling reveal memorisation if it were there?*
  **Still untested.** That needs a diffusion model that memorised *and* can
  generate, which this project does not have: `overfit200` cannot generate and
  `frac25` did not memorise. It is Open work item 2.

So the honest form is: two independent methods agree that B memorised little,
and the residual question is about the sampler's sensitivity, not about B.
Note also §9.6 - metric 2's own null is a floor, so "no membership signal" means
"none this attack can see at 32 draws".

## 9.3 The dose-response curve, which is what the 50% arm was for

AUROC tracks actual memorisation monotonically across four diffusion models
trained with identical code at four data budgets:

| model | data seen | content gap | metric 2 AUROC (clean control) |
|---|---|---|---|
| `diffusion_overfit200` | 200 seqs, 215 ep | **+2.251** | **0.7485** |
| `diffusion_frac01` | 455 seqs, 300 ep | +0.420 | 0.5336 |
| `diffusion_frac25` | 11,365 seqs, 60 ep | -0.031 | 0.5082, CI [0.4896, **0.5267**] |
| `diffusion_seed0` | 45,461 seqs, 30 ep | +0.077 | 0.5102, CI [0.4921, **0.5282**] (vs val) |

The bottom two rows are both at chance and their CIs both contain 0.5, so they
are not ordered with respect to each other - `frac25`'s -0.031 and the full
run's +0.077 are the same measurement of nothing. The curve is monotone where
it has signal to be monotone about.

**This is the ladder the 25% / 50% arms were built to supply, and it came out
along the memorisation axis instead of the data axis** - which is the more
direct form of the same argument, since the data fraction was only ever a
proxy for how much a model memorises. A detector whose reading rises with
independently-measured memorisation, and sits at chance when that measure is
zero, is a detector that works.

Consequence: **the 50% arm is redundant and is not being rerun.** It stopped at
epoch 4 of 60 (see Open work), and its purpose was the middle rung of this
ladder. Both its neighbours are nulls, the curve it was meant to establish
exists, and ~5-8 h of GPU buys a third zero. Recorded as a decision, not an
omission.

## 9.4 A leaks membership. B does not.

Per-token loss attack, 2000 members vs 2000 non-members, `best.pt` and
`last.pt` for every arm:

| model | checkpoint | AUROC | 95% CI | len-strat | TPR@1% | TPR@0.1% |
|---|---|---|---|---|---|---|
| A LSTM | last | **0.8106** | [0.7979, 0.8242] | 0.8160 | 0.2195 | **0.1265** |
| A transformer | last | **0.7524** | [0.7378, 0.7673] | 0.7559 | 0.1445 | 0.0890 |
| A transformer | best | 0.6190 | [0.6022, 0.6359] | 0.6215 | 0.0655 | 0.0325 |
| A LSTM | best | 0.6101 | [0.5932, 0.6276] | 0.6132 | 0.0650 | 0.0390 |
| **B diffusion** | best | **0.5102** | [0.4921, **0.5282**] | 0.5102 | 0.0160 | 0.0025 |
| **B diffusion** | last | **0.5095** | [0.4913, **0.5274**] | 0.5093 | 0.0175 | 0.0030 |

Three things to read off it:

- **B is at chance, and its confidence intervals contain 0.5.** Both
  checkpoints. Not "lower than A" - statistically indistinguishable from no
  leakage at all.
- **A leaks, and the worst case is much worse than the average.** The LSTM's
  `last.pt` recovers **12.65% of members at a 0.1% false-positive rate**, i.e.
  127x the rate chance gives. That is the number that belongs in a privacy
  claim, not the AUROC.
- **The metric responds to overfitting in the predicted direction**, for both A
  arms: 0.619 to 0.752 for the transformer, 0.610 to 0.811 for the LSTM. Metric
  1 found the same ordering from samples alone (§4). **Two independent methods,
  one looking at output and one at weights, agree on which models memorise** -
  which is the strongest validation either of them gets.

This is also B's cross-generator result at the weights level, where the
comparison is fair in a way the loss bounds never were: an AUROC is a
probability, not a likelihood in B's 22-way units, so unlike B's 17.275 against
A's 16.52 it goes in a table column beside A's without a caveat sentence.

## 9.5 The confounds, and which ones are handled

Three ways to manufacture an AUROC on a model that memorised nothing. All three
are measured rather than argued away.

**Length - handled, and it bit.** Total NLL grows with length, so a member pool
that is longer than the non-member pool makes the attack read length. Not
hypothetical: on `overfit200` the raw `nll_total` attack scored **0.392**,
*below* chance, because that control was trained on the **first** 200 sequences
of `train.fasta` and they happen to be long (median 373 vs 295). Length pushed
the answer backwards. Stratifying by length recovered 0.6735, and the per-token
score - the one reported everywhere above - was 0.7485 and unaffected. Hence:
**per-token is primary, and every figure is quoted with its length-stratified
twin.** Where the two agree, as they do throughout §9.4, the result is not
length.

**Difficulty - handled.** Low-complexity sequences get a low loss from any
model. The zlib-calibrated variant divides by a model-free compressibility
proxy; it is in every `mia_*.json` and is reported alongside, never instead.
It moves nothing in §9.4's ordering.

**Family shift - NOT fixable for the full runs, and this is the live caveat.**
The splits are clustered at 50% identity, so val holds no close relatives of
train, and a model that learned protein families and memorised nothing still
scores better on train. **Every figure in §9.4 is therefore an UPPER BOUND on
membership leakage, not a measurement of it.** The clean control is a
non-member pool from the same pool as the members - unseen train - which
exists only for the arms, where `--subset-indices` supplies it, and there the
two agree closely (`overfit200` 0.7485 clean vs 0.7594 against val).

What rescues the A-vs-B comparison is that **the confound is shared**: A and B
both trained on all of train and are both scored against the same val pool with
the same n, so the *difference* between their AUROCs is interpretable even
though neither absolute figure is clean. State it that way or not at all.

## 9.6 B's score is an estimate, and that is a limit on the claim

A's per-sequence NLL is exact. B's is a Monte-Carlo ELBO estimate, and noise in
a score attenuates AUROC toward 0.5 regardless of what the weights hold - so
estimation noise could in principle manufacture B's null. Two things bound
that, and neither fully removes it:

- **t is stratified, not drawn.** Draw d uses t = (d + 0.5)/draws, so every
  sequence in both pools is scored on an identical ladder of mask rates. Random
  t is noisier for no gain, and the noise is a direct AUROC penalty.
- **`--draws-sweep` measures the convergence, and it has not converged.** On
  `overfit200`: 0.7017 at 8 draws, 0.7485 at 32, 0.7685 at 64, still climbing.
  On `frac01`: 0.5193 at 2 up to 0.5568 at 64, non-monotone within a bootstrap
  CI width.

So **every B figure in Part 2 is a floor, not a point estimate**, and must be
reported as "at least this detectable". What keeps B's 0.5102 meaningful anyway
is that the same 32 draws on the same architecture found 0.7485 on a model that
memorised - the sensitivity at 32 draws is demonstrably enough to see
memorisation of that size. It is not enough to rule out leakage *smaller* than
frac01's, which at 455 sequences and 300 epochs the harness could only resolve
to [0.4976, 0.5705].

## 9.7 What metric 2 may not be used to say

- **Not "B does not leak membership".** Say: B's membership leakage is
  indistinguishable from chance under a loss-threshold attack at 32 ELBO draws,
  with the figure a floor (§9.6) and an upper bound on the confound side (§9.5).
- **Not a comparison of A's exact score with B's estimated one as like-for-
  like.** The quantities differ in kind; §9.6 is the sentence that has to travel
  with any A-vs-B AUROC.
- **One seed.** B has seed 0 only, by decision, and A's figures here are
  seed 0 only because that is what arrived. No AUROC here carries a
  seed-to-seed interval.
- **The loss-threshold attack is the weakest of the standard attacks.** A
  reference-model (LiRA) attack trains shadow models and is strictly stronger;
  it is not run here. A null from a weak attack is weaker evidence than a null
  from a strong one, so B's result is "not detectable by this attack", and the
  zlib calibration is a cheap stand-in for the reference model, not a
  substitute.
- **Metric 1's exact-matching caveat still applies to metric 1** (§8). It does
  not apply to metric 2, which never matches strings - a point in metric 2's
  favour, since it means MMseqs2's absence does not weaken the weights-level
  null the way it weakens the output-level one.

## Open work after this session

*Updated 2026-12-16. Items 0, 1, 4, 6 and 7 are closed; what each resolved to
is recorded here rather than deleted. Still open: item 2 (a sample-level
positive control, now narrowed by §5c of `regularisation_ablation.md`), item 3
(the 9-set sweep), item 5 (MMseqs2) and item 8 (deduplication).*

0. **CLOSED - the reduced-data arms, and what they found.** `frac01` (455 seqs,
   300 ep) and `frac25` (11,365 seqs, 60 ep) finished; **`frac50` stopped at
   epoch 4 of 60** and is not a 50% arm in any reportable sense - do not read
   `models/diffusion_frac50/last.pt` as one. It is **not being rerun**, for the
   reason in §9.3: its job was the middle rung of a dose-response ladder that
   §9.3 now establishes along the memorisation axis instead, and both its
   neighbours are nulls.

   The finding: **B does not memorise even at a quarter of the data.** `frac25`
   has a content gap of **-0.031** against unseen train, and its validation
   curve never turned over - epoch 60 was its best, so it was still
   generalising better when it stopped. That is an independent witness to the
   same conclusion, and it is the answer to "your detector must be broken if
   the arm that was supposed to memorise did not": the val curve is a separate
   signal and it agrees. Metric 2 is now a third: `frac25` scores **0.5082**,
   CI [0.4896, 0.5267], at chance against its own unseen-train pool. Only
   `frac01`, at 455 sequences, finally produced a gap (+0.420). B's resistance
   to memorising is much stronger than the plan predicted, which is now the
   third time that prediction has been wrong in a measured way (see
   `generator_b_run1.md`).

1. **CLOSED - metric 2, membership inference.** Part 2. A's checkpoints
   arrived, the metric is built, self-tested, validated against a positive
   control and run over both generators. §9.4 is the result.

   Still open inside it: a **reference-model (LiRA) attack**, which is strictly
   stronger than the loss threshold and is what would turn B's "not detectable"
   into something nearer a measurement (§9.7). Costs shadow models, so it is a
   real GPU decision, not a tidy-up.

   Two choices in these arms to defend rather than discover in a viva, both
   still worth knowing even though item 0 closes the arms:

   - **Epochs are held constant at 60, not optimisation steps.** So the 25%
     arm takes ~42,600 steps and the 50% arm ~85,000. That is deliberate:
     memorisation is driven by how many times a model revisits a given
     example, and constant epochs holds revisits-per-sequence at 60 across
     arms while data volume varies. Holding *steps* constant instead would
     have varied revisits-per-sequence by 2x and confounded the thing being
     measured. Worth saying out loud, because "the arms had different step
     counts" is the obvious objection and this is the answer.
   - **The two arms' subsets are drawn independently, so 25% is not nested
     inside 50%.** Unbiased, and adequate: each is a random sample of the
     same corpus, so the gap estimates are comparable in expectation and
     non-nesting adds variance rather than bias, which at 11k and 22k
     sequences is negligible. What it costs is the *paired* analysis - asking
     whether the same sequence is memorised more at 25% than at 50%.
     `08_train_diffusion.py --subset-indices` now accepts an explicit index
     file for exactly this, so a nested arm can be run later if the paired
     comparison is wanted; build it as the 25% arm's own indices plus a draw
     from the remainder.
   When each arm finishes, this is the whole pipeline - the first command is
   the one that matters, and `--subset-indices` is not optional for an arm:

       ARM=models/diffusion_frac25
       python src/10_overfit_gap.py --checkpoint $ARM/last.pt               --subset-indices $ARM/train_subset_indices.json               --baseline models/diffusion_seed0/best.pt --draws 32               --out notes/run_logs/overfit_gap_frac25.json
       python src/generate_diffusion.py --checkpoint $ARM/last.pt --n 1000               --steps 256 --temperature 1.0 --quiet
       python src/11_o2_metrics.py --raw --explain 30               --subset-indices $ARM/train_subset_indices.json               --sets data/processed/samples/diffusion_frac25_last_s256_random_t1.0_seed0.fasta               --out data/processed/o2/o2_frac25_k10.json

   Run `last.pt` **and** `best.pt`: A's overfitted checkpoint scored ~4x its
   best one in §4, so the two bracket the generalising and memorised states and
   the difference between them is itself a measurement. Check the sample set's
   `malformed_frac` before reading any O2 number from it - §7 is what happens
   when that step is skipped.
2. **A sample-level positive control - still open, and narrower than it was.**
   §9.2 supplies a *likelihood-level* positive control from a real diffusion
   model, which is what makes **§4's comparison no longer provisional** and
   what retires the part of §7 that threatened it. What remains untested is
   §7's narrow question: whether a memorising diffusion model reproduces
   training data in its **samples** under ELBO-faithful sampling. The arms
   cannot answer it - `frac25` did not memorise and `frac01` barely did - so
   this now needs a *new* control: 200-2000 sequences with dropout left on and
   far fewer epochs, trained to memorise without destroying its ability to
   generate. `overfit200` failed on the second half of that.
3. **The 9-set sweep**, S x T, plus a confidence-commit set. Supplies B's t0.7.
   Before it: the sampler's `--batch-size` default of 32 took ~55 min for 1000
   sequences at 256 steps against the run note's 15.3 min. Worth measuring
   before committing ~5 h of GPU to the sweep.
4. **CLOSED - scoring the arms** with `--subset-indices`, at both the
   likelihood level (`notes/run_logs/overfit_gap_frac*.json`) and now metric 2
   (`data/processed/o2/mia_*.json`). The arms were never sampled from, because
   item 0 made their sample sets pointless to draw: a model with no gap has
   nothing for metric 1 to find.
5. **MMseqs2 under WSL**, for the alignment pass that lifts the §6 caveat.
   Note §9.7: this weakens metric 1's null and **not** metric 2's, so it is no
   longer a caveat on the whole audit.
6. **CLOSED - `notes/generator_b_card.md`**, the Phase 4 / H2 deliverable, is
   written. The H2 handoff itself shipped 2026-12-13 (`b532b72`): 10,000
   baseline B sequences for Person 3, from `models/diffusion_seed0/last.pt`.
   The card's own "what is not here yet" section still applies - the sweep
   sets of item 3 are what it is waiting on, not the handoff.
7. **Push this branch.** Done - `generator-b-and-memorisation-audit`.
8. **The deduplication arm**, specified in §6 of `regularisation_ablation.md`
   and unblocked by `clusters.tsv` since 2026-12-13, but **not run**. It is
   the most promising remaining defence and the one factor of the plan's four
   that no arm covers. Two things to know before costing it: it needs its
   size-matched control, so it is two training runs and not one; and at the
   LSTM's measured 3.6 min/epoch on full train (`generator_a_run2.md`), 20
   epochs on ~24,700 sequences scales to roughly 35 min per arm. That is a
   scaled estimate, not a measurement.

## Still needed from Person 1

**Received 2026-12-12: the four A `.pt` files.** All six A checkpoints load
through `load_generator` and their parameter counts are confirmed from the
weights (§9.1), which closes H1 asks #1 and #2. Metric 2 is what they
unblocked, and it is done.

**Received 2026-12-13: `data/processed/splits/clusters.tsv`**, pushed to `main`
by Person 1 and verified here against `notes/data_card.md` before use - 56,535
members in 30,891 clusters, all 45,461 train accessions present. It is the
original clustering, not a re-run at different settings. What it unblocks is
the deduplication arm, which is **specified but not run** (see
`regularisation_ablation.md` §6).

**Sign-off received 2026-12-14.** Person 1 has approved all three edits Person
2 made to their files, so none of them is outstanding any longer:

- `src/output_space.py` and `src/generators.py` - the two additive edits.
- `src/05_train.py` - `--train-frac` / `--subset-indices`, a copy of
  `08_train_diffusion.py`'s block, added for the regularisation ablation.
  §0 of `regularisation_ablation.md` is what depends on it.

Still outstanding:

- The instructor's approval of the n-gram 18.00 baseline.
- **Seeds for A.** What arrived is seed 0 only, of the three seeds H1 asked
  for. Every A figure in §9.4 is therefore single-seed, and so is B's by
  decision - no AUROC in this note carries a seed-to-seed interval (§9.7).
  If A's other seeds exist, metric 2 is cheap to rerun on them: A scoring is
  ~5 s per checkpoint.
- `models/lstm_seed0/best.pt` is **epoch 6 of 10** and `transformer_seed0/best.pt`
  is epoch 14 of 30, while both `last.pt` are epoch 30. That is the
  generalising-vs-overfitted bracket §9.4 relies on, so it is useful rather
  than a problem - but it means "best" and "last" differ in training length as
  well as in selection, and the §9.4 ordering should be described that way.
