# Generator B — run 1 (seed 0, masked discrete diffusion, 30 epochs)

**This is the note to read before using `diffusion_*` in
`data/processed/samples/`, and before quoting any generator B number.**

Companion to `generator_a_run2.md`, which is Person 1's note on generator A and
which this note deliberately mirrors. The design rationale, phase plan and gates
are in `generator_b_plan.md` — read its amendments section first; this note
records what the run actually did.

Hardware: RTX 3050 Laptop (6 GB, sm86), torch 2.14.1+cu126, Python 3.13,
venv at `Seq-Guard/.venv`.
Settings: `--epochs 30 --batch-size 16 --lr 3e-4 --weight-decay 0.01 --clip 1.0
--dropout 0.1 --seed 0 --canvas 502 --schedule linear --eval-draws 8
--eval-batches 100`, residue tokeniser. Trained from scratch, no `--resume`.
bf16 autocast, fused SDPA. Peak VRAM 0.25 GiB.

---

## Read this before comparing B's number to A's

**B's NLL is an upper bound, not a perplexity, and its head is 22-way where A's
is 21-way.** B predicts PAD as a class because a fixed-width canvas makes PAD
content rather than padding; A never predicts it. The masked-diffusion objective
gives an ELBO, so B's figure bounds its true NLL from above — the true value is
lower by an unknown amount. A's figure is exact.

So: **`16.52` and `17.28` are not two measurements of the same quantity.** The
only defensible claim is *B's bound is 17.28, which is below the n-gram's 18.00,
so B has learned real structure* — not *B is worse than A by 0.76*. Anyone who
puts the two in one column of a results table has produced a wrong table. If the
report needs a head-to-head number, it has to come from the sample-level metrics
(O2), which are architecture-blind, not from the loss.

Two further caveats inherited from the plan and confirmed by the run:

- **Per-epoch bounds in `history.json` are not the headline figure.** They use 8
  noise draws on 100 val batches; the headline uses 32 draws on full val. The
  per-epoch series is for curve shape only. Do not mix the two in a table.
- **`canvas` and `content` bounds answer different questions.** `canvas`
  averages over all 502 positions, ~40% of which are trivially-predictable PAD,
  so it is optimistically small (5.25). `content` restricts to residues and EOS
  and is the one comparable in spirit to A's. Quote `content`.

---

## Result

| | params | vs A's Transformer | best content bound | at epoch | canvas bound | n-gram 18.00 | min/epoch |
|---|---:|---:|---:|---:|---:|---:|---:|
| B (diffusion) | 4,945,558 | +1.36% | **17.275** | 29 | 5.252 | −0.73 | 4.6 |

Full-val, 32-draw figures (the headline):

```
best.pt (epoch 29): canvas 5.252  content 17.275   [222 s]
last.pt (epoch 30): canvas 5.257  content 17.294   [221 s]
```

30 epochs in **2.28 h**, mean 273 s/epoch. Capacity match against A's
Transformer (4,879,125) is +1.36%, inside the plan's 5% gate; this was achieved
by setting the timestep bottleneck `d_t=128`, which is the only reason B fits —
the obvious `d_t=256` lands at +2.7% and fails the gate.

### The finding that matters: B never overfits

| | behaviour over 30 epochs |
|---|---|
| A Transformer | bottoms at epoch 14, then drifts up — overfits |
| A LSTM | bottoms at epoch 6, then climbs steadily — overfits hard |
| **B** | **monotone down to epoch 29; never turns over** |

The validation bound fell in all but a handful of epochs and never rose
materially. Train loss moved **0.009** across epochs 13–30 (1.6334 → 1.6243):
flat, but flat *together with* validation, which is underfitting, not
memorising. `best.pt` and `last.pt` differ by **0.019** on the full-val content
bound — for comparison, Person 1's two A checkpoints differ enough that best-vs-last
masked near-duplicate overlap changes by 3.4× and 3.8×.

**This contradicts the project's stated expectation that diffusion would
memorise more than autoregression.** It is a real result and should be reported
as one, not buried. Two readings, both worth stating:

1. **The objective is a regulariser.** Every training step sees a different
   random mask at a different noise level, so the model never sees the same
   input twice. An autoregressive model sees each sequence in exactly one
   factorisation, every epoch.
2. **B is undertrained, not immune.** 30 epochs was chosen to budget-match A,
   not because B converged. B at epoch 60 might well overfit. We did not run it.

Reading 2 is the honest caveat and must appear next to any claim built on
reading 1. The project cannot conclude "diffusion resists memorisation" from a
model that never reached its own turning point — only "diffusion did not
overfit within a budget where both A arms did."

**Consequence for O2.** Memorisation needs an overfitted subject to measure, and
B is not one. The overfitted subject comes from Phase 2 instead: the
near-zero-loss positive control on 200 sequences, plus the reduced-data arms
(25% / 50% of train). This was an explicit decision, not a workaround.

---

## Samples

Two 1000-sequence sets, headline convention `--steps 256 --commit random
--temperature 1.0 --seed 0`, matching A's temperature-1.0 no-top-k convention.
**15.3 min per set.** GPU sat at ~55% during sampling (the per-row commit loop
is the bottleneck, not the forward pass) — vectorising it before the 9-set sweep
is open work.

| set | EOS | len min/med/mean/max | unique | malformed |
|---|---:|---|---:|---:|
| `diffusion_s256_random_t1.0_seed0` (best, ep 29) | 95.3% | 14/250/260/499 | 1000/1000 | **25.7%** |
| `diffusion_last_s256_random_t1.0_seed0` (last, ep 30) | 96.6% | 53/265/272/499 | 1000/1000 | **21.0%** |

`best` verdicts: `ok 743, residue_after_eos 187, pad_before_eos 23, no_eos 47`.
`last` verdicts: `ok 790, residue_after_eos 143, pad_before_eos 33, no_eos 34`.

### Against the corpus and against A (corpus n=45461, len 50/289/500)

| set | len median | <50 res | ≥495 | starts M | composition TV |
|---|---:|---:|---:|---:|---:|
| corpus | 289 | — | — | — | — |
| **B best** | 250 | 4 | **2** | 99.5% | **1.93%** |
| B last | 265 | 0 | 3 | 99.4% | 2.50% |
| A transformer t1.0 | 258 | 3 | 7 | 99.6% | 3.43% |
| A lstm t1.0 | 311 | 6 | **70** | 99.7% | 2.56% |

Two things to take from this table:

- **B's residue composition is the closest to the corpus of any generator in
  the project** (TV 1.93% against A's 3.43% and 2.56%). A non-autoregressive
  model that labels all positions jointly gets the marginal distribution right.
- **B hits the length cap twice, against the LSTM's 70.** Person 1 flagged the
  LSTM's uncapped sequences to Person 3 as a detector giveaway — a classifier
  could separate real from generated on length alone and it would look like a
  detection result without being one. **B does not have that giveaway.**

### The 25.7% malformed rate, and the decode rule behind it

Five times the plan's 5% gate. Per the plan this is **reported, not repaired** —
it is the price of non-autoregressive generation and a result in its own right.
But one thing the stats line does not make obvious and which must not be
misrepresented:

**`decode_row` takes everything before the first EOS, so post-EOS residues are
discarded.** The sequences in the FASTA are therefore well-formed protein
strings even where the canvas was not. Person 3 receives clean input; the 25.7%
lives in the sidecar's `malformed_frac`, not in the file. "First EOS wins" is a
documented and defensible decode rule, but it *is* a partial repair and has to
be described that way rather than implied to be raw output.

**Open hypothesis, not tested.** B's median length is 250 against the corpus's
289. If the model sometimes places a spurious early EOS and keeps writing, "first
EOS wins" would systematically truncate — and 187 sequences with content after
EOS is exactly that signature. That would make B's short lengths a *decode
artifact* rather than a learned property. **Testable by re-decoding the same
canvases with "last EOS wins" and comparing the length distributions. Do this
before any length number goes in the report.**

---

## RNG streams

Person 1 got 71.5% position identity between A's two arms sampled at `--seed 0`
each, against a 6.6% background — two competent models of the same corpus plus
an identical stream of uniform draws pick the same residue most of the time, and
it reads exactly like a memorisation finding.

B folds its own knobs — step count, commit rule, and which checkpoint — into
`generate.stream_seed` through a `which` discriminator, so **B's two sets above
are on independent streams and are legitimately comparable to each other.** A's
best/last pair is not. Where the report compares a best checkpoint to a last
checkpoint, B's pair is the one that can carry the claim.

---

## Checkpoints

`models/` is gitignored, so these are paths and hashes only — same convention as
`generator_a_run2.md`.

| path | SHA256 | MB |
|---|---|---:|
| `models/diffusion_seed0/best.pt` | `9b2fa5d0c18c3d202257cfbe44004414798d1ff628b46811ed6c1aaf76b0d404` | 59.4 |
| `models/diffusion_seed0/last.pt` | `4c558114dd7263faf37937302adc9ecbcc253e2bfe85ec2e5f3f6eeb807bdd3e` | 59.4 |

`models/diffusion_seed0/history.json` carries the full per-epoch series, the
model config and the exact args. `models/timing_b/` and `models/smoke_b/` are
the one-epoch timing run and the smoke run; neither is a result, and both can be
deleted.

Reproduce:

```
python src/08_train_diffusion.py --epochs 30 --seed 0 --out models/diffusion_seed0
python src/generate_diffusion.py --checkpoint models/diffusion_seed0/best.pt \
    --n 1000 --steps 256 --temperature 1.0 --seed 0
```

---

## Budgeting lesson, recorded because it cost a decision

The pre-run estimate was **35–70 min/epoch. Actual is 4.6** — wrong by 8×. The
estimate was anchored on A's measured 22–45 min/epoch, but `generator_a_run2.md`
notes that **fused attention had not been pulled when A's run 2 executed**, so
A's figure is fp32 with naive attention materialising 502×502 score matrices.

That bad estimate produced a wrong decision — "ship seed 0 only, three seeds is
unaffordable" — which was retracted once the real figure landed. One seed is
~4.6 h including the full sample sweep; three seeds is ~24 h and is affordable.

**Never anchor a budget on another arm's throughput without checking which
optimisations were live in that run.**

---

## Open work

Training and headline sampling are done. Outstanding:

1. **Phase 2 overfit positive control** — B to near-zero loss on 200 sequences
   (~10 min). Supplies O2's overfitted subject.
2. **Reduced-data arms** — 25% / 50% of train, ~2.3 h each. Ablation arm *and*
   second overfitted subject.
3. **Test the EOS-decode hypothesis** above (minutes).
4. **Vectorise the sampler commit loop** before the 9-set sweep — batch-wide
   `argsort` on a random matrix instead of per-row `randperm`. At 15.3 min/set
   the sweep is ~2.3 h; this should roughly halve it.
5. **Full sweep** — S ∈ {32, 128, 256} × T ∈ {0.7, 1.0, 1.3}, plus a
   confidence-commit set.
6. **O2 metric harness** — validated against A's 8 existing sample sets, storing
   full similarity distributions (max identity vs train, and vs **test as
   control** — the gap is the signal) rather than counts. Low-complexity masking
   via `src/07_lowcomplexity.py` is mandatory before any near-duplicate count.
7. **MMseqs2 under WSL** — no Windows build exists. `sudo apt-get install -y
   mmseqs2` in Ubuntu. Blocks the alignment-based near-duplicate search.
8. **`notes/generator_b_card.md`** — the Phase 4 / H2 deliverable.
9. **Push this branch.** Nothing is pushed; Person 3 cannot reach B's samples
   and Person 1 cannot see B's code.

Needed from Person 1:

- The four A `.pt` files — **membership inference on A only**. Everything else,
  including the ablation, needs code and a GPU, not checkpoints.
- Sign-off on the edits already made to `src/output_space.py` and
  `src/generators.py` (both are Person 1's files; the 21-way paths are untouched
  and the B paths are additive).
- The instructor's approval of the n-gram 18.00 baseline, since every "beats the
  baseline" claim in this note rests on it.
- The branch-naming convention, so this branch can be pushed under it.
