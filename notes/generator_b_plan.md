# Generator B — implementation plan (Person 2)

Generator B is the **non-autoregressive** arm of SeqGuard: a small denoising
diffusion model over the same frozen corpus, same tokeniser and same splits as
generator A. Its job is not to be a better protein model. Its job is to be a
*second* generator whose inductive bias differs from A's so that the
memorisation audit (O2) and the provenance detector (O3) have two genuinely
different things to measure, and so "diffusion memorises more than
autoregressive" can be stated as a measured contrast rather than a guess.

Everything below is scoped to the benign frozen corpus described in
`notes/data_card.md` (10 model organisms, pathogen-free allowlist, 50–500
residues). No new data is collected, no new organisms are added, and nothing in
this plan optimises for biological function — the model is a ~5M-parameter
teaching-scale density model that exists to be audited.

---

## Amendments, 2026-12-02 — read these before the plan body

H1 closed on 2026-11-30 and generator B's Phase 0/1 code is written and
gated. Ten things below changed. Where this section and the plan body
disagree, this section wins.

1. **B is compared against generator A's Transformer arm**, not the LSTM.
   The LSTM scored better (15.87 against 16.52 val ppl) and is 6–12× cheaper
   per epoch, so it is becoming the project's default A — but B is a
   bidirectional Transformer matched to the Transformer's **4,879,125**
   parameters, and comparing it against an LSTM would differ in architecture
   family *and* training objective at once. The LSTM is reported as a third
   point. Decided before training, because it is unfixable afterwards.

2. **The trainer is `src/08_train_diffusion.py`.** `06_` and `07_` are taken
   by `06_curves.py` and `07_lowcomplexity.py`.

3. **Training uses the fixed 502 canvas, not per-batch dynamic width**
   (reversing §4). With a dynamic width the fraction of the canvas that is
   PAD depends on batch composition, so B would learn a PAD prior that does
   not match the 502-wide canvas it is sampled on — and that mismatch lands
   directly on the two numbers B is judged by, where it places EOS and its
   malformed-sample rate. Costs roughly 2× the compute. Worth it.

4. **B's sampler must fold its knobs into `generate.stream_seed`.** Person 1
   sampled A's two arms at `--seed 0` each and got 71.5% position identity
   across the first batch against a 6.6% background — two competent models of
   one corpus assign similar probabilities, so an identical draw stream picks
   the same residue most of the time, and the artifact reads exactly like a
   memorisation finding. `stream_seed` folds in arch, temperature and top_k;
   B's step count and commit rule change its output without changing any of
   those, so they go in through the `which` discriminator. Done in
   `generate_diffusion.py`.

5. **Mask low-complexity regions before any near-duplicate count**, using
   the existing `src/07_lowcomplexity.py`. At temperature 0.7, 73.5% of A's
   Transformer residues are compositionally degenerate and raw 10-mer overlap
   inflates ~50×, almost all of it poly-Q. A hand-written exact-match script
   would report that inflation as memorisation.

6. **The NLL bound is reported twice** — over the whole canvas, and over
   residue/EOS positions only. Measured at epoch 2 of the real run: canvas
   5.82 against content 18.51. The canvas figure is deflated by a tail of
   trivially-predictable PAD (~40% of positions at median length) and moves
   barely at all while the content figure moves properly. **Quote the content
   figure.** Neither is comparable to A's 16.52.

7. **B trains for 30 epochs, not 60, and not 20.** The plan body budgets
   "2–3× A's wall clock" and an earlier amendment said 60 epochs, reasoning
   that B supervises only the masked fraction of each canvas and so gets about
   half A's gradient signal per epoch. **That reasoning is refuted by
   measurement.** In the seed-0 run B's validation bound was effectively
   converged by epoch 25 (val canvas flat at 5.59 for four consecutive
   epochs) and its *training* loss was static for the last eight epochs,
   oscillating inside ±0.002 with no trend. A further 30 epochs would cost
   2.3 h to confirm a flat line.

   30 is the number for a second reason that outranks convergence: **both A
   arms ran 30 epochs.** A difference in training budget between A and B
   would confound every A-vs-B comparison, which is exactly what forced
   Person 1 to discard run 1 and redo it. Seeds 1 and 2 therefore also get
   30 epochs.

8. **Measured, not estimated: 4.6 min/epoch** (277 s, 88k canvas-tok/s,
   batch 16, bf16 + fused SDPA, peak VRAM 0.25 GiB of 6). Sampling 1000
   sequences takes ~22 min at S=256 and ~2.6 min at S=32. At the 30 epochs of
   amendment 7 that is ~2.3 h of training plus ~3 h for the full sample sweep,
   so one seed is ~5.3 h and **three seeds is ~16 h, which is affordable** —
   the three-seed rule is back on for B.
   §6's "budget 2–3× A's wall clock" was wrong because it anchored on A's
   22–45 min/epoch, and `notes/generator_a_run2.md` says fused attention had
   not been pulled when that run executed. Do not anchor a budget on another
   arm's throughput without checking which optimisations were live in it.

9. **B ships a `best.pt`/`last.pt` pair**, not just `best.pt`. Best-vs-last
   is the project's one real memorisation signal so far: at identical
   temperature, A's overfitted checkpoint shows 3.4× (LSTM) and 3.8×
   (Transformer) the masked overlap of its best checkpoint, and it survives
   low-complexity masking.

10. **B underfits rather than overfitting, so the overfitted subject has to be
   manufactured.** Through epoch 13 of the 30-epoch run the validation bound
   improved every epoch while the *training* loss went flat (1.6340 → 1.6354
   → 1.6357 → 1.6334). Both plateauing together is underfitting, not
   memorisation, so `last.pt` at epoch 30 will be ≈ `best.pt` and the
   best-vs-last contrast will not exist for B on its own. The contrast comes
   instead from the Phase-2 overfit control plus a **reduced-training-set arm**
   (25% / 50% of train), which the regularisation ablation needs anyway and
   which is guaranteed to memorise. Raising B's capacity to force overfitting
   is **not** an option: it breaks the parameter match to A and confounds the
   whole audit.

Also added, not in the original plan: `--eval-batches` (default 100) caps
validation per epoch. The bound costs `--eval-draws` forward passes per
sequence, so the full val split at 8 draws adds ~30% to every epoch for a
number already stable on a subset. Reported figures use
`--eval-batches 0 --eval-draws 32`.

---

## 0. The one decision to make before writing code

The brief says "diffusion or flow matching over sequence embeddings". Two
realisable options:

| | **B1 — discrete masked diffusion** (recommended) | **B2 — continuous embedding diffusion** |
|---|---|---|
| Forward process | each token independently replaced by `MASK` with prob. depending on t | Gaussian noise added to the token embedding vectors |
| Denoiser output | 22-way categorical per position (reuses A's head shape) | a vector per position, then nearest-neighbour / learned readout to tokens |
| Failure mode | few; the loss is cross-entropy and it trains like a masked LM | embedding collapse, rounding errors, samples that decode to near-uniform residues |
| Comparability to A | direct — same head, same loss family, same tokens | needs an extra decode step that A doesn't have, so a difference might be the decoder |
| Literature anchor | D3PM absorbing state / masked diffusion LMs | latent diffusion for sequences |

**Recommendation: build B1.** It is the version that can be made to work and
defended in a viva in the time available, it keeps the only difference from A
down to *objective + attention direction*, and it is still unambiguously not an
autoregressive model. If you want the embedding-space arm, add it behind
`--space embedding` **after** B1 produces valid samples, and treat it as a
stretch result, not the headline. If the brief's wording is non-negotiable with
your instructor, flip the order — but then budget a week, not two days.

The rest of this plan assumes B1, with the B2 hooks noted where they land.

---

## 1. Constraints inherited from stage 1 (do not break these)

1. **Tokeniser is frozen.** `src/tokenizer.py` says so, and every A checkpoint
   bakes in the ids. Generator B must **not** add a `MASK` token to the shared
   vocabulary.
   *Resolution:* B's embedding table is `len(tok) + 1` rows wide and uses index
   `len(tok)` (= 24) as the mask state. It is a property of model B only, never
   written into `vocab_*.json`. Assert `MASK_ID == len(tok)` at construction so
   a future vocabulary change fails loudly instead of silently aliasing a
   residue.
2. **Splits are frozen.** Train on `train.fasta` only, select on `val.fasta`,
   touch `test.fasta` once at the very end. Verify the three sha256s in the data
   card before the first real run.
3. **Sample format is fixed.** FASTA + sidecar JSON, exactly as
   `src/generate.py:write_samples` writes it. Import that function; do not
   reimplement it. H2 is blocked the moment the format drifts.
4. **Three seeds, with uncertainty.** Seeds 0, 1, 2 for every headline number.
5. **Length must come from the model.** A learns where to stop via EOS. If B
   instead draws its lengths from the empirical training length distribution,
   two things break: the length channel is handed to B for free (making O3's
   detector look artificially weak on B) and the memorisation numbers are no
   longer attributable to the model. B emits EOS/PAD on a fixed canvas and its
   length distribution is *reported*, never copied.

---

## 2. Output space: 22 classes for B, and why that is not cheating

A's head is 21 wide (20 residues + EOS) because an autoregressive model stops
at EOS and never needs PAD as an output. B denoises a fixed-width canvas, so
every position must receive a label — including positions past the end of the
sequence.

Add to `src/output_space.py` (new functions, do not touch the existing ones):

```python
def predictable_tokens_b(tokenizer):   # residues + [EOS, PAD]  -> 22 slots
def build_index_maps_b(tokenizer):     # same contract as build_index_maps
```

Slots 0..19 residues, 20 EOS, 21 PAD — so A's slot numbering is a prefix of B's
and any shared plotting code still reads. Self-test it in the same `main()`
style the file already uses.

Validity rule, asserted at sampling time: a sample must be
`residues* EOS PAD*`. Anything else (a residue after EOS, no EOS at all) is
counted and reported as a malformed-sample rate, not silently cleaned. That
rate is itself a result — it is the price of non-autoregressive generation and
it belongs in the report.

---

## 3. Files to add

| File | Contents | Runnable alone? |
|---|---|---|
| `src/diffusion.py` | mask schedule, forward corruption `q(x_t \| x_0)`, loss, sampler loop | yes — self-tests the schedule and the corruption statistics |
| `src/model_diffusion.py` | `SeqGuardDiffusion`: bidirectional Transformer denoiser + timestep conditioning | yes — shape, **bidirectionality**, padding and param-count tests |
| `src/08_train_diffusion.py` | training loop (mirrors `05_train.py` structure and CLI) | yes — `--limit 64 --max-batches 3 --device cpu` smoke run |
| `src/generate_diffusion.py` | sampling CLI, imports `check` and `write_samples` from `generate.py` | yes |

Numbered 08, not 06: `06_curves.py` and `07_lowcomplexity.py` exist. No Colab
driver — B trains locally on an RTX 3050 in 4.6 min/epoch, so there is nothing
for Colab to do.

Do **not** shrink `--canvas` to make a smoke run faster. The corpus filter
allows 500 residues, so any width below 501 refuses real sequences outright,
which is intended. Use `--limit` and `--max-batches` instead.

Register `"diffusion"` in `src/generators.py:ARCHS` so `load_generator` works
on a B checkpoint with no new code anywhere downstream — this is what lets
Person 3 and the O2 scoring code load A and B through one call.

`src/generators.py` currently builds every model with `n_out=len(out_to_vocab)`
from the 21-way map; branch on arch so `"diffusion"` gets the 22-way map and
the `+1` embedding row.

---

## 4. The model

Same hyperparameters as generator A, deliberately: `d_model=256`,
`n_layers=6`, `n_heads=8`, `d_ff=1024`, `max_len=502`, `dropout=0.1`. That
lands at ~4.9M parameters, matching A's 4.88M/4.96M to within ~2%. **Record the
exact count in the report** — a memorisation comparison between models of
different capacity is not a comparison of architectures.

Three differences from `model_transformer.py`, and only three:

1. **No causal mask.** Every position attends to every non-pad position. The
   test that matters here is the *mirror image* of A's `test_causality`: assert
   that perturbing a late input token *does* change an early output logit. A
   denoiser that is accidentally causal still trains and still samples; it just
   quietly becomes a worse autoregressive model, and the architectural contrast
   the whole project rests on disappears.
2. **Timestep conditioning.** Sinusoidal embedding of `t`, passed through a
   2-layer MLP to `d_model`, added to the token+position embeddings. Simplest
   thing that works; AdaLN is not worth the parameters here.
3. **22-way head** (§2), embedding table `len(tok)+1` wide (§1).

Pad positions beyond the canvas content are masked in attention and excluded
from the loss, same `IGNORE_INDEX` convention as `data.py`.

### Canvas and batching

Reuse `SequenceDataset` unchanged, but **not** `collate` — B needs its own
`diffusion.collate_canvas`, because A's collate builds shifted next-token
targets and B's target is the canvas itself.

For B: drop the BOS column (B has no left context to prime, and a column that
is constant and never predicted is a wasted position), and build the target as
`residues + EOS + PAD...` to a **fixed 502 width**, with a per-row `n_valid`
recorded for reporting.

Superseding the original plan here: training uses the same fixed width as
sampling, not a per-batch dynamic width. See amendment 3. Every canvas
position is supervised — `n_valid` is reported, never used to mask the loss,
because at sampling time the model has to label every position including the
PAD tail.

---

## 5. The diffusion process

Absorbing-state ("masked") discrete diffusion, continuous-time formulation —
fewer moving parts than a 1000-step discrete schedule and the sampler step count
becomes a free knob at inference.

- **Forward:** draw `t ~ U(0,1)`, mask each position independently with
  probability `p(t)`. Use `p(t) = t` (linear) as the default; keep cosine behind
  a flag for the ablation.
- **Loss:** cross-entropy on masked positions only, weighted `1/p(t)` (the
  standard masked-diffusion ELBO weighting). Unmasked positions contribute
  nothing. Clamp `p(t)` to `[1e-3, 1]` or the weight explodes on the first
  batch and the run dies at step 3.
- **Reverse / sampler:** start from an all-`MASK` canvas of width 502. Over `S`
  steps, predict all positions, then commit a subset. Two commit rules, both
  worth having:
  - *random* — unmask a random `1/S` fraction. Faithful to the ELBO.
  - *confidence* — unmask the highest-confidence positions first. Better
    samples, biased distribution.
  Default the **headline** sets to `random` with `S=256`, because that is the
  model's actual distribution — the same reasoning that makes A's headline
  temperature 1.0 with no top-k. Confidence decoding is a separately-labelled
  set, never mixed in.
- **Sweep knobs** (B's analogue of A's temperature sweep): `S ∈ {32, 128, 256}`
  and categorical temperature at the unmasking draw `∈ {0.7, 1.0, 1.3}`. Label
  every set in the tag and the sidecar JSON.

Write the sweep knobs into the sidecar JSON under the same keys where it makes
sense (`temperature`, `seed`) plus new ones (`steps`, `commit_rule`,
`malformed_frac`) so Person 3's loader needs no special case for B.

### Evaluating B honestly

B cannot report exact perplexity. What it can report is the **ELBO-based NLL
upper bound** per token, via Monte-Carlo over `t` (≥ 32 draws per sequence,
fixed seed, same val split). State plainly in the report: *this is an upper
bound and is not the same quantity as A's exact perplexity; the two are not
directly comparable, and 18.00 is not its target.* Anyone who puts A's 18.04
and B's bound side by side in a table without that sentence has created a viva
question. The comparisons that **are** fair between A and B are all
sample-level: residue composition, length distribution, novelty,
nearest-neighbour similarity, membership-inference AUC, and detector AUC.

---

## 6. Phases, with a gate on each

**Phase 0 — wiring (local CPU, ~half a day).**
Verify the three split hashes. Write `output_space` B functions +
`model_diffusion.py` + `diffusion.py` with their self-tests. Run each file
directly.
*Gate:* bidirectionality test passes, 22-way maps round-trip, forward
corruption at `t=0.5` masks ~50% of real positions (±2% over 1000 draws),
parameter count within 5% of A.

**Phase 1 — smoke run (local CPU, ~1 hour).**
`python src/06_train_diffusion.py --limit 64 --epochs 1 --batch-size 8 --max-batches 3 --out models/smoke_b`
then sample 8 sequences at `S=16`.
*Gate:* loss is finite and falls; a checkpoint round-trips through
`load_generator`; samples contain no illegal characters and no special-token
text (`generate.check` already asserts both).

**Phase 2 — overfit 200 sequences (local or Colab, ~1 hour).**
Train to near-zero loss on 200 training sequences.
*Gate:* the model reproduces training sequences nearly verbatim. This is the
**positive control for the entire memorisation audit** — if a deliberately
overfit model does not show up as memorising under your O2 metrics, the metrics
are broken, not the model. Keep this checkpoint and the numbers; it is a figure
in the report, not a throwaway.

**Phase 3 — real training (Colab GPU, seeds 0/1/2).**
Full `train.fasta`, ~20 epochs, AdamW `lr=3e-4`, `wd=0.01`, clip 1.0,
checkpoint every epoch to Drive (`save_checkpoint` already does this; the
50-minutes-then-disconnect warning in `data.py` is real). Early stopping on the
val ELBO bound. Diffusion needs more epochs than A to reach comparable sample
quality — budget 2–3× A's wall clock and do not "fix" it by shortening the
schedule.
*Gate:* val bound improves and plateaus; sampled length distribution overlaps
the corpus 50–500 range; malformed-sample rate under ~5%; unique-sample
fraction reported.

**Phase 4 — H2 handoff (hard deadline; Person 3 is blocked).**
Ship, in `data/processed/samples/`:
- 1000 headline samples per seed (`S=256`, random commit, temperature 1.0),
- the labelled sweep sets,
- every sidecar JSON,
- a short `notes/generator_b_card.md`: parameter count, epochs, seeds, val
  bound, malformed rate, termination/EOS rate, unique fraction, and the
  explicit note that B's head is 22-way and B's NLL is an upper bound.

Tell Person 3 in writing which set is the headline one. Their
cross-generator result is only meaningful if A's headline and B's headline were
drawn under matched conventions (both the model's own distribution, no
confidence decoding, no top-k).

**Phase 5 — feeds the rest of your track.**
The regularisation ablation (dropout, early stopping, L2, training-set size —
one factor at a time) runs on **both** A and B through the same two training
CLIs. Because `06_train_diffusion.py` mirrors `05_train.py`'s flags, the
ablation is a loop over flags rather than new code. Write the ablation runner
once, point it at either script.

---

## 7. Risks, and what to do about each

| Risk | Signal | Response |
|---|---|---|
| Denoiser accidentally causal | the mirror-causality test fails, or samples look suspiciously A-like | fix the mask; this invalidates the architectural contrast, so re-run from Phase 1 |
| Loss spikes to NaN early | step 3–10 | clamp `p(t)`; check the `1/p(t)` weight; lower lr to 1e-4 |
| All-PAD or all-EOS samples | malformed rate near 100% | the canvas target is wrong — check that EOS is placed once and PAD fills the rest; verify on the Phase-2 overfit model |
| Samples hit the 502 canvas with no EOS | low EOS rate | same failure A's README warns about; a detector then separates on length alone. Report it, don't post-process it away |
| Colab disconnects | run dies at epoch 14 | `--out` on Drive, `--resume` from `last.pt` (already supported in A's loop; keep the same flags) |
| Diffusion underfits in the time available | val bound plateaus high, samples near-uniform composition | acceptable *as a reported result* if the sample-level metrics still work; a weak-but-honest B is a usable second generator, a silently-tuned-on-test B is not |
| Capacity mismatch with A | parameter counts differ | fix before Phase 3; afterwards the whole A-vs-B memorisation claim is confounded |

---

## 8. Definition of done

- `python src/diffusion.py`, `python src/model_diffusion.py`,
  `python src/output_space.py` all pass their self-tests.
- `load_generator("models/diffusion_seed0/best.pt")` returns a working model
  with no arch flags repeated.
- Three seeds trained, `history.json` per seed, checkpoints kept.
- Headline + sweep sample sets in the stage-1 format with sidecar JSON,
  shipped to Person 3 (H2 closed) and acknowledged.
- `notes/generator_b_card.md` written, including the 22-way head and
  upper-bound-NLL caveats.
- Phase-2 overfit positive control kept, with its O2 numbers, as the audit's
  sanity check.
- The O2 method section can state, in one sentence each: what B is, what
  differs from A and what does not, and why the difference in measured
  memorisation is attributable to the architecture.
