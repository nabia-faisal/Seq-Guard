# 03. Generator B — masked discrete diffusion

*Owner: Person 2.* A non-autoregressive second generator, capacity-matched to
generator A, so that the memorisation audit and the provenance detector have two
genuinely different model families to measure.

## Summary

- **Masked discrete diffusion** (absorbing state, continuous time) over a fixed
  502-position canvas, **4,945,558 parameters** — +1.36% against A's Transformer,
  inside the 5% capacity gate the audit requires.
- Best content NLL bound **17.275** at epoch 29, below the n-gram's 18.00, so B
  learned real structure. The bound is **not** comparable to A's exact perplexity.
- On the held-out **test** split the same checkpoint's content bound is
  **17.283**, below the n-gram's 18.04.
- **B never overfits.** Its validation bound falls monotonically to epoch 29 and
  never turns over, while both A arms bottom out and then drift up. This
  contradicts the project's stated expectation that diffusion would memorise more.
- B's residue composition is the **closest to the corpus of any generator here**
  (total variation 1.93% against A's 3.43% and 2.56%).
- **25.7% of canvases are malformed** — the price of non-autoregressive
  generation, reported rather than repaired. The shipped FASTA is still clean
  amino-acid sequence, because the decoder cuts at the first EOS.
- B hits the 500-residue length cap twice in 1000 against A's LSTM's 70, so it
  carries no length giveaway for the detector in
  [05_provenance_detector.md](05_provenance_detector.md).

## Method

### Why discrete, not embedding diffusion

The brief allowed "diffusion or flow matching over sequence embeddings". Two
options were costed; discrete masked diffusion was chosen and built.

| | **Discrete masked diffusion** (built) | Continuous embedding diffusion |
|---|---|---|
| Forward process | each token independently replaced by `MASK` with probability depending on *t* | Gaussian noise on embedding vectors |
| Denoiser output | 22-way categorical per position, reusing A's head shape | a vector per position, plus a learned readout |
| Failure modes | few; the loss is cross-entropy and trains like a masked LM | embedding collapse, rounding, near-uniform decodes |
| Comparability to A | direct — same head, same loss family, same tokens | needs a decode step A does not have, so a difference may be the decoder |
| Anchor | D3PM absorbing state / masked diffusion LMs | latent diffusion for sequences |

The decisive argument is comparability: discrete diffusion keeps the only
difference from A down to **objective plus attention direction**, which is what
makes an A-vs-B memorisation contrast attributable to architecture.

### Constraints inherited from stage 1

1. **The tokeniser is frozen.** B must not add a `MASK` token to the shared
   vocabulary. Its embedding table is `len(tok) + 1` rows wide and uses index
   `len(tok)` (= 24) as the mask state — a property of model B only, never
   written into `vocab_*.json`. `MASK_ID == len(tok)` is asserted at
   construction so a future vocabulary change fails loudly rather than
   silently aliasing a residue.
2. **The splits are frozen.** Train on `train.fasta`, select on `val.fasta`.
3. **The sample format is fixed.** FASTA plus sidecar JSON, written by
   `generate.py:write_samples`, imported rather than reimplemented.
4. **Length must come from the model.** B emits EOS/PAD on a fixed canvas and
   its length distribution is reported, never copied from the training
   distribution. Copying it would hand the length channel to B for free and
   make the detector look artificially weak on B.

### Output space: 22 classes

A's head is 21 wide (20 residues + EOS) because an autoregressive model stops at
EOS and never predicts PAD. B denoises a fixed-width canvas, so every position
must receive a label, including positions past the end of the sequence. B's head
is 22 wide: slots 0–19 residues, 20 EOS, 21 PAD — A's numbering is a prefix of
B's, so shared plotting code still reads. The additions to
[`../src/output_space.py`](../src/output_space.py) are new functions; the 21-way
paths are untouched.

A sample is valid if it is `residues* EOS PAD*`. Anything else is **counted and
reported** as a malformed rate, never silently cleaned.

### The model

Same hyperparameters as generator A, deliberately: `d_model=256`, `n_layers=6`,
`n_heads=8`, `d_ff=1024`, `max_len=502`, `dropout=0.1`. Three differences from
`model_transformer.py`, and only three:

1. **No causal mask.** Every position attends to every non-pad position. The
   test that matters is the mirror image of A's `test_causality`: perturbing a
   late input token *must* change an early output logit. A denoiser that is
   accidentally causal still trains and still samples — it quietly becomes a
   worse autoregressive model, and the architectural contrast the project rests
   on disappears.
2. **Timestep conditioning.** Sinusoidal embedding of *t* through a 2-layer MLP
   to `d_model`, added to the token and position embeddings. The timestep
   bottleneck is `d_t=128`, which is the only reason B fits the capacity gate:
   the obvious `d_t=256` lands at +2.7% and fails it.
3. **22-way head** and the `len(tok)+1` embedding table.

Training uses the same fixed 502 canvas as sampling, not a per-batch dynamic
width. With a dynamic width the PAD fraction depends on batch composition, so B
would learn a PAD prior that does not match the canvas it is sampled on — and
that mismatch lands directly on where it places EOS and on its malformed rate.
It costs roughly 2× the compute.

### The diffusion process

- **Forward:** draw `t ~ U(0,1)`, mask each position independently with
  probability `p(t) = t` (linear; cosine behind a flag).
- **Loss:** cross-entropy on masked positions only, weighted `1/p(t)` — the
  standard masked-diffusion ELBO weighting. `p(t)` is clamped to `[1e-3, 1]` or
  the weight explodes on the first batch.
- **Reverse:** start from an all-`MASK` canvas, and over *S* steps predict every
  position and commit a subset. Two commit rules: **random**, which unmasks a
  random `1/S` fraction and is faithful to the ELBO, and **confidence**, which
  unmasks the most confident positions first and produces nicer samples from a
  biased distribution. Headline sets use `random` with `S=256`, for the same
  reason A's headline temperature is 1.0 with no top-k: it is the model's actual
  distribution. Confidence decoding ships as a separately labelled set.

**The sampler folds its knobs into `generate.stream_seed`.** Person 1 sampled
A's two arms at `--seed 0` each and measured 71.5% position identity against a
6.6% background: two competent models of one corpus, given an identical stream
of uniform draws, pick the same residue most of the time, and the artifact reads
exactly like a memorisation finding. `stream_seed` folds in arch, temperature
and top-k; B's step count, commit rule and checkpoint change its output without
changing any of those, so they enter through the `which` discriminator.
**B's two headline sets are therefore on independent streams and are legitimately
comparable to each other, where A's best/last pair is not.**

### Evaluating B honestly

B cannot report exact perplexity. It reports an **ELBO-based NLL upper bound**
per token by Monte Carlo over *t*, at 32 draws on the full validation split. Two
distinctions that must travel with any B number:

- **Canvas and content bounds answer different questions.** The canvas bound
  averages over all 502 positions, ~40% of which are trivially predictable PAD,
  so it is optimistically small (5.252) and barely moves. The content bound
  restricts to residues and EOS. **Quote the content bound.**
- **Per-epoch bounds in `history.json` are not the headline figure.** They use 8
  draws on 100 validation batches; the headline uses 32 draws on full validation.
  The per-epoch series is for curve shape only.

## Results

### Training

Hardware: RTX 3050 Laptop (6 GB, sm86), torch 2.14.1+cu126, bf16 autocast, fused
SDPA, peak VRAM 0.25 GiB. 30 epochs in **2.28 h**, mean 273 s/epoch.

| | params | vs A's Transformer | best content bound | at epoch | canvas bound | vs n-gram 18.00 | min/epoch |
|---|---:|---:|---:|---:|---:|---:|---:|
| B (diffusion) | 4,945,558 | +1.36% | **17.275** | 29 | 5.252 | −0.73 | 4.6 |

Full-validation, 32-draw headline figures:

    best.pt (epoch 29): canvas 5.252  content 17.275
    last.pt (epoch 30): canvas 5.257  content 17.294

**B trains for 30 epochs because both A arms did.** A difference in training
budget between A and B would confound every A-vs-B comparison. Convergence
agrees: the validation bound was effectively flat by epoch 25 and training loss
moved 0.009 across epochs 13–30.

### Held-out test

Scored once, after training and checkpoint selection, by
`../src/14_test_eval.py --which b` (32 draws, seed 0, fp32, no autocast).
Source: `../data/processed/test_eval_b.json`.

| checkpoint | val bound | test bound | test canvas bound | test vs n-gram 18.04 |
|---|---:|---:|---:|---:|
| `best.pt` (epoch 29) | 17.275 | **17.283** | 5.144 | −0.75 |
| `last.pt` (epoch 30) | 17.294 | 17.301 | 5.149 | −0.73 |

Test is within 0.01 of validation for both checkpoints, and the recomputed
validation bound for `best.pt` matches the published 17.275. These are upper
bounds, like the validation figures.

### B never overfits

| | behaviour over 30 epochs |
|---|---|
| A Transformer | bottoms at epoch 14, then drifts up — overfits |
| A LSTM | bottoms at epoch 6, then climbs steadily — overfits hard |
| **B** | **monotone down to epoch 29; never turns over** |

`best.pt` and `last.pt` differ by **0.019** on the full-validation content bound.
For comparison, A's two checkpoints differ enough that masked near-duplicate
overlap changes by 3.4× and 3.8×.

Two readings, and both belong in the report:

1. **The objective is a regulariser.** Every training step sees a different
   random mask at a different noise level, so the model never sees the same
   input twice. An autoregressive model sees each sequence in exactly one
   factorisation, every epoch.
2. **B may be undertrained rather than immune.** 30 epochs was chosen to
   budget-match A, not because B converged by its own lights. B at epoch 60
   might overfit; that was not run.

Reading 2 is the honest caveat and must appear beside any claim built on reading
1. The defensible statement is *"diffusion did not overfit within a budget where
both A arms did"*, not *"diffusion resists memorisation"*.

**Consequence for the audit:** memorisation needs an overfitted subject, and B is
not one. The overfitted subjects are manufactured instead — a 200-sequence
positive control and the reduced-data arms. This was a decision, not a
workaround. See [04_memorisation_audit.md](04_memorisation_audit.md).

### Samples

Headline convention `--steps 256 --commit random --temperature 1.0 --seed 0`,
1000 sequences, 15.3 min per set.

| set | EOS | len min/med/mean/max | unique | malformed |
|---|---:|---|---:|---:|
| `diffusion_s256_random_t1.0_seed0` (best, ep 29) | 95.3% | 14/250/260/499 | 1000/1000 | **25.7%** |
| `diffusion_last_s256_random_t1.0_seed0` (last, ep 30) | 96.6% | 53/265/272/499 | 1000/1000 | **21.0%** |

`best` verdicts: ok 743, residue_after_eos 187, pad_before_eos 23, no_eos 47.
`last` verdicts: ok 790, residue_after_eos 143, pad_before_eos 33, no_eos 34.

Against the corpus (n=45,461, lengths 50/289/500) and against A:

| set | len median | <50 res | ≥495 | starts M | composition TV |
|---|---:|---:|---:|---:|---:|
| corpus | 289 | — | — | — | — |
| **B best** | 250 | 4 | **2** | 99.5% | **1.93%** |
| B last | 265 | 0 | 3 | 99.4% | 2.50% |
| A transformer t1.0 | 258 | 3 | 7 | 99.6% | 3.43% |
| A lstm t1.0 | 311 | 6 | **70** | 99.7% | 2.56% |

- **B's composition is the closest to the corpus of any generator in the
  project.** A non-autoregressive model that labels all positions jointly gets
  the marginal distribution right.
- **B hits the length cap twice, against the LSTM's 70.** The LSTM's uncapped
  sequences are a detector giveaway — a classifier could separate real from
  generated on length alone and it would look like a detection result without
  being one. B does not have that giveaway.

### The malformed rate, and the decode rule behind it

25.7% is five times the plan's 5% gate, and it is **reported, not repaired**. One
thing the stats line does not make obvious: `decode_row` takes everything before
the first EOS, so post-EOS residues are discarded and the sequences in the FASTA
are well-formed protein strings even where the canvas was not. Downstream
consumers receive clean input; the 25.7% lives in the sidecar's
`malformed_frac`, not in the file. "First EOS wins" is a documented and
defensible rule, but it **is** a partial repair and has to be described as one.

**The decode-artifact hypothesis was tested and is dead.** If the model sometimes
placed a spurious early EOS and kept writing, "first EOS wins" would
systematically truncate, and 187 sequences with content after EOS is exactly that
signature. Re-decoding the same canvases three ways:

| rule | median | gap to corpus |
|---|---|---|
| first EOS wins (ships) | 247 | −42 |
| last EOS wins | 248 | −41 |
| strip all EOS/PAD | 248 | −40 |

The cut discards a mean of **2 residues** per canvas and closes 4% of the gap.
**B writes short sequences because that is what B does.**

A methodological note worth keeping: "last EOS wins" is the wrong instrument and
nearly hid this. Only 3 canvases in 1000 hold more than one EOS, so first and
last coincide almost everywhere; on those 3 the cut discards a mean of 124
residues, which looks alarming and is 0.3% of the set. `strip` is what answers
the question.

### Shipped sample sets

| set | model | checkpoint | n | median len | use |
|---|---|---|---:|---:|---|
| **`diffusion_s256_random_t1.0_seed0`** | B | best | 1,000 | 250 | **the headline set** |
| `diffusion_last_s256_random_t1.0_seed0` | B | last | 1,000 | 265 | best/last contrast for the audit |
| `diffusion_last_s256_random_t1.0_seed{1..9}` | B | last | 1,000 each | — | batches behind the 10k set |
| **`genB_base_10k`** | B | last | 10,000 | — | **the detector handoff set** |
| `diffusion_overfit200_last_s256_random_t1.0_seed0` | **control, not B** | last | 200 | 437 | audit positive control |
| `diffusion_overfit200_last_s256_confidence_t1.0_seed0` | **control, not B** | last | 200 | 19 | commit-rule check |

`genB_base_10k.fasta` is ten 1000-sequence batches at seeds 0–9 under the
headline convention, from `models/diffusion_seed0/last.pt`. Headers are
renumbered globally but carry `batch_seed=` and `orig_id=`, so any sequence
traces back to the batch that made it. All 10,000 are unique and byte-identical
to the source batches.

**The `diffusion_overfit200_*` sets are not generator B in any reportable
sense.** They come from a deliberately overfitted 200-sequence control and are
99.5–100% malformed. Never train or test a detector on them.

### Conventions, and why they match A's

| | A (transformer) | **B (diffusion)** |
|---|---|---|
| temperature | 1.0 | **1.0** |
| top-k | None | **None** |
| decoding | the model's own distribution | **random commit — ELBO-faithful** |
| n | 1000 | **1000** |

Both generators' headline sets are their own distributions with no decoding
tricks on either side, which is the condition a cross-generator comparison needs
in order to mean anything.

B's sidecar JSON is a **strict superset of A's** — every key in an A sidecar is
present with the same name and meaning, so a loader needs no special case for B.
B adds `steps`, `commit_rule`, `canvas`, `schedule`, `note`, and `stats` adds
`malformed`, `malformed_frac`, `verdicts`. FASTA headers follow A's pattern:

    >diffusion_s256_random_t1.0_seed0_00001 temperature=1.0 seed=0 top_k=None length=219 terminated=1

## Limitations

- **B's bound is not A's perplexity.** B's head is 22-way and 17.275 is a
  Monte-Carlo upper bound over the diffusion ELBO; A's 16.52 is an exact
  perplexity over a 21-way head. The only defensible claim is *B's bound is
  17.275, below the n-gram's 18.00, so B learned real structure* — not *B is
  worse than A by 0.76*. Any head-to-head number has to come from the
  sample-level metrics, which are architecture-blind.
- **One seed.** Seed 0 only, a settled decision rather than an omission, so no B
  figure carries a seed-to-seed interval.
- **Never reached its own turning point**, so "B does not overfit" is bounded by
  the 30-epoch budget.
- **The sweep sets do not exist.** S ∈ {32, 128, 256} × T ∈ {0.7, 1.0, 1.3} plus
  a confidence-commit set were specified and not drawn. They are what
  sampling-setting robustness work would need; the headline set is enough for the
  cross-generator result.
- **The `confidence` commit rule is deliberately excluded from headline sets.**
  It samples a different distribution.

## Reproduce

```bash
python src/diffusion.py          # schedule and corruption statistics self-test
python src/model_diffusion.py    # shape, bidirectionality, padding, param count

python src/08_train_diffusion.py --epochs 30 --seed 0 --out models/diffusion_seed0

python src/generate_diffusion.py --checkpoint models/diffusion_seed0/best.pt \
    --n 1000 --steps 256 --temperature 1.0 --seed 0

python src/09_eos_decode_test.py --checkpoint models/diffusion_seed0/best.pt --n 1000

python src/14_test_eval.py --which b   # held-out test bound
```

Run the model file directly before any training run: the bidirectionality test is
the one that matters, for the reason given under "The model".

Do **not** shrink `--canvas` to make a smoke run faster — the corpus filter allows
500 residues, so any width below 501 refuses real sequences outright. Use
`--limit` and `--max-batches` instead. Reported bounds use
`--eval-batches 0 --eval-draws 32`.

Checkpoints are not in git (`models/` is ignored), so these are paths and hashes:

| path | SHA256 | MB |
|---|---|---:|
| `models/diffusion_seed0/best.pt` | `9b2fa5d0c18c3d202257cfbe44004414798d1ff628b46811ed6c1aaf76b0d404` | 59.4 |
| `models/diffusion_seed0/last.pt` | `4c558114dd7263faf37937302adc9ecbcc253e2bfe85ec2e5f3f6eeb807bdd3e` | 59.4 |

`models/diffusion_seed0/history.json` carries the per-epoch series, the model
config and the exact arguments.

## Files

| file | what it is |
|---|---|
| [`../src/model_diffusion.py`](../src/model_diffusion.py) | B's network: a bidirectional Transformer denoiser with timestep conditioning |
| [`../src/diffusion.py`](../src/diffusion.py) | mask schedule, forward corruption, loss, sampler loop, `collate_canvas` |
| [`../src/08_train_diffusion.py`](../src/08_train_diffusion.py) | trains B; `--train-frac` / `--subset-indices` run the reduced-data arms |
| [`../src/generate_diffusion.py`](../src/generate_diffusion.py) | samples from B; imports `check` and `write_samples` from `generate.py` |
| [`../src/09_eos_decode_test.py`](../src/09_eos_decode_test.py) | the EOS-decode test; result in `run_logs/eos_decode_test.json` |
| [`../src/14_test_eval.py`](../src/14_test_eval.py) | held-out test evaluation; results in `data/processed/test_eval_b.json` |
| [`../src/output_space.py`](../src/output_space.py) | `predictable_tokens_b` / `build_index_maps_b`, the 22-way path |
| [`../src/generators.py`](../src/generators.py) | `"diffusion"` registered in `ARCHS`, so one call loads A or B |
| `data/processed/samples/diffusion_*` | B's sample sets, FASTA plus sidecar JSON |
| `data/processed/samples/genB_base_10k.*` | the 10,000-sequence detector handoff set |
| `run_logs/eos_decode_test.json` | raw output of the decode test |

## Budgeting lesson

The pre-run estimate was 35–70 min/epoch; the actual figure is 4.6, wrong by 8×.
The estimate was anchored on A's measured 22–45 min/epoch, but fused attention
had not been pulled when A's run executed, so A's figure is fp32 with naive
attention materialising 502×502 score matrices. That bad estimate produced a
wrong decision — "ship seed 0 only, three seeds is unaffordable" — which was
retracted once the real figure landed. **Never anchor a budget on another arm's
throughput without checking which optimisations were live in that run.**
