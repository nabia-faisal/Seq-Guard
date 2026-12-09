# Generator B — model card (H2 handoff to Person 3)

Person 2's deliverable for H2. Everything here is drawn from the committed
sidecar JSONs and `notes/generator_b_run1.md`; nothing is quoted from memory.

**Status: the cross-generator work is unblocked. The sweep sets are not ready.**
See "What is not here yet" at the bottom before planning around this.

---

## Which set is the headline

> **`data/processed/samples/diffusion_s256_random_t1.0_seed0.fasta`**

That is the one to pair against A's headline set. Use it, and not the others,
for the cross-generator result.

The second shipped set, `diffusion_last_s256_random_t1.0_seed0.fasta`, is the
same settings drawn from `last.pt` instead of `best.pt`. It exists because A's
`last.pt` is overfitted and the best/last contrast matters for the memorisation
audit. For detector work it is a secondary set, not the headline.

Two sets in `data/processed/samples/` are named `diffusion_overfit200_*`. They
are **not generator B** in any reportable sense — they come from a deliberately
overfitted 200-sequence control and are 99.5–100% malformed. Do not train or
test a detector on them.

## Conventions, and why they match A's

| | A (transformer) | **B (diffusion)** |
|---|---|---|
| temperature | 1.0 | **1.0** |
| top-k | None | **None** |
| decoding | the model's own distribution | **random commit — ELBO-faithful** |
| n | 1000 | **1000** |

B's commit rule is `random`, which is the rule faithful to the training
objective, i.e. the model's own distribution. A `confidence` commit rule exists
and produces visibly nicer samples from a *different* distribution; it is
deliberately **not** used for the headline set. So both generators' headline
sets are their own distributions with no decoding tricks on either side, which
is the condition your cross-generator comparison needs to mean anything.

## Numbers

**Model.** Masked discrete diffusion over a fixed 502-position canvas, linear
schedule, 256 denoising steps.

| | |
|---|---|
| parameters | **4,945,558** (+1.36% vs A's transformer — capacity matched by design) |
| epochs | 30, best at epoch **29** |
| seeds | **0 only.** One seed is a settled decision for B, not an omission |
| val bound (full-val, 32-draw) | **17.275** content, 5.252 canvas |
| best vs last | 0.019 apart on the full-val content bound |

**The headline sample set.**

| | |
|---|---|
| sequences | 1000, **1000 unique** |
| length | median 250, mean 259.8, max 499 |
| terminated | 95.3% |
| malformed canvases | **25.7%** — read the warning below |
| verdicts | ok 743, residue_after_eos 187, pad_before_eos 23, no_eos 47 |

For comparison, drawn from the same committed sidecars: A's transformer is
median 258 / mean 258.5, A's LSTM median 311 / mean 305.4, and the training
corpus is median 289 / mean 284.0.

## Three things to know before you train on this

**1. B's NLL is not comparable to A's.** B's head is 22-way (20 residues + EOS
+ PAD) and 17.275 is a Monte-Carlo **upper bound** over the diffusion ELBO. A's
16.52 is an exact perplexity over a 21-way head. Putting the two in one table
column without that sentence is a viva question. It should not affect detector
work, but it will affect any shared results table.

**2. The 25.7% malformed rate does not mean the FASTA is dirty.** A canvas is
"malformed" if it has residues after its EOS, PAD before its EOS, or no EOS at
all. The decoder takes everything before the first EOS, so the **shipped FASTA
is clean amino-acid sequence** and needs no filtering on your side. It is a
partial repair and must be described as one: the malformed rate is a property
of B's canvases, not of the file you are reading.

Relevant to you specifically: this was tested. Re-decoding the same canvases
three ways showed the cut discards a mean of 2 residues per canvas, so B's
length distribution is B's behaviour and not a decoding artifact
(`notes/run_logs/eos_decode_test.json`).

**3. Length is not a shortcut, and that is the good news.** B's median length
(250) sits beside A's transformer (258), with A's LSTM the outlier (311). A
detector trained on A-transformer and tested on B therefore cannot pass by
reading length alone. Worth checking anyway in your own feature-importance
pass, but the obvious confound is absent. B also hits the 500 cap twice in 1000
against the LSTM's 70, so it carries no length-ceiling giveaway either.

## File format

B's sidecar JSON is a **strict superset of A's** — every key in an A sidecar is
present in B's, with the same names and meanings. Your loader needs no special
case for B. B adds five keys of its own (`steps`, `commit_rule`, `canvas`,
`schedule`, `note`) and `stats` adds three (`malformed`, `malformed_frac`,
`verdicts`). FASTA headers follow A's pattern exactly:

    >diffusion_s256_random_t1.0_seed0_00001 temperature=1.0 seed=0 top_k=None length=219 terminated=1

## What is not here yet

- **The labelled sweep sets** — S ∈ {32, 128, 256} × T ∈ {0.7, 1.0, 1.3} plus a
  confidence-commit set. Not drawn. These are what your **evasion-robustness
  and sampling-setting robustness** work needs; the headline set alone is
  enough to start the cross-generator classifier. If your robustness curves
  need B at several temperatures, that is the blocking item and worth saying so.
- **Additional seeds** — not coming, by decision. If your multi-seed harness
  needs ≥3 seeds per generator, B gives one and that has to be handled in the
  uncertainty story rather than waited for.

## Provenance

Branch `generator-b-phase0`, **not yet pushed** — blocked on Person 1's
branch-naming convention. Until it is pushed, these files have to move by other
means. Training run: `notes/generator_b_run1.md`. Memorisation audit (O2):
`notes/generator_b_o2.md`.
