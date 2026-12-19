# SeqGuard

Auditing generative protein-sequence models for memorisation and provenance.
CS320 term project.

Two questions, measured rather than asserted:

1. **Memorisation.** Does a sequence generator invent new sequences, or reproduce
   ones it memorised during training?
2. **Provenance.** Given a sequence, can we tell whether a model generated it?

Only benign, public data is used — a 10-organism allowlist from Swiss-Prot. See
[docs/01_dataset_and_baseline.md](docs/01_dataset_and_baseline.md).

## The report

| chapter | contents |
|---|---|
| [01. Dataset and baseline](docs/01_dataset_and_baseline.md) | the frozen corpus, filtering, clustered splits, tokeniser, n-gram reference |
| [02. Generator A](docs/02_generator_a.md) | the autoregressive arms: Transformer and LSTM |
| [03. Generator B](docs/03_generator_b.md) | the non-autoregressive arm: masked discrete diffusion |
| [04. Memorisation audit (O2)](docs/04_memorisation_audit.md) | what the models write, what their weights know, and what reduces leakage |
| [05. Provenance detector (O3)](docs/05_provenance_detector.md) | passive detection, calibration, evasion, cross-generator transfer |

## Headline results

**The corpus.** 56,535 sequences, 30,891 clusters at 50% identity — roughly 45%
of the corpus is homologous to something else in it, which is why splits are
cluster-based and not random. Frozen at train 45,461 / val 5,447 / test 5,627.

**The generators.** All three are capacity-matched to within 1.7%, so a
memorisation comparison between them is a comparison of architectures.

| | params | val | test | notes |
|---|---:|---:|---:|---|
| n-gram reference (order 4) | — | 18.00 | **18.04** | what every generator must beat |
| A — Transformer | 4,879,125 | 16.52 | **16.69** | ppl, epoch 14; overfits after its turning point |
| A — LSTM | 4,963,965 | 15.87 | **16.15** | ppl, epoch 6; the better generator here; overfits hard |
| B — diffusion | 4,945,558 | 17.275 | **17.283** | content bound, epoch 29: an ELBO upper bound, **not** a perplexity; never overfits |

Each generator is the checkpoint chosen on validation; test was scored once, by
`src/14_test_eval.py`.

B's bound and A's perplexity are **different quantities** over heads of different
width. Any head-to-head claim comes from the sample-level metrics, which are
architecture-blind.

**Memorisation (O2).** Two metrics that measure different things and do not
correlate:

| | A Transformer | A LSTM | B diffusion |
|---|---:|---:|---:|
| membership inference AUROC, `best.pt` | 0.6190 | 0.6101 | **0.5102** |
| membership inference AUROC, `last.pt` | 0.7524 | **0.8106** | **0.5095** |
| members recovered at 0.1% FPR, `last.pt` | 8.9% | **12.65%** | 0.3% |
| output-level containment, train − test | +0.0063 | +0.0028 | **+0.0000** |

A leaks membership and B is statistically indistinguishable from no leakage, on
an attack validated against a diffusion model that provably memorised (0.7485).
**Dropout 0.3 plus early stopping** is the recommendation: over-training is the
largest single lever for A (+0.265 AUROC) and dropout nearly removes that penalty
in the Transformer, at no cost in quality. Weight decay at 0.01 does nothing.

Nine of eleven long verbatim matches turned out to be protein-family redundancy —
histones, Ras GTPases, homeobox proteins — not memorisation of a training entry.

**Provenance (O3).** A frozen ESM-2 (8M) backbone with an 82K-parameter MLP head:

| | AUROC [95% CI] | TPR@5%FPR |
|---|---|---:|
| locked test, `filtered` | **0.954** [0.950, 0.958] | 0.769 |
| locked test, `crop128` (length-invariant) | 0.864 [0.857, 0.871] | 0.401 |
| **zero-shot A → B** (autoregressive-trained, diffusion-tested) | **0.978** [0.973, 0.982] | 0.871 |
| strongest from-scratch model (1D-CNN, 191K) | 0.685 [0.674, 0.696] | 0.179 |

Evolutionary pretraining, not data volume, is what works: 16× more training data
lifted the from-scratch CNN by +0.089 AUROC and it still trails by +0.267.

## What a clone gives you

`git clone` is the whole project. There is no second archive to find, and the
`.pt` files come down as real weights through Git LFS, not as pointer stubs —
a GitHub **ZIP download does not resolve LFS**, so always clone.

A fresh clone was taken and checked on 19 December 2026: the five checkpoints
arrive at full size, and `python src/15_verify.py all` reproduces every
headline number in the report from it, including the three published
validation figures to within 0.004 perplexity.

| | in the clone | notes |
|---|---|---|
| frozen splits, clusters, corpus | yes | `clusters.tsv` included; splits carry their sha256 |
| generator A checkpoints, both arms, `best` and `last` | yes | ~59 MB each, via LFS |
| O3 detector weights | yes | `models/o3/` |
| all sample sets, O2 and O3 result JSONs | yes | the audit runs from these without retraining |
| **generator B checkpoints** | **no** | see below |
| ablation-arm checkpoints | no | regenerable: each arm's `train_subset_indices.json` is committed |
| raw Swiss-Prot download | no | 280 MB, and not needed — `data/processed/corpus.fasta` is committed. `data/raw/reldate.txt` pins the release |

**The one real gap.** `models/diffusion_seed0/{best,last}.pt` and
`models/diffusion_overfit200/last.pt` are not in the repository. Their sha256
digests are recorded in `docs/03_generator_b.md`, every number computed from
them is committed, and `.gitignore` already admits them — but the weights
themselves live on the machine that trained them. Without them, generator B's
audit can be read but not re-run. Whoever holds them should push them:

```bash
git add models/diffusion_seed0/best.pt models/diffusion_seed0/last.pt \
        models/diffusion_seed0/history.json models/diffusion_overfit200/last.pt
git commit -m "Commit generator B's checkpoints"
git push origin main
```

That is about 180 MB of LFS, on top of the 236 MB already stored.

## Setup

Python 3.10 or 3.12 (not 3.14 — PyTorch wheels lag new releases).

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproducing the corpus

The raw Swiss-Prot download is not in git. All scripts use paths relative to the
project root, so run them from here.

```bash
mkdir -p data/raw && cd data/raw
curl -O https://ftp.expasy.org/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz
curl -O https://ftp.expasy.org/databases/uniprot/current_release/knowledgebase/complete/reldate.txt
gunzip uniprot_sprot.fasta.gz
cd ../..

python src/01_filter.py
```

`data/processed/corpus.fasta` is committed, so rebuilding is only ever a
verification step — check the sha256 against chapter 01. Note that
`current_release` now points past 2026_04; reproducing the exact corpus needs the
archived 2026_04 release.

## Pipeline

| script | does | where |
|---|---|---|
| `src/01_filter.py` | Swiss-Prot → filtered corpus + counts | local |
| `src/02_cluster_split.py` | cluster at 50% identity → frozen train/val/test | Colab |
| `src/04_ngram_baseline.py` | n-gram reference baseline + split check | local |
| `src/05_train.py` | train generator A (Transformer or LSTM) | Colab |
| `src/generate.py` | sample from a generator A checkpoint | Colab |
| `src/06_curves.py` | redraw generator A's training curves | local |
| `src/07_lowcomplexity.py` | training-set overlap, raw and low-complexity-masked | local |
| `src/08_train_diffusion.py` | train generator B | local |
| `src/generate_diffusion.py` | sample from a generator B checkpoint | local |
| `src/09_eos_decode_test.py` | is B's length distribution a decoding artifact? | local |
| `src/10_overfit_gap.py` | does a model score its training data better than unseen data? | local |
| `src/11_o2_metrics.py` | **metric 1** — does the output copy the training data? | local |
| `src/12_fix_arm_config.py` | repair tool for checkpoints with unloadable arm metadata | local |
| `src/13_membership_inference.py` | **metric 2** — do the weights reveal membership? | local |
| `src/14_test_eval.py` | final held-out test evaluation of generators A and B | local |
| `src/15_verify.py` | prints every headline number back out of the released artefacts | local |
| `src/08_o3_baselines.py` | k-mer LogReg and Length-Only detector baselines | local |
| `src/08b_o3_anomaly.py` | real-only kNN5 unsupervised anomaly detection | local |
| `src/09_o3_train_detector.py` | train the 1D-CNN motif detector | Colab |
| `src/10_o3_esm_probe.py` | train the frozen ESM-2 linear and MLP probes | Colab |
| `src/10b_o3_scale16k.py` | the 16k + 16k data-scaling ablation | Colab |
| `src/11_o3_evaluate.py` | locked test blocks 1–2: headline, calibration, evasion | Colab |
| `src/11c_o3_crossgen.py` | locked test block 3: bidirectional cross-generator | Colab |
| `src/11b_o3_block4_shifts.py` | locked test block 4: checkpoint and temperature shift | Colab |
| `src/12_o3_figures.py` | render the nine report figures | local |
| `src/o3_demo.py` | live passive detector CLI | local |

**Libraries, not steps:** `src/tokenizer.py` (the frozen tokeniser),
`src/data.py` (datasets, padded batches, checkpoints), `src/output_space.py` (the
21-way and 22-way output spaces), `src/model_transformer.py`, `src/model_lstm.py`
and `src/model_diffusion.py` (the three generators), `src/diffusion.py` (B's
schedule, loss and sampler), `src/generators.py` (load any generator by name),
and for the detector `src/eval_harness.py`, `src/o3_data.py`, `src/o3_models.py`,
`src/o3_perturb.py`, `src/o3_fast_generate.py`.

Colab drivers exist where a step needs a GPU or a tool with no Windows build:
`src/02_cluster_split_colab.ipynb`, `src/05_train_colab.ipynb`, and
`src/o3_{train,esm,generate,scale16k,eval,block4,crossgen,demo}_colab.ipynb`.

Run the model files directly before any training run — they self-test shape,
padding, parameter count and, critically, direction: `test_causality` for A's
arms, and its mirror image for B's denoiser. A broken causal mask does not crash;
it makes the loss fall faster than it should and the samples come out as noise.

## Repository layout

```
docs/            the report: five chapters, figures and raw run logs
src/             all code, numbered in pipeline order
data/processed/  the frozen corpus, splits, vocabularies, samples and results
  splits/        train/val/test FASTA, the split report, cluster membership
  samples/       every generated sample set, FASTA plus sidecar JSON
  samples_run1/  the superseded first run, kept only as evidence - read its README
  o2/            memorisation audit results, nothing summarised away
  o3/            detector results, one JSON per evaluation block
models/          trained checkpoints (mostly gitignored; see below)
```

**Sample set names are self-describing**, so a filename is enough to know what a
set is:

    transformer_t0.7_seed0.fasta         A, temperature 0.7, seed 0
    diffusion_s256_random_t1.0_seed0     B, 256 steps, random commit, t1.0
    diffusion_last_...                   drawn from last.pt, not best.pt
    diffusion_overfit200_...             a deliberately broken control, NOT B
    genB_base_10k.fasta                  B's 10,000-sequence detector handoff set
    abl_*                                a regularisation-ablation arm

**Most checkpoints are not in git** — ~59 MB each. Retrain from the scripts, or
use the hashes recorded in the chapters. What *is* committed is committed on
purpose: generator A's four checkpoints, so the headline perplexities can be
recomputed without a GPU; the detector's bundled probe (~332 KB); and every
`models/*/train_subset_indices.json`, which records exactly which training
sequences a reduced-data arm saw and is **not recoverable from the checkpoint** —
the audit cannot run without it. All of these come down through Git LFS, so
clone the repository rather than downloading a ZIP. See *What a clone gives
you* above for what is missing and who has it.

## Ground rules

- The splits, once frozen, do not change. Every result is tied to them.
- The test set is used for nothing except final evaluation. The detector's test
  split was unlocked once, after every design choice was fixed on validation.
- Mask low-complexity regions before counting any near-duplicate. Without it,
  "memorisation" is mostly glutamine runs.
- Measure against train **and** test. Protein corpora are redundant, so the
  train-minus-test difference is the signal and the absolute level is the
  corpus's redundancy.
- Quote a caveat with its number. Several results here are upper bounds or floors
  rather than point estimates, and each chapter says which.

## Known gaps

Carried openly rather than quietly dropped:

- **Metric 1 has no validated positive control from a real model**, so its null
  results cannot be distinguished from insufficient sensitivity
  ([04](docs/04_memorisation_audit.md)).
- **No homology search.** MMseqs2 has no Windows build, so exact matching is all
  that runs locally; diverged copies are not found, which makes metric 1's null
  weaker than its positive findings.
- **Single-seed figures, by decision.** Every generator reports seed 0 only, so
  no figure here carries a seed-to-seed interval. Effects of 0.25–0.30 are safe
  at this scale; differences of 0.03–0.06 are suggestive rather than settled.
- **Generator B's sampling sweep** (steps × temperature) was specified and not
  drawn ([03](docs/03_generator_b.md)).
