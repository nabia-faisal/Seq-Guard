# What every file in this repository is

A map of the repo, written for a teammate or a marker opening it for the first
time. `README.md` says how to *run* the project; this says what each file *is*,
what it is for, and who owns it.

Ownership matters because three people work here. **P1** = Person 1 (dataset,
tokeniser, baseline, generator A, integration). **P2** = Person 2 (generator B,
memorisation audit). **P3** = Person 3 (provenance detector, evaluation).
A file marked P1 should not be edited by P2 without asking.

Scripts in `src/` are numbered in the order you would run them, `01` to `12`.
There is no `03`; it predates Person 2's work and the reason is not recorded
here. Every other number is present.

---

## Start here

| file | what it is |
|---|---|
| `README.md` | how to set up and run the project, step by step (P1) |
| `notes/FILE_GUIDE.md` | this file — what everything is |
| `notes/generator_b_card.md` | **generator B's summary sheet.** Start here if you want B's samples. Says which set is the headline one and how to use it (P2) |

---

## `src/` — the code

### Shared foundation (P1 — ask before editing)

| file | purpose |
|---|---|
| `tokenizer.py` | turns protein letters into numbers and back. Frozen: every trained model depends on it |
| `data.py` | loads sequences from file, batches them, saves and loads checkpoints |
| `output_space.py` | which output slots a model is allowed to predict. Has a 21-way path for A and a 22-way path for B |
| `generators.py` | one function that loads any model, A or B, from a checkpoint file |

### Stage 1 — build the dataset and the baseline (P1)

| file | purpose |
|---|---|
| `01_filter.py` | cleans the raw protein download into a usable corpus |
| `02_cluster_split.py` | splits the corpus into train/validation/test so that similar proteins never straddle two splits |
| `02_cluster_split_colab.ipynb` | the same split step, for running on Google Colab |
| `04_ngram_baseline.py` | the simple reference model everything else must beat |

### Stage 2a — generator A (P1)

| file | purpose |
|---|---|
| `model_lstm.py` | generator A, version 1: an LSTM |
| `model_transformer.py` | generator A, version 2: a small GPT-style model |
| `05_train.py` | trains either generator A model |
| `05_train_colab.ipynb` | the same training, for Colab |
| `06_curves.py` | draws the training graphs |
| `generate.py` | writes new sequences out of a trained generator A |

### Stage 2b — generator B (P2)

| file | purpose |
|---|---|
| `model_diffusion.py` | generator B's network. Fills in a masked canvas instead of writing left to right |
| `diffusion.py` | the maths around it: how to mask, how to score, how to sample |
| `08_train_diffusion.py` | trains generator B. Also runs the reduced-data arms with `--train-frac` |
| `generate_diffusion.py` | writes new sequences out of a trained generator B |

### Stage 2c — the memorisation audit, O2 (P2)

| file | purpose |
|---|---|
| `07_lowcomplexity.py` | finds boring repetitive stretches so they can be ignored. Without this, "memorisation" is mostly repeated letters |
| `09_eos_decode_test.py` | one-off check: are B's short sequences real, or a decoding mistake? Answer: real |
| `10_overfit_gap.py` | **does a model score its own training data better than unseen data?** The core memorisation test |
| `11_o2_metrics.py` | **does a model's output copy its training data?** Compares every generated sequence against training and against held-out data. `--selftest` proves it works |
| `12_fix_arm_config.py` | repair tool. Fixes checkpoints saved during a window when a bug made them unloadable. Keep it: the fix is not obvious if it happens again |
| `13_membership_inference.py` | **can you tell from the model whether a given sequence was in its training set?** The audit's second metric. `11_o2_metrics.py` asks what a model *writes*; this asks what its *weights* know, which a model can leak without ever writing a copy. `--selftest` proves it works |

---

## `data/processed/` — the data

| file | what it is |
|---|---|
| `corpus.fasta` | the cleaned protein corpus, 22 MB. Shared by all three people so everyone trains on identical data |
| `filter_counts.json` | how many sequences each cleaning step removed |
| `ngram_baseline.json` | the baseline model's score |
| `lowcomplexity_overlap.json` | how much apparent copying survives ignoring repetitive stretches |

### `splits/` — the frozen train / validation / test split

| file | what it is |
|---|---|
| `train.fasta` | 45,461 sequences. What models learn from |
| `val.fasta` | 5,447 sequences. Used to decide when to stop training |
| `test.fasta` | 5,627 sequences. Touched only at the very end |
| `split_report.json` | the settings used, so the split can be rebuilt exactly |
| `clusters.tsv` | which sequences are near-duplicates of each other: every sequence mapped to its cluster representative at 50% identity. The deduplication experiment cannot run without it, and it is not recoverable from the other files — the clustering was done on Colab (P1) |

**Do not regenerate these.** Every trained model and every result refers to them.

### `vocab/` — the frozen letter-to-number tables

`vocab_residue.json` (one letter at a time) and `vocab_kmer3.json` (three at a
time). Frozen for the same reason as the splits.

### `samples/` — generated sequences

Each set is a `.fasta` of sequences plus a `.json` recording exactly how it was
made. Filenames describe the settings, so a name is enough to know what a set is:

    transformer_t0.7_seed0.fasta
    └ model       └ temperature  └ random seed

    diffusion_s256_random_t1.0_seed0.fasta
    └ model     └ steps └ commit rule └ temperature └ seed

Reading the names:

| part | meaning |
|---|---|
| `transformer`, `lstm` | generator A |
| `diffusion` | generator B |
| `_last` | drawn from the final checkpoint, not the best one |
| `t0.7` / `t1.0` / `t1.3` | temperature. Lower is more conservative |
| `s256` | denoising steps (generator B only) |
| `random` / `confidence` | how B fills the canvas. `random` is the honest one |
| `overfit200` | **a deliberately broken control model. Not generator B** |

Every sample set currently in the repo. Each has a matching `.json` sidecar of
the same name recording how it was made:

| set (`.fasta` + `.json`) | model | checkpoint | count | median length | temp |
|---|---|---|---|---|---|
| **`transformer_t1.0_seed0`** | A, transformer | best | 1000 | 258 | 1.0 |
| `transformer_t0.7_seed0` | A, transformer | best | 1000 | 434 | 0.7 |
| `transformer_t1.3_seed0` | A, transformer | best | 1000 | 187 | 1.3 |
| `transformer_last_t1.0_seed0` | A, transformer | last | 1000 | 254 | 1.0 |
| `lstm_t1.0_seed0` | A, LSTM | best | 1000 | 311 | 1.0 |
| `lstm_t0.7_seed0` | A, LSTM | best | 1000 | 497 | 0.7 |
| `lstm_t1.3_seed0` | A, LSTM | best | 1000 | 228 | 1.3 |
| `lstm_last_t1.0_seed0` | A, LSTM | last | 1000 | 279 | 1.0 |
| **`diffusion_s256_random_t1.0_seed0`** | B | best | 1000 | 250 | 1.0 |
| `diffusion_last_s256_random_t1.0_seed0` | B | last | 1000 | 265 | 1.0 |
| `diffusion_overfit200_last_s256_random_t1.0_seed0` | **control, not B** | last | 200 | 437 | 1.0 |
| `diffusion_overfit200_last_s256_confidence_t1.0_seed0` | **control, not B** | last | 200 | 19 | 1.0 |

The two in bold are the headline sets — the pair to compare against each other.
Both were drawn at temperature 1.0 with no top-k and with each model's own
distribution, which is what makes comparing them fair.

Note how temperature shows up in the lengths: at 0.7 both generator A models
run long (434 and 497), which is the same effect that makes low temperature
look like copying until repetitive stretches are ignored.

**Warning:** `diffusion_overfit200_*` are from a model trained on 200 sequences
on purpose, to prove the audit tools can detect copying. Its output is almost
entirely malformed. Never train or test anything on it.

`history_lstm_seed0.json` and `history_transformer_seed0.json` are generator A's
training curves.

### `o2/` — memorisation audit results

| file | what it is |
|---|---|
| `o2_k10.json` | the main result: a similarity score for every generated sequence in every sample set, against training and against held-out data. 9 MB because nothing is summarised away — the cut-off for "too similar" is chosen when the report is written, not now |
| `o2_overfit200_k10.json` | the same, for the deliberately broken control |
| `o2_selftest_k10.json` | proof the tool works: known copies planted on purpose, and found |
| `o2_ablation_k10.json` | the same, for the five ablation sample sets. Scored against only the 11,365 train sequences those arms saw. **Found nothing, including on the two arms that provably memorise** — see §5c of `regularisation_ablation.md` before quoting it, and note that every long match in its raw pass is one polyQ entry, not memorisation |
| `selftest.fasta` | the planted sequences used for that proof |
| `mia_*.json` | metric 2, one file per checkpoint: every sequence's score plus the attack summary. `mia_diffusion_overfit200_last.json` is the one that proves the metric works — a diffusion model that provably memorised, and the attack finds it |

---

## `models/` — trained models

**Mostly not in the repo.** Model files are ~59 MB each, so they are excluded.
Rebuild them with the training scripts.

One exception is kept on purpose:

| file | why it is kept |
|---|---|
| `*/train_subset_indices.json` | lists exactly which training sequences a reduced-data model was shown. The audit cannot be run without it, and it cannot be recovered from the model file |

---

## `notes/` — write-ups

| file | what it is |
|---|---|
| `data_card.md` | where the data came from and how it was cleaned (P1) |
| `SeqGuard_Dataset_and_Baselines.docx` | the stage 1 report (P1) |
| `generator_a_run1.md`, `generator_a_run2.md` | generator A's training results (P1) |
| `generator_a_curves.png` | generator A's training graphs (P1) |
| `generator_b_plan.md` | the plan for generator B, written before building it (P2) |
| `generator_b_run1.md` | generator B's training results (P2) |
| `generator_b_o2.md` | **the memorisation audit write-up.** The main findings, and a section on what the numbers may *not* be used to claim (P2) |
| `regularisation_ablation.md` | **which training settings reduce leakage.** Phase 5: dropout, weight decay and early stopping across both generators, measured with metric 2. Dropout works, weight decay does not, and B does not respond to either (P2) |
| `generator_b_card.md` | generator B's summary sheet for Person 3 (P2) |
| `handoff_h1_request.md` | what P2 asked P1 for at the end of stage 1 (P2) |

### `run_logs/` — raw output, kept as evidence

| file | what it is |
|---|---|
| `README.md` | what these logs are |
| `run1_seed0_session_a.txt`, `run1_seed0_session_b.txt` | generator A's training sessions |
| `run2_seed0_generation.txt` | generator A's sampling session |
| `overfit_gap.json` | the memorisation test on the deliberately broken control |
| `overfit_gap_frac25.json` | the same test on the quarter-data model |
| `eos_decode_test.json` | the check on B's sequence lengths |

---

## Settings files

| file | purpose |
|---|---|
| `requirements.txt` | the Python packages needed |
| `.gitignore` | what is deliberately kept out: model files, the raw download, virtual environments |
| `.gitattributes` | keeps line endings consistent between Windows and Linux machines |

---

## Three things that are deliberately missing

1. **The raw protein download** (`data/raw/`) — 280 MB. `README.md` has the
   command to fetch it again.
2. **Model checkpoints** — too large. Retrain, or get them from whoever has them.
3. **Generator B's sweep sets** — sequences drawn at several temperature and
   step settings. Not made yet. Person 3's robustness work needs them; their
   cross-generator work does not.
