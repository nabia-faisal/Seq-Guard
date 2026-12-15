# SeqGuard

Auditing generative biological-sequence models for memorisation and provenance.
CS320 term project.

Two questions:

1. Does a sequence generator invent new sequences, or reproduce ones it
   memorised during training?
2. Given a sequence, can we tell whether a model generated it?

Only benign, public data is used. See `notes/data_card.md`.

## Setup

Python 3.10 or 3.12 (not 3.14 — PyTorch wheels lag new releases).

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproducing the corpus

The raw Swiss-Prot download is not in git. Fetch it, then run the filter.
All scripts use paths relative to the project root, so run from here.

```bash
mkdir -p data/raw && cd data/raw
curl -O https://ftp.expasy.org/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz
curl -O https://ftp.expasy.org/databases/uniprot/current_release/knowledgebase/complete/reldate.txt
gunzip uniprot_sprot.fasta.gz
cd ../..

python src/01_filter.py
```

`data/processed/corpus.fasta` is committed, so you do not need to rebuild it —
rebuild only to verify. Check the sha256 in the data card matches.

Note: `current_release` now points past 2026_04. To reproduce our exact corpus
you need the archived 2026_04 release.

## Pipeline

| Script | Does | Where |
|---|---|---|
| `src/01_filter.py` | Swiss-Prot → filtered corpus + counts | local |
| `src/02_cluster_split.py` | cluster at 50% identity → frozen train/val/test | Colab |
| `src/tokenizer.py` | shared tokeniser (library, not a step) | local |
| `src/04_ngram_baseline.py` | n-gram reference baseline + split check | local |
| `src/05_train.py` | train generator A (Transformer or LSTM) | Colab |
| `src/generate.py` | sample from a trained generator | Colab |
| `src/06_curves.py` | redraw the generator A training-curve figure | local |
| `src/07_lowcomplexity.py` | training-set overlap per sample set, raw and with low-complexity regions masked | local |
| `src/08_o3_baselines.py` | k-mer LogReg & Length-Only baselines (`val`) | local |
| `src/08b_o3_anomaly.py` | real-only kNN5 unsupervised anomaly detection (`val`) | local |
| `src/09_o3_train_detector.py` | train 1D-CNN motif detector (`1k` suite) | Colab |
| `src/10_o3_esm_probe.py` | train frozen ESM-2 (8M) linear & MLP probes (`1k` suite) | Colab |
| `src/10b_o3_scale16k.py` | `16k + 16k` data-scaling ablation (`val`) | Colab |
| `src/11_o3_evaluate.py` | locked test Block 1 (headline/calibration) & Block 2 (evasion curves) | Colab |
| `src/11c_o3_crossgen.py` | locked test Block 3 bidirectional cross-generator (`A ↔ B`, `Trans ↔ LSTM`) | Colab |
| `src/11b_o3_block4_shifts.py` | locked test Block 4 overfitting (`last.pt`) & temperature shift (`t=1.3`) | Colab |
| `src/12_o3_figures.py` | render all 9 report figures (`notes/figures/fig1–fig9`) | local |
| `src/o3_demo.py` | live passive detector CLI (`--showcase`, `--seq`, `--fasta`, `--interactive`) | local / Colab |

Libraries the steps import, not steps themselves: `src/tokenizer.py` (shared
tokeniser), `src/data.py` (datasets, padded batches, checkpoints),
`src/output_space.py` (the 21-way output space), `src/model_transformer.py`
and `src/model_lstm.py` (the two generator A variants), `src/generators.py`
(build or load either one by name), plus O3 shared modules `src/eval_harness.py`,
`src/o3_data.py`, `src/o3_models.py`, `src/o3_perturb.py`, and
`src/o3_fast_generate.py`.

`src/02_cluster_split_colab.ipynb` and `src/05_train_colab.ipynb` are thin
drivers — step 2 because MMseqs2 has no native Windows build, step 5 because
training wants a GPU. Objective O3 Colab runners are
`src/o3_train_colab.ipynb`, `src/o3_esm_colab.ipynb`,
`src/o3_generate_colab.ipynb`, `src/o3_scale16k_colab.ipynb`,
`src/o3_eval_colab.ipynb`, `src/o3_block4_colab.ipynb`,
`src/o3_crossgen_colab.ipynb`, and `src/o3_demo_colab.ipynb`.

### Baseline result

Residue-level n-gram, order and smoothing chosen on validation only, test
scored once. Full sweep in `data/processed/ngram_baseline.json`.

| | perplexity |
|---|---:|
| uniform random | 21.00 |
| train (n=4, k=1.0) | 17.55 |
| validation | 18.00 |
| test | **18.04** |

Test is 2.8% harder than train — the clustered split holds.

Natural protein sequence has an entropy near 4.19 bits/residue, i.e. a
perplexity around 18.2, so a residue-level n-gram recovering ~18 is the
expected result rather than a weak one. Local statistics carry little
information about protein sequence; the structure is long-range. Generator A
should be judged against 18.00, not against 21.

### Generator A

Two variants, same 21-way output head, same training loop, same batches, same
seed — only `--arch` differs, so a difference in what they memorise is a
difference in architecture and not in anything else.

| | parameters | causal mechanism | best val ppl (seed 0, 30 epochs) |
|---|---:|---|---:|
| `--arch transformer` | 4.88 M | causal attention mask (tested) | 16.52 @ epoch 14 |
| `--arch lstm` | 4.96 M | left-to-right recurrence | **15.87** @ epoch 6 |

Both beat the 4-gram reference baseline at 18.00. Both arms were trained past
their turning point, so the gap is a real one at this capacity and data scale
— see `notes/generator_a_run2.md`, which also says what that does and does not
license you to claim.

The output layer is 21 wide, not 24: the 20 residues plus EOS. PAD, BOS and
UNK are inputs only, so an invalid token has no logit to be sampled from
rather than relying on masking at sampling time.

```bash
python src/model_transformer.py     # shape, causality and padding tests
python src/model_lstm.py

python src/05_train.py --arch transformer --epochs 10 --out models/transformer_seed0
python src/generate.py --checkpoint models/transformer_seed0/best.pt \
    --n 1000 --temperature 1.0 --seed 0
```

Run the model files directly before any training run. `test_causality` is the
test that matters: a broken causal mask does not crash, it makes the training
loss fall faster than it should — because the model is reading the token it is
being asked to predict — and generation comes out as noise.

Samples are written to `data/processed/samples/` as FASTA plus a sidecar JSON
carrying the temperature, the seed, the checkpoint and the termination rate.
Headline samples are temperature 1.0 with no top-k; 0.7 and 1.3 are generated
as separate, separately-labelled sets for the sweep and never mixed into the
headline set. A set's filename and FASTA headers both carry its tag
(`{arch}[_{checkpoint}]_t{temperature}_seed{seed}`), so sets stay distinct if
they are concatenated, and sampling a second checkpoint of the same run cannot
overwrite the headline files.

Eight sets ship at seed 0: temperature 1.0 from `best.pt` and from `last.pt`,
and 0.7 and 1.3 from `best.pt`, for each arm. **Temperature 0.7 is degenerate
and its exact-match hits are poly-Q runs rather than memorisation** — read
`notes/generator_a_run2.md` before counting near-duplicates in any of them.

`src/07_lowcomplexity.py` is the check that separates the two. It measures
each set's training-set overlap raw and with low-complexity regions masked out
of both sides: at temperature 0.7, 98–99% of the overlap does not survive
masking, while `last.pt`'s overlap largely does and sits 3–4× above
`best.pt`'s. Run it before reporting any overlap number.

### Provenance Detector (Objective O3)

Passive detection on locked `data/processed/splits/test.fasta` (`16k + 16k`
Generator A suite, thresholds at `5%` FPR and temperature scaling fitted
strictly on `val`):

| Model | `filtered` (`50–499` aa) AUROC [95% CI] | ECE | TPR@Val5%FPR | `crop128` (`=128` aa) AUROC [95% CI] |
|---|---:|---:|---:|---:|
| `Length-Only` (sanity control) | 0.521 `[0.510, 0.533]` | 0.005 | 0.047 | **0.500** `[0.500, 0.500]` |
| `Real-Only kNN5` (1-mer anomaly) | 0.532 `[0.521, 0.544]` | 0.211 | 0.060 | 0.532 `[0.519, 0.543]` |
| `LogReg 1+2-mer` | 0.634 `[0.623, 0.646]` | 0.026 | 0.129 | 0.607 `[0.595, 0.619]` |
| `1D-CNN (191K)` (scratch TextCNN) | 0.685 `[0.674, 0.696]` | 0.033 | 0.179 | 0.629 `[0.617, 0.640]` |
| `ESM-2 (8M) Linear` | 0.938 `[0.933, 0.942]` | 0.016 | 0.678 | 0.854 `[0.846, 0.862]` |
| **`ESM-2 (8M) MLP` (primary)** | **0.954** `[0.950, 0.958]` | **0.011** | **0.769** | **0.864** `[0.857, 0.871]` |

- **Evasion curves (`data/processed/o3/test_blocks12.json`):** under `50%` conservative `BLOSUM62` mutations, `ESM-2 MLP` retains `0.951` adversarial / `0.787` symmetric AUROC (`TPR@5% = 0.711`), while `LogReg` inverts to `0.357`.
- **Cross-generator transfer (`data/processed/o3/test_block3_crossgen.json`):** using Person 2's 10k Baseline Diffusion set (`genB_base_10k.fasta`), `ESM-2 MLP` transfers zero-shot `A → B` at `0.978` AUROC (`TPR@5% = 0.871`, `ECE = 0.033`), `B → B = 0.993`, `B → A = 0.896` (`ECE = 0.210`), and `Trans ↔ LSTM = 0.872–0.886` (`LogReg` / `1D-CNN` drop to `0.470–0.557`).
- **Checkpoint & temperature shifts (`data/processed/o3/test_block4_shifts.json`):** `ESM-2 MLP` holds `0.922` on overfitted `last.pt` and `0.937` at `t=1.3` (`LogReg` collapses to `0.413`).

Run the live passive detector demo directly from the repo with no Google Drive
required (via the bundled `~332 KB` Git LFS probe, or in `src/o3_demo_colab.ipynb`):

```bash
git lfs pull --include="models/o3/esm2_mlp_pooled_filtered_scale16k_seed0.pt"
python src/o3_demo.py --showcase
```

Full results, design rationale, H3 handoff manifest, figures, and citations live in
`notes/o3_report_section.md`, `notes/o3_baselines.md`, `data/processed/o3/`, and
`notes/figures/` (`fig1`–`fig9`).

## Ground rules

- The splits, once frozen, do not change. Every result is tied to them.
- The test set is used for nothing except final evaluation.
- Headline numbers are reported over at least three seeds, with uncertainty.
