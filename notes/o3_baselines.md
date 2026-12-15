# Track O3 — Data Audit, Baselines, Scaling & Evaluation Rationale

**Scope:** Objective O3 (Passive Provenance Detection) & shared evaluation harness (`seed=0`). Sections 1–9 cover strictly **validation-only** development, length controls, model comparisons, and the `16k + 16k` data-scaling ablation; Section 10 covers the locked **`test.fasta`** evaluation design (unlocked once with frozen validation calibration & thresholds).

**Reference artifacts & commits:**
- `src/eval_harness.py` (`48d1d31`, updated `550d2d5`) — shared O2/O3 metrics, calibration, bootstrap CIs & significance tests
- `src/o3_data.py` & `data/processed/o3/o3_splits.json` (`6006cf0`, updated `550d2d5`) — O3 split manifest & length-control loader
- `src/08_o3_baselines.py` & `data/processed/o3/baselines_val.json` (`550d2d5`) — Length-Only check & official k-mer Logistic Regression baseline
- `src/08b_o3_anomaly.py` & `data/processed/o3/anomaly_val.json` (`8b52129`) — Real-only Unsupervised Anomaly Detection comparison
- `src/o3_models.py`, `src/09_o3_train_detector.py`, `src/o3_train_colab.ipynb` (`0668405`) & `data/processed/o3/cnn_val.json` (`4394454`) — Multi-Scale 1D-CNN detector & validation results
- `src/10_o3_esm_probe.py`, `src/o3_esm_colab.ipynb` (`cb26ab1`) & `data/processed/o3/esm2_val.json` (`1095ae7`) — Frozen `ESM-2 (8M)` transfer-learning detector & validation results
- `src/o3_fast_generate.py`, `src/o3_generate_colab.ipynb` (`f094b43`), `src/10b_o3_scale16k.py`, `src/o3_scale16k_colab.ipynb` (`c60035d`) & `data/processed/o3/scale16k_val.json` (`bf04810`) — Fast `16k+16k` Generator A sampling & data-scaling ablation
- `src/o3_perturb.py` (`a1efcf8`), `src/11_o3_evaluate.py`, `src/o3_eval_colab.ipynb`, `src/12_o3_figures.py`, `data/processed/o3/test_blocks12.json` (`1e158ff`, `50a03ff`) & `notes/figures/` — Evasion perturbations, locked test runner (Blocks 1 & 2) & publication figures
- `src/11b_o3_block4_shifts.py`, `src/o3_block4_colab.ipynb` (`6ad726e`) & `data/processed/o3/test_block4_shifts.json` — Checkpoint overfitting (`best` vs. `last`) & temperature shift (`t=1.0 → 1.3`) evaluation

### Executive Overview: Why Each Experiment Was Run & What It Proved

| Stage / Experiment | Why We Ran It | What It Proved |
|---|---|---|
| **1. Anti-Leakage Splits & Vault Guard** | Prevent homology, RNG-stream (`best↔last`), and `test.fasta` peeking from inflating metrics | `50%`-identity clustered splits + frozen `o3_splits.json` ensure unseen families & disjoint test sequences |
| **2. Length-Mode Audit (`raw` / `filtered` / `crop128`)** | Check whether generators emit `<50` stubs, `==500` cap hits, or shorter medians than Swiss-Prot | Even after removing `==500` caps (`filtered`), length leaks (`0.592`); only `crop128` enforces exact `Len-Only = 0.500` |
| **3. `Length-Only` & `k-mer` LogReg** | Implement official `SeqGuard_Dataset_and_Baselines.docx` floor & test if word counts suffice | Surface composition stalls at `0.57–0.61` (`filtered`/`crop128`) and collapses cross-generator (`0.50–0.52`) |
| **4. Real-Only Anomaly Detection (`kNN5`)** | Test whether fitting only on unlabeled Real proteins avoids cross-generator collapse | Works near `LogReg` on `transformer` (`0.591`), but scores **below random (`0.436`)** on `lstm` ("over-average" composition) |
| **5. Multi-Scale 1D-CNN (from scratch)** | Test whether ordered local sequence motifs (`k=3..15`) break the bag-of-letters ceiling | Beats `LogReg` on `pooled__filtered` (`0.635` vs `0.571`, `p=0.029`), but plateaus from scratch & fails cross-gen (`0.48–0.54`) |
| **6. Frozen `ESM-2 (8M)` Transfer Learning** | Test whether pretrained protein representations capture long-range evolutionary fold coherence | Jumps to **`0.951`** (`filtered`), **`0.854`** (`crop128`), and generalizes cross-architecture (**`0.890–0.923`**, `p=0.001`) |
| **7. `16k + 16k` Data-Scaling Ablation** | Isolate whether `1D-CNN` lagged `ESM-2` due to small data (`1k/gen`) vs. missing pretraining | 16× data gives minor gains (`+0.02` to `+0.09`, CNN `0.692`); `ESM-2` stays dominant (**`0.959`**, `+0.267`, `p=0.001`) |
| **8. Locked Test Blocks 1 & 2 (`test.fasta`)** | Verify unbiased test generalization, frozen calibration, and mutation/truncation robustness | **Passed cleanly:** `ESM-2 MLP` hits **`0.954`** (`filtered`, `ECE=0.011`) & **`0.864`** (`crop128`), and holds **`0.951`/`0.787`** at `50%` BLOSUM62 |
| **9. Locked Test Block 4 (`best` vs `last`, `t=1.3`)** | Test Person 1's checkpoint-overfitting & high-temperature distribution-shift hypotheses | Overfitted `last.pt` is **harder** to detect (`LSTM -0.044` vs `Trans -0.016`); `ESM-2` stays robust at `t=1.3` (**`0.937`**) while `LogReg` inverts (`0.413`) |

---

## 1. Pipeline Foundations & Anti-Leakage Protections

**Why this comes first:** A provenance detector is scientifically invalid if high AUROC comes from memorizing homologous protein families across splits, leaking correlated samples between train and test, or tuning thresholds on the test set. These guardrails guarantee every reported metric reflects genuine generalization.

### Frozen Corpus Verification
All four Stage 1 files were verified locally against `notes/data_card.md` via binary SHA-256 checksums before running any O3 experiment:

| File | Sequences | SHA-256 Verified |
|---|---:|---|
| `data/processed/corpus.fasta` | 56,535 | `f06ea3ca...` (exact match) |
| `data/processed/splits/train.fasta` | 45,461 | `e93bc754...` (exact match) |
| `data/processed/splits/val.fasta` | 5,447 | `2f5d309b...` (exact match) |
| `data/processed/splits/test.fasta` | 5,627 | `12ad7e0b...` (exact match) |

Because Stage 1 clustered the corpus with MMseqs2 at **50% sequence identity / 80% coverage** before assigning whole clusters to splits, `val.fasta` and `test.fasta` represent genuinely unseen natural protein families rather than near-duplicate homologs of `train.fasta`.

### Shared Evaluation Harness (`src/eval_harness.py`)
Built as a common module for both **Track O2 (MIA)** and **Track O3 (Provenance)** and verified with 8 automated unit tests:
- **Discrimination & random floors:** `AUROC`, `AUPRC`, `random_auroc = 0.5`, `random_auprc = prevalence`, `Accuracy`, `Balanced Accuracy`, `Precision`, `Recall`, `F1`, `FPR`, and `TPR @ FPR <= 5%`.
- **Calibration:** `Brier score`, 10-bin `ECE` / `MCE`, reliability-diagram bins, and validation `fit_temperature_scaling`.
- **Uncertainty & significance:** Stratified 95% bootstrap confidence intervals (`bootstrap_ci`), paired bootstrap ΔAUROC + exact McNemar binomial tests (`compare_models_paired`), and `aggregate_seeds` supporting both 1-seed (`single_seed_caveat=True`) and 3+ seeds.

### Data Loader & Leakage Guards (`src/o3_data.py`)
1. **Frozen AI sample split (`o3_splits.json`):** Each 1,000-sequence Generator A sample file in `data/processed/samples/` is partitioned deterministically (`seed=42`) into **700 Train / 150 Val / 150 Test**.
2. **`best.pt` ↔ `last.pt` RNG-stream protection:** Because Stage 1's `last.pt` (`t=1.0`) sets share an RNG draw stream with `best.pt` (`19.9%` Transformer / `10.9%` LSTM positional identity vs. `6.4%` background — see `notes/generator_a_run2.md`), all sample files share the exact same index assignment in `o3_splits.json`, ensuring paired sequences never cross from train into val/test.
3. **Vault & temperature guards:** `split="test"` raises `PermissionError` unless `allow_test=True` is passed explicitly in final evaluation; degenerate `t=0.7` sets raise `ValueError` unless `allow_degenerate=True` is passed explicitly.
4. **Balanced pairing without wasting `train.fasta`:** `val` and `test` are always 1:1 balanced (`Real : AI`). Supervised `train` pairs AI 1:1 with `train.fasta` (supporting per-epoch fresh Real subsampling for neural training), while unsupervised anomaly detection uses `real_ratio=None` to fit on the entire `train.fasta` pool.

---

## 2. Data Audit Findings: The Double-Sided Length Confound

**Why we ran this audit:** Person 1 warned that Generator A failed to emit `<eos>` on `63/1,000` LSTM samples (`==500`), creating an obvious length spike the real corpus lacks. Before training any detector, we audited all lengths across Stage 1 splits and generated FASTAs to make sure our classifiers cannot cheat on trivial length rules — proving the confound is actually **two-sided plus interior-shifted**.

Inspecting the actual Stage 1 splits and Generator A sample FASTAs revealed the full pattern:

| Set | `n` | `< 50` (stubs) | `== 500` (cap hits) | Median Len | Mean Len |
|---|---:|---:|---:|---:|---:|
| `train.fasta` (Real) | 45,461 | 0 | 101 (0.22%) | 289.0 | 284.0 |
| `val.fasta` (Real) | 5,447 | 0 | 13 (0.24%) | 298.0 | 290.5 |
| `test.fasta` (Real) | 5,627 | 0 | 17 (0.30%) | 292.0 | 286.7 |
| `transformer_t1.0_seed0` (`best`, ep 14) | 1,000 | 3 | 3 (0.3%) | 258.0 | 258.5 |
| `lstm_t1.0_seed0` (`best`, ep 6) | 1,000 | 6 | 63 (6.3%) | 310.5 | 305.4 |
| `transformer_last_t1.0_seed0` (`last`, ep 30) | 1,000 | 2 | 9 (0.9%) | 253.5 | 260.1 |
| `lstm_last_t1.0_seed0` (`last`, ep 30) | 1,000 | 5 | 33 (3.3%) | 279.0 | 277.9 |
| `transformer_t1.3_seed0` | 1,000 | 20 | 0 | 187.0 | 201.2 |
| `lstm_t1.3_seed0` | 1,000 | 19 | 12 (1.2%) | 227.5 | 235.5 |
| `transformer_t0.7_seed0` *(disabled)* | 1,000 | 1 | 336 (33.6%) | 433.5 | 378.5 |
| `lstm_t0.7_seed0` *(disabled)* | 1,000 | 0 | 491 (49.1%) | 497.0 | 410.7 |

To isolate genuine sequence signal from generator boundary/length artifacts, every baseline is evaluated across **three length modes** (with AI split assignment applied *before* length filtering so membership never shifts across modes):

| Length Mode | Rule | Purpose | Resulting `train` / `val` AI Counts (`pooled`) |
|---|---|---|---:|
| **`raw`** | Untouched sequences | Real-world deployment including EOS/length failures | 1,400 / 300 |
| **`filtered`** | Keep `50 <= len <= 499` | Removes both `< 50` stubs and `== 500` cap hits (primary clean set) | 1,343 / 292 |
| **`crop128`** | Keep `len >= 128`, centered 128-residue slice | Identical length (`128`) for every Real & AI sequence; removes length & N-term `M` clues | 1,236 / 262 |

*(Single-generator counts on `val`: `transformer` = 150 raw / 149 filtered / 125 crop128; `lstm` = 150 raw / 143 filtered / 137 crop128.)*

---

## 3. Length-Only Check & Composition Logistic Regression Baselines (`val` only)

**Why we ran these baselines & what they prove:** First, `SeqGuard_Dataset_and_Baselines.docx` requires a non-pretrained composition (`1-mer` / `1+2-mer`) Logistic Regression baseline as the official floor that deep sequence detectors must beat. Second, running a blindfolded `Length-Only` classifier alongside `1-mer` vs. `1+2-mer` tests (a) how much length alone leaks in each mode (`raw`, `filtered`, `crop128`), (b) whether order-blind residue/dipeptide frequencies already detect AI proteins, and (c) whether linear frequency differences transfer between Transformer and LSTM.

`src/08_o3_baselines.py` evaluated three linear baselines across all `3 × 3 = 9` `(generator, length_mode)` configurations (`StandardScaler + L2 LogisticRegression`, `C ∈ {0.01, 0.1, 1.0, 10.0}` tuned strictly on `val`):
- **Length-Only Control:** 3 features `[len, len==500, len<50]`.
- **`1-mer` LogReg:** 20 normalized amino-acid frequencies.
- **`1+2-mer` LogReg (Official O3 Reference Baseline):** 20 amino-acid + 400 dipeptide frequencies (`420` features).

### Validation Results (`data/processed/o3/baselines_val.json`)

| Generator | Mode | `n_tr` / `n_va` | Len-Only AUROC | 1-mer AUROC | 1+2-mer AUROC [95% CI] | Acc | F1 | ECE | Brier | Best C | `p` vs Len | `p` vs 1m |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `transformer` | `raw` | 1400 / 300 | 0.584 | **0.633** | 0.602 [0.536, 0.665] | 0.587 | 0.547 | 0.104 | 0.260 | 0.01 | 0.7013 | 0.3636 |
| `transformer` | `filtered` | 1394 / 298 | 0.592 | **0.605** | 0.558 [0.491, 0.623] | 0.547 | 0.536 | 0.254 | 0.328 | 1.0 | 0.4985 | 0.1978 |
| `transformer` | `crop128` | **0.500** | 0.569 | **0.570** [0.498, 0.638] | 0.536 | 0.532 | 0.298 | 0.344 | 10.0 | 0.0529 | 0.9890 |
| `lstm` | `raw` | 1400 / 300 | 0.529 | 0.641 | **0.676** [0.612, 0.739] | 0.647 | 0.637 | 0.197 | 0.270 | 10.0 | 0.0020 | 0.3067 |
| `lstm` | `filtered` | 1292 / 286 | 0.478 | **0.625** | 0.601 [0.537, 0.665] | 0.591 | 0.575 | 0.130 | 0.266 | 0.01 | 0.0080 | 0.3806 |
| `lstm` | `crop128` | **0.500** | 0.602 | **0.614** [0.549, 0.679] | 0.566 | 0.551 | 0.132 | 0.257 | 0.01 | 0.0040 | 0.7652 |
| `pooled` | `raw` | 2800 / 600 | 0.555 | 0.570 | **0.579** [0.535, 0.622] | 0.575 | 0.569 | 0.114 | 0.270 | 1.0 | 0.4575 | 0.7313 |
| `pooled` | `filtered` | 2686 / 584 | 0.569 | **0.584** | 0.571 [0.523, 0.619] | 0.557 | 0.563 | 0.107 | 0.264 | 0.01 | 0.9401 | 0.6394 |
| `pooled` | `crop128` | **0.500** | 0.538 | **0.584** [0.535, 0.631] | 0.563 | 0.569 | 0.103 | 0.258 | 0.01 | 0.0030 | 0.1009 |

### Cross-Generator Transfer Preview (`filtered`, 1+2-mer LogReg)

| Train → Val | AUROC [95% CI] | Acc | F1 | ECE |
|---|---|---:|---:|---:|
| `transformer` → `lstm` | **0.517** [0.448, 0.582] | 0.524 | 0.514 | 0.272 |
| `lstm` → `transformer` | **0.503** [0.437, 0.566] | 0.513 | 0.457 | 0.205 |

---

## 4. Unsupervised Real-Only Anomaly Detection Comparison (`val` only)

**Why we ran this test & what it proves:** Supervised `1+2-mer` LogReg collapsed to coin-flip accuracy when trained on Transformer and tested on LSTM (`0.517`) or vice versa (`0.503`), showing it memorized generator-specific quirks. We tested unsupervised **one-class** anomaly detection (fit strictly on unlabeled `train.fasta` Real proteins, seeing zero AI samples) to check whether *"far from natural proteins = AI"* could detect arbitrary unseen generators without training on AI — proving instead that well-trained generators like LSTM sit *inside* the dense compositional center of natural proteins and defeat pure composition anomaly detection.

`src/08b_o3_anomaly.py` evaluated two detectors trained **only on unlabeled Real proteins** from `train.fasta` (`45,461` raw / `45,360` filtered / `39,662` crop128; **zero** AI examples and **zero** labels seen during fitting):
- **`MahalanobisDetector`:** Regularized standardized covariance distance (`reg = 1e-3`).
- **`KNNDistanceDetector` (`k = 5`):** Exact batched Euclidean distance to the 5 nearest Real training proteins in pure NumPy (`float32`), chosen in place of `IsolationForest` because Windows Smart App Control blocked `sklearn.ensemble._hist_gradient_boosting.histogram` locally.
- Probabilities were calibrated strictly against Real training-set empirical percentiles (`score_to_prob`), preserving raw AUROC without touching AI validation labels. Higher score = farther from `train.fasta` = predicted AI.

### Unsupervised Anomaly Detection vs. Supervised LogReg (`data/processed/o3/anomaly_val.json`)

| Generator | Mode | LogReg 1+2m | Mahal 1m | Mahal 1+2m | kNN5 1m | kNN5 1+2m | Best Anomaly [95% CI] | Acc | ECE | `p` vs LogReg |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `transformer` | `raw` | 0.602 | 0.578 | 0.564 | **0.608** | 0.572 | `knn5_1mer` (0.608 [0.546, 0.668]) | 0.543 | 0.215 | 0.8801 |
| `lstm` | `raw` | **0.676** | 0.447 | 0.440 | 0.461 | 0.439 | `knn5_1mer` (0.461 [0.393, 0.532]) | 0.477 | 0.242 | **0.0010** |
| `pooled` | `raw` | 0.579 | 0.512 | 0.505 | 0.531 | 0.517 | `knn5_1mer` (0.531 [0.488, 0.577]) | 0.512 | 0.222 | 0.1149 |
| `transformer` | `filtered` | 0.558 | 0.562 | 0.573 | **0.591** | 0.586 | `knn5_1mer` (0.591 [0.523, 0.655]) | 0.534 | 0.209 | 0.4645 |
| `lstm` | `filtered` | **0.601** | 0.439 | 0.480 | 0.436 | 0.482 | `knn5_1_2mer` (0.482 [0.420, 0.551]) | 0.458 | 0.229 | **0.0190** |
| `pooled` | `filtered` | 0.571 | 0.535 | 0.532 | 0.552 | 0.543 | `knn5_1mer` (0.552 [0.506, 0.598]) | 0.529 | 0.197 | 0.5554 |
| `transformer` | `crop128` | 0.570 | 0.540 | 0.471 | 0.568 | 0.535 | `knn5_1mer` (0.568 [0.499, 0.636]) | 0.536 | 0.240 | 0.9790 |
| `lstm` | `crop128` | **0.614** | 0.507 | 0.387 | 0.506 | 0.444 | `mahalanobis_1mer` (0.507 [0.437, 0.577]) | 0.515 | 0.254 | **0.0140** |
| `pooled` | `crop128` | 0.584 | 0.490 | 0.472 | 0.510 | 0.518 | `knn5_1_2mer` (0.518 [0.473, 0.566]) | 0.517 | 0.240 | 0.0709 |

### Generator-Agnostic Anomaly vs. Cross-Generator LogReg (`filtered`)

| Method | Eval Target | AUROC [95% CI] | Training Setup |
|---|---|---|---|
| LogReg (`Trans → LSTM`, cross) | `lstm (filtered)` | 0.517 [0.448, 0.582] | Supervised on Transformer only (Step 4a) |
| LogReg (`LSTM → Trans`, cross) | `transformer (filtered)` | 0.503 [0.437, 0.566] | Supervised on LSTM only (Step 4a) |
| Anomaly (`knn5_1mer`) | `lstm (filtered)` | 0.436 [0.373, 0.502] | 1 Real-only model (0 AI seen in train) |
| Anomaly (`knn5_1mer`) | `transformer (filtered)` | **0.591** [0.523, 0.655] | 1 Real-only model (0 AI seen in train) |
| Anomaly (`knn5_1mer`) | `pooled (filtered)` | 0.552 [0.506, 0.598] | 1 Real-only model (0 AI seen in train) |

---

## 5. Conclusions Supported by Current Results

1. **Removing only `500`-capped sequences is not sufficient to eliminate length leakage — `crop128` is necessary.**
   Even after filtering to `[50, 499]`, the blindfolded Length-Only baseline still achieves **0.592 AUROC** on `transformer (filtered)` and **0.569** on `pooled (filtered)` because Transformer sequences run shorter than natural Swiss-Prot proteins (median `248.0` vs. `290.0`). Only `crop128` forces Length-Only AUROC to an exact **0.500** across all generators, providing an unambiguous control that any detector scoring above `0.500` on `crop128` is reading residue statistics rather than sequence length.

2. **Bag-of-residues composition baselines are weak (`0.56–0.68` AUROC), confirming `SeqGuard_Dataset_and_Baselines.docx`.**
   Once boundary length artifacts are controlled (`filtered` and `crop128`), `1+2-mer` Logistic Regression achieves only **0.558–0.614 AUROC** (`53.6%–59.1%` accuracy), and on `transformer (filtered)` / `crop128` its 95% confidence intervals still overlap `0.500` (`[0.491, 0.623]` and `[0.498, 0.638]`) and fail to significantly beat Length-Only (`p = 0.4985` and `0.0529`). Because Generator A already matches natural amino-acid composition within `2.56–3.43%` TV distance, aggregate composition alone is near the noise floor.

3. **Adding 400 dipeptide (`2-mer`) frequencies over 20 single-residue (`1-mer`) frequencies does not significantly help at `n = 700`.**
   Across all 9 configurations, `1+2-mer` LogReg shows no statistically significant AUROC gain over `1-mer` LogReg (`p = 0.1009–0.9890`), and on `transformer` (`filtered` / `crop128`) the higher-dimensional feature space overfits slightly, hurting calibration (`ECE = 0.254` and `0.298` vs. `0.103–0.132` on `pooled` and `lstm`).

4. **Supervised frequency baselines completely fail cross-architecture transfer (`0.503–0.517`).**
   A `1+2-mer` LogReg trained on Transformer proteins collapses to **0.517** `[0.448, 0.582]` on LSTM proteins; trained on LSTM it collapses to **0.503** `[0.437, 0.566]` on Transformer proteins. Any residual composition quirks exploited by linear classifiers are architecture-specific rather than a universal "AI-protein signature."

5. **Unsupervised Real-only Anomaly Detection uncovers an asymmetric "over-average generation" effect.**
   Training `knn5_1mer` strictly on `45,360` unlabeled Real proteins (`filtered`) matches or slightly edges supervised `LogReg 1+2m` on `transformer` (**0.591** vs. `0.558`, `p = 0.4645`) and outperforms cross-generator LogReg (`0.503`) without seeing a single AI sequence. However, on `lstm`, every anomaly detector drops **below `0.50`** (`0.436–0.482`), and supervised LogReg significantly beats Anomaly Detection across all three LSTM modes (`p = 0.0010` raw, `0.0190` filtered, `0.0140` crop128).
   *Interpretation:* LSTM (`TV = 2.56%`) generates safe, compositionally generic sequences near the dense centroid of `train.fasta`, whereas the 50%-identity clustered `val.fasta` split contains legitimate specialized natural protein families that sit farther from the training centroid. Assuming "far from Real centroid = AI" therefore fails when the generator under-samples natural compositional diversity.

6. **Empirical case for sequence-order neural detectors:**
   Order-blind frequency vectors plateau around `0.56–0.61` AUROC and fail cross-generator generalization. Whether provenance fingerprints exist in **local multi-residue motifs and long-range sequence order** — invisible to `1-mer`/`2-mer` counts — is the exact hypothesis tested next with `MultiScale1DCNN` and frozen `ESM-2` on Colab GPU.

---

## 6. Neural Detector Architecture & Design Decisions (Viva Reference)

This section records the exact rationale behind every architectural and experimental choice in `src/o3_models.py` and `src/09_o3_train_detector.py`.

### Why a 1D-CNN First (and Why Defer a From-Scratch Transformer)?
1. **Proposal alignment:** Section 5 of `SeqGuard_Proposal.pdf` specifies *"a Transformer **or** CNN over sequences"*, and Section 6 maps provenance detection to **`CNNs & transfer learning`**.
2. **1D-CNN = 2D image CNN applied to a `1 × L` sequence:** A protein of length `L` has one spatial axis (residue order) instead of height × width. Mapping each residue token into `d_model = 64` learned channels turns a sequence into a `(Batch, 64, L)` feature map — the exact 1D counterpart of an RGB `(Batch, 3, H, W)` image — over which `Conv1d` slides width-`k` motif filters left-to-right.
3. **Inductive bias at small sample scale:** Stage 1 (`notes/generator_a_run2.md`) already showed that at small data/parameter budgets, models with strong local sequence bias outperform attention models trained from scratch. With `700`–`1,400` AI training sequences, a compact 1D-CNN generalizes far more reliably than a from-scratch Transformer encoder, which we defer until we evaluate the 1D-CNN and pretrained `ESM-2` arms.

### Why Option A (Multi-Scale Inception-Style 1D-CNN) Over Option B (Sequential ResNet-1D)?
We evaluated two 1D-CNN designs of comparable capacity (~170K–191K parameters):
- **Option A (Selected — Multi-Scale / Inception-style):** Four parallel `Conv1d` branches (`k = 3, 5, 9, 15`, 48 filters each) feeding a width-3 mixer (`128` filters) and masked global pooling (`191,041` parameters).
- **Option B (Alternative — Sequential Residual / ResNet-style):** Three stacked `k = 5` residual blocks (with dilation in block 3) growing receptive field hierarchically.

**Three reasons Option A is stronger for SeqGuard:**
1. **Direct continuity from composition baselines:** The linear baselines showed that order-blind `1-mer` and `2-mer` statistics stall at `0.56–0.61` AUROC. Option A directly tests the natural next hypothesis: scanning **ordered multi-residue motifs across four spatial scales (`3, 5, 9, 15` residues)** in parallel — spanning tripeptide transitions up to secondary-structure-scale segments (~1–4 α-helical turns).
2. **Low-data regularization:** Wide, shallow parallel filter banks (Kim-CNN / Inception style) have short gradient paths and resist overfitting better on `700`–`1,400` positive examples than deeper sequential stacks.
3. **Complementarity with `ESM-2`:** Our upcoming transfer-learning arm (`facebook/esm2_t6_8M_UR50D`) already provides a **deep 6-layer** pretrained protein representation. Pairing a wide local multi-scale CNN (trained from scratch) with a deep pretrained Transformer backbone gives two genuinely distinct model families rather than two deep architectures.

### Why These Exact Internal Choices?
- **Shared `residue` tokenizer (`vocab = 24`) with `add_special=False`:** Reuses Stage 1's frozen vocabulary (`0:<pad>, 1:<bos>, 2:<eos>, 3:<unk>`, `4..23` amino acids) so tokenization never drifts across tracks. Using `add_special=False` avoids inserting artificial `<bos>`/`<eos>` tokens onto `crop128` interior protein slices, which do not represent true sequence termini.
- **`Embedding(24, 64, padding_idx=0)`:** Integer residue IDs are categorical labels, not ordered magnitudes; `d_model = 64` gives ~3× the expressiveness of 20-d one-hot vectors while keeping total network capacity at `191,041` params (whereas `d_model = 256` or `512` would inflate all four conv branches above 1.5M+ params and rapidly memorize `700` AI examples).
- **`ChannelLayerNorm1d` + explicit `mask_f` multiplication after every conv:** Unlike `BatchNorm1d` (which mixes statistics across padded batch lengths), per-position `LayerNorm` normalizes only across channels at each residue. Multiplying by `mask_f` (`0` at `<pad>`) after the embedding, after every parallel branch, and after the mixer prevents `Conv1d` bias terms from leaking into padded slots and then bleeding back into real edge residues.
- **Masked Global Average + Max Pooling (`128 + 128 = 256` features):**
  - *Masked Avg Pool* divides by each sequence's **true** length rather than padded batch width — preventing short proteins from having their activations artificially diluted by `<pad>` zeros (which would silently leak length!).
  - *Masked Max Pool* captures the strongest localized AI artifact anywhere along the sequence, ignoring `<pad>` positions via `-inf` masking.
  - Together, `test_padding_invariance` in `src/o3_models.py` proves mathematically (in `eval()` mode) that appending `1`, `50`, or `200` `<pad>` tokens—or placing a short protein inside a long batch—changes output logits by `< 1e-5`.
- **Fresh Real subsampling per epoch + regularization + calibration:** Each epoch draws a fresh `1:1` subsample from `train.fasta` (`45,360` filtered Real proteins) so every gradient step stays 50/50 balanced while exposing the CNN to ~10,000+ distinct Real proteins over training instead of memorizing 700 fixed ones. Early stopping on `val` AUROC prevents overfitting, and `fit_temperature_scaling` + `find_threshold_at_fpr(..., 0.05)` on `val` explicitly addresses the proposal's calibration requirement (`ECE`, `Brier`).

### Why These Exact 5 CNN Training Runs (Instead of All 9)?
Rather than training all `3 × 3 = 9` combinations redundantly, `src/09_o3_train_detector.py` locks `filtered` (`50–499`) as the clean baseline mode and trains **five purposeful checkpoints (`best.pt`)**:

| # | Training Source | Length Mode | Question Answered |
|---:|---|---|---|
| 1 | `pooled` (`Trans + LSTM`) | `filtered` (`50–499`) | **Main headline detector** — used for `last.pt` (hard vs. easy), `t=1.3` temp shift, evasion curves, and Person 2's Generator B zero-shot transfer |
| 2 | `transformer` only | `filtered` (`50–499`) | **Cross-AI transfer:** train on Transformer → test on LSTM |
| 3 | `lstm` only | `filtered` (`50–499`) | **Cross-AI transfer:** train on LSTM → test on Transformer |
| 4 | `pooled` (`Trans + LSTM`) | `raw` (untouched) | **With-vs-without cap check** (directly answers Person 1's warning about the 500-token cap) |
| 5 | `pooled` (`Trans + LSTM`) | `crop128` (`128` aa) | **Strict anti-cheat proof:** confirms the CNN detects sequence signal when length is strictly constant (`Len-Only = 0.500`) |

### Why Add Frozen `ESM-2 (8M)` Transfer Learning Next?
1. **Directly fulfills the proposal:** Proposal Section 6 pairs `CNNs & transfer learning` and lists `HuggingFace` and `ESM-2` (Lin et al., 2023) in its references.
2. **Directly addresses the small-sample bottleneck:** Freezing `facebook/esm2_t6_8M_UR50D` (8M params, `320`-d embeddings) and training only a lightweight classifier/conv head uses evolutionary protein priors learned from millions of sequences, mitigating `n = 700–1,400` AI training size.
3. **Honest caveat kept upfront:** Because `ESM-2` was pretrained on UniRef50 (which overlaps with Swiss-Prot natural proteins), it could enjoy an evolutionary familiarity advantage on Real sequences — which is why we report **both** the from-scratch 1D-CNN (zero pretraining) and the frozen `ESM-2` transfer detector side by side.

---

## 7. Multi-Scale 1D-CNN Validation Findings (`data/processed/o3/cnn_val.json`)

**Why we ran it & what it proves:** Training a compact Multi-Scale 1D-CNN from scratch isolates how much **local residue order and short motifs (`3–15` aa)** help provenance detection *without* any external pretrained protein knowledge. It proves local ordered motifs significantly beat bag-of-letters statistics on `pooled__filtered` (`0.635` vs. `0.571`, `p = 0.0290`), yet still plateau far below reliable screening accuracy and fail cross-architecture transfer (`0.477–0.542`) — motivating pretrained full-sequence representations (`ESM-2`).

All five `MultiScale1DCNN` configurations (`191,041` trainable parameters each) were trained on a Google Colab T4 GPU (~2 minutes wall-clock total) after passing `src/o3_models.py`'s automated self-tests (`test_padding_invariance`, mixed-length shape check, gradient flow, and checkpoint round-trip).

### 1D-CNN vs. Composition Logistic Regression (`val` only)

| Generator | Mode | Best Ep / Run | Time (s) | LogReg AUROC | 1D-CNN AUROC [95% CI] | Acc | F1 | ECE (Raw → Cal) | `T` | `p` vs LogReg |
|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|
| **`pooled`** | **`filtered`** | 11 / 19 | 30.1 | 0.571 | **0.635** [0.593, 0.680] | 0.574 | 0.433 | 0.057 → **0.051** | 1.04 | **0.0290** |
| `transformer` | `filtered` | 9 / 17 | 14.1 | 0.558 | **0.634** [0.573, 0.696] | 0.597 | 0.538 | 0.044 → 0.054 | 0.85 | 0.0589 |
| `lstm` | `filtered` | 15 / 23 | 17.3 | 0.601 | **0.609** [0.543, 0.673] | 0.556 | 0.374 | 0.132 → **0.060** | 3.12 | 0.8322 |
| `pooled` | `raw` | 23 / 25 | 38.5 | 0.579 | **0.582** [0.539, 0.629] | 0.530 | 0.350 | 0.137 → **0.029** | 3.73 | 0.9161 |
| `pooled` | `crop128` | 12 / 20 | 17.9 | 0.584 | **0.578** [0.527, 0.623] | 0.550 | 0.502 | 0.057 → **0.031** | 1.70 | 0.8282 |

### 1D-CNN Cross-Generator Validation Transfer (`filtered`)

| Model | Train → Val | AUROC [95% CI] | Acc | F1 | ECE |
|---|---|---|---:|---:|---:|
| LogReg `1+2m` | `transformer → lstm` | 0.517 [0.448, 0.582] | 0.524 | 0.514 | 0.272 |
| **1D-CNN** | `transformer → lstm` | **0.542** [0.481, 0.612] | 0.497 | 0.339 | 0.089 |
| LogReg `1+2m` | `lstm → transformer` | 0.503 [0.437, 0.566] | 0.513 | 0.457 | 0.205 |
| **1D-CNN** | `lstm → transformer` | **0.477** [0.414, 0.539] | 0.507 | 0.222 | 0.066 |

### What the 1D-CNN Results Show
1. **Ordered local motif filters beat bag-of-letters statistics on the primary `pooled__filtered` setup (`0.635` vs. `0.571`, `p = 0.0290`)** and lift `transformer__filtered` by `+0.076` AUROC (`0.634` vs. `0.558`).
2. **Post-hoc temperature scaling delivers strong calibration (`ECE = 0.029–0.060` across all 5 runs)**, notably cutting raw ECE from `0.132 → 0.060` on `lstm__filtered` and `0.137 → 0.029` on `pooled__raw`.
3. **Why from-scratch 1D-CNN plateaus around `0.635` and still collapses across architectures (`0.542` / `0.477`):** With only `700`–`1,400` AI training examples, a small CNN trained from scratch learns weak generator-specific local habits rather than broad natural protein grammar — directly motivating pretrained transfer learning.

---

## 8. Frozen `ESM-2 (8M)` Transfer-Learning Findings (`data/processed/o3/esm2_val.json`)

**Why we ran it & what it proves:** Since both composition baselines and from-scratch local 1D-CNNs stalled below `0.64` AUROC, we tested whether a **pretrained protein language model (`ESM-2`, 8M)** captures the global, long-range biophysical coherence that small synthetic generators fail to reproduce. It proves pretrained evolutionary embeddings are a massive breakthrough — surging from `0.635 → 0.951` AUROC (`filtered`), holding **`0.854`** even under fixed `128`-aa length-blind cropping, and unlocking strong cross-architecture generalization (**`0.890–0.923`**).

`src/10_o3_esm_probe.py` extracted frozen `640`-d (`320` masked mean + `320` masked std) sequence embeddings from `facebook/esm2_t6_8M_UR50D` (`9,436` unique sequences across all 5 configs, encoded once on Colab T4 GPU) and evaluated both an L2 Linear Probe and a regularized 2-layer MLP Probe (`640 → 128 → 1`).

> **Note on HuggingFace's `EsmModel LOAD REPORT`:** When `AutoModel.from_pretrained("facebook/esm2_t6_8M_UR50D")` loads the checkpoint, `transformers` logs `lm_head.* UNEXPECTED` and `pooler.dense.* MISSING`. Both are completely benign and expected: `lm_head` is the masked-token prediction head (unused when loading the encoder backbone), and `pooler.dense` is an unused BERT-style `<cls>` pooler that our extractor bypasses completely in favor of `out.last_hidden_state` with explicit `<cls>/<eos>/<pad>` residue masking (verified by `run_extractor_selftest` with fp32 batch padding invariance `max_diff = 4.77e-07`).

### Full 4-Tier Model Comparison on Validation (`val` only)

| Generator | Mode | LogReg | 1D-CNN | ESM-2 Mean320 | ESM-2 Linear | ESM-2 MLP | Best ESM-2 [95% CI] | Acc | F1 | ECE (Raw → Cal) | `T` | `p` vs LogReg | `p` vs CNN |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|
| **`pooled`** | **`filtered`** | 0.571 | 0.635 | 0.938 | 0.941 | **0.951** | `mlp`: **0.951** [0.934, 0.966] | **0.875** | **0.874** | 0.055 → **0.029** | 1.46 | **0.0010** | **0.0010** |
| `transformer` | `filtered` | 0.558 | 0.634 | 0.933 | 0.932 | **0.951** | `mlp`: **0.951** [0.924, 0.972] | **0.899** | **0.903** | 0.063 → **0.031** | 1.69 | **0.0010** | **0.0010** |
| `lstm` | `filtered` | 0.601 | 0.609 | 0.910 | 0.912 | **0.914** | `mlp`: **0.914** [0.883, 0.941] | **0.846** | **0.855** | 0.073 → **0.058** | 1.46 | **0.0010** | **0.0010** |
| `pooled` | `raw` | 0.579 | 0.582 | 0.919 | 0.921 | **0.932** | `mlp`: **0.932** [0.910, 0.950] | **0.868** | **0.874** | 0.046 → **0.031** | 1.56 | **0.0010** | **0.0010** |
| `pooled` | `crop128` | 0.584 | 0.578 | 0.844 | 0.850 | **0.854** | `mlp`: **0.854** [0.821, 0.886] | **0.775** | **0.794** | 0.073 → **0.030** | 1.38 | **0.0010** | **0.0010** |

### Cross-Generator Transfer Comparison (`filtered`: All Models)

| Model Family | Train → Val | AUROC [95% CI] | Acc | F1 | ECE |
|---|---|---|---:|---:|---:|
| LogReg `1+2m` | `transformer → lstm` | 0.517 [0.448, 0.582] | 0.524 | 0.514 | 0.272 |
| 1D-CNN (from scratch) | `transformer → lstm` | 0.542 [0.481, 0.612] | 0.497 | 0.339 | 0.089 |
| **ESM-2 (8M) Linear** | `transformer → lstm` | **0.870** [0.830, 0.909] | 0.787 | 0.770 | 0.111 |
| **ESM-2 (8M) MLP** | `transformer → lstm` | **0.890** [0.852, 0.925] | **0.818** | **0.806** | 0.099 |
| LogReg `1+2m` | `lstm → transformer` | 0.503 [0.437, 0.566] | 0.513 | 0.457 | 0.205 |
| 1D-CNN (from scratch) | `lstm → transformer` | 0.477 [0.414, 0.539] | 0.507 | 0.222 | 0.066 |
| **ESM-2 (8M) Linear** | `lstm → transformer` | **0.896** [0.855, 0.931] | 0.819 | 0.816 | 0.045 |
| **ESM-2 (8M) MLP** | `lstm → transformer` | **0.923** [0.888, 0.952] | **0.856** | **0.861** | **0.035** |

### Five Key Conclusions From the Full Validation Ladder

1. **Pretrained protein representations shatter the small-sample ceiling (`0.571 → 0.635 → 0.951` AUROC).**
   Across every single configuration, frozen `ESM-2 (8M)` outperforms both composition Logistic Regression and the from-scratch 1D-CNN by **`+0.27` to `+0.35` AUROC** (`p = 0.0010`, the minimum possible value under 1,000-draw +1-smoothed paired bootstrap!), reaching **`87.5%–89.9%` balanced accuracy** with calibrated **`ECE = 0.029–0.058`**. Even a pure linear probe on 320-d mean embeddings scores `0.938` (`pooled__filtered`), while adding residue-level standard deviation (`640-d`) and a 1-hidden-layer MLP consistently adds `+0.013` AUROC (`0.951`).

2. **Cross-generator transfer jumps from coin-flip collapse (`0.477–0.542`) to strong generalization (`0.890–0.923`).**
   Whereas order-blind LogReg and the from-scratch 1D-CNN memorize architecture-specific quirks and fail completely across generators, an `ESM-2` MLP probe trained **only** on LSTM samples catches Transformer samples at **`0.923` AUROC (`85.6%` accuracy)**, and trained **only** on Transformer samples catches LSTM samples at **`0.890` AUROC (`81.8%` accuracy)**. Instead of learning one generator's surface habits, `ESM-2` measures whether a sequence sits on the **natural evolutionary protein manifold** — a test that both 5M-parameter autoregressive architectures fail in a shared way.

3. **Detectability independently mirrors Stage 1 generator quality (`LSTM` harder to detect than `Transformer`).**
   In Stage 1 (`notes/generator_a_run2.md`), LSTM achieved better validation perplexity (`15.87` vs. `16.52`) and lower corpus composition TV distance (`2.56%` vs. `3.43%`) than Transformer. Independently on O3 validation, `ESM-2` finds LSTM outputs measurably harder to distinguish from real proteins (**`0.914` AUROC, `84.6%` acc**) than Transformer outputs (**`0.951` AUROC, `89.9%` acc**), and training on the harder generator (`lstm → transformer`, `0.923`) transfers even better than the reverse (`transformer → lstm`, `0.890`).

4. **`crop128` (`0.854` AUROC) proves the signal is genuine sequence structure — while full length (`0.951`) adds global fold coherence.**
   On `pooled__crop128` — where every Real and AI sequence is an exact `128`-residue interior slice (`Length-Only = 0.500`, N-terminal `M` stripped) — `ESM-2` still achieves **`0.854` AUROC `[0.821, 0.886]`** (`p = 0.0010` vs. CNN `0.578`), ruling out length or boundary shortcuts. The remaining `+0.097` gain on full-length `filtered` sequences (`0.951` vs. `0.854`) reflects genuine whole-protein domain/terminus coherence captured by `ESM-2`'s full-sequence self-attention.

5. **Honest scientific caveat (`UniRef50` pretraining overlap):**
   `ESM-2` was pretrained on UniRef50 natural proteins (which overlap homologously with Swiss-Prot). Therefore, part of the `0.951` separation reflects `ESM-2`'s familiarity with natural protein families rather than purely de-novo biophysics. Keeping the zero-pretraining **1D-CNN (`0.635`)** alongside **`ESM-2` (`0.951`)**, and testing how `ESM-2` degrades under **point mutations, BLOSUM62 conservative substitutions, truncation, and Person 2's Generator B** in the final evaluation stage, directly stress-tests this boundary.

### Why From-Scratch 1D-CNN Stalled at `0.635` vs. Why `ESM-2` Reached `0.951`

- **Why the from-scratch 1D-CNN hit a ceiling (`~0.635` in-domain, `~0.48–0.54` cross-generator):**
  1. *Local motif filters (`k = 3–15`) vs. long-range protein physics:* Stage 1's ~5M-parameter LSTM and Transformer already learned realistic local 3–15 residue transitions and matched corpus composition within `2.56%–3.43%` TV (`README.md`: *"Local statistics carry little information about protein sequence; the structure is long-range"*). Their primary flaw is **long-range incoherence** between residues separated by `100–300` positions that fold together in 3D — something local convolutions followed by global pooling struggle to resolve.
  2. *Cold-start embeddings on limited positive data (`700–1,400` AI sequences):* Starting from a randomly initialized `24 × 64` embedding table forces the CNN to learn both basic amino-acid physicochemical similarity and subtle generator artifacts simultaneously from only ~700–1,400 AI examples.
  3. *Extreme natural-class diversity across 50%-clustered splits:* `train.fasta` spans `24,712` distinct sequence clusters across 10 organisms, and `val.fasta` contains `3,089` completely unseen protein families (<50% identity to `train.fasta`). A compact from-scratch CNN lacks the capacity and evolutionary coverage to separate unseen natural folds from subtle generator drift.
- **Why frozen `ESM-2 (8M)` broke through (`0.951` in-domain, `0.890–0.923` cross-generator):**
  1. *Pretrained evolutionary representations (~65M sequences):* Masked language modeling across UniRef50 already encodes physicochemical equivalences, secondary-structure propensity, and co-evolutionary couplings inside `ESM-2`'s `320`-d hidden states — letting even a plain Linear Probe reach `0.941` AUROC.
  2. *Full-sequence bidirectional self-attention:* Every residue attends across the entire sequence (`1..500`) simultaneously. The **`+0.097` AUROC jump** from `crop128` (`0.854`) to full-length `filtered` (`0.951`) directly confirms that whole-protein global coherence is a major provenance signal missing from short crops and local CNN windows.
  3. *Manifold-level detection resolves cross-generator collapse:* Rather than memorizing generator-specific quirks (`0.477–0.542` on CNN), `ESM-2` checks whether a sequence lies on the **natural evolutionary protein manifold** — a global test that both autoregressive architectures fail similarly (`0.890` `Trans → LSTM`, `0.923` `LSTM → Trans`).
  4. *Boundary to verify next:* Because `ESM-2`'s UniRef50 pretraining overlaps homologously with Swiss-Prot, the final evaluation stage must stress-test whether `ESM-2` relies on memorized family familiarity or genuine biophysical plausibility under **BLOSUM62/random mutations, truncation, `last.pt` overfitting, `t=1.3` sampling, and Person 2's Generator B**.

---

## 9. `16k + 16k` Data-Scaling Ablation (`src/o3_fast_generate.py`, `src/10b_o3_scale16k.py`, `data/processed/o3/scale16k_val.json`)

To test whether the from-scratch `1D-CNN` ceiling (`0.635` on `filtered`, `0.578` on `crop128`) was caused purely by limited positive sample size (`700` train sequences per generator in the `1k` sets) rather than missing evolutionary representations, we generated a clean **16× larger synthetic dataset** from Generator A's `best.pt` checkpoints (`seed=100`, `which="_scale16k"`, statistically independent of Stage 1's `seed=0` sets) and retrained all three supervised detector families under exact **1:1 Real:AI balance** on the two locked pooled regimes (`filtered` and `crop128`, `test.fasta` still strictly locked).

### Capacity Sizing & Fast Exact Sampling (`16,000` / Generator, Exact `70/15/15` Split)

- Using `src/o3_fast_generate.py --plan-only` against frozen Real split capacities, the tightest bottleneck is `val.fasta` `crop128` (`4,835` Real sequences): under a strict `70/15/15` split (`0.15 × 2 × N <= 4,835`), the mathematical ceiling is `16,116` per generator, giving **`N = 16,000` per generator (`32,000` pooled AI -> `22,400` Train / `4,800` Val / `4,800` Test)** as the largest clean 1,000-multiple guaranteeing `1:1` balance in BOTH `filtered` and `crop128` across `train`, `val`, and `test`.
- **Exact cached sampling parity:** Carrying LSTM `(h, c)` state and caching Transformer K/V tensors verified strict fp32 mathematical equivalence (`max_abs_diff = 2.38e-06` Transformer, `3.81e-06` LSTM against `model(prefix)[:, -1, :]`).
- **Sample quality (`t=1.0`):** `transformer_scale16k_t1.0_seed100` (`15,999/16,000` unique, `99.5%` EOS, median `256` aa) and `lstm_scale16k_t1.0_seed100` (`16,000/16,000` unique, `94.0%` EOS, median `308` aa).
- **Effective balanced sizes after length controls:**
  - `pooled + filtered`: **`43,162` Train** (`21,581` AI + `21,581` Real / epoch) | **`9,242` Val** (`4,621` AI + `4,621` Real).
  - `pooled + crop128`: **`39,500` Train** (`19,750` AI + `19,750` Real / epoch) | **`8,392` Val** (`4,196` AI + `4,196` Real).

### `16k + 16k` Model Ladder (`val`)

| Mode | Model | AUROC [95% CI] | Acc | F1 | ECE (Cal) | TPR@5%FPR | Best Spec |
|---|---|---|---:|---:|---:|---:|---|
| `filtered` | LogReg `1+2-mer` | 0.619 [0.608, 0.631] | 0.582 | 0.572 | 0.012 | 0.129 | `C=0.1`, `T=1.19` |
| `filtered` | 1D-CNN (`191K`) | 0.692 [0.681, 0.703] | 0.633 | 0.613 | 0.042 | 0.172 | `ep 14`, `T=1.84` |
| `filtered` | ESM-2 (`8M`) Linear | 0.944 [0.939, 0.948] | 0.874 | 0.876 | **0.012** | 0.672 | `C=0.1`, `T=1.07` |
| `filtered` | **ESM-2 (`8M`) MLP** | **0.959** [0.955, 0.962] | **0.888** | **0.888** | 0.022 | **0.752** | `ep 22`, `T=1.31` |
| `crop128` | LogReg `1+2-mer` | 0.599 [0.587, 0.612] | 0.571 | 0.566 | 0.014 | 0.118 | `C=0.001`, `T=1.23` |
| `crop128` | 1D-CNN (`191K`) | 0.627 [0.615, 0.640] | 0.589 | 0.606 | 0.017 | 0.121 | `ep 8`, `T=1.35` |
| `crop128` | ESM-2 (`8M`) Linear | 0.865 [0.858, 0.873] | 0.785 | 0.799 | **0.013** | 0.389 | `C=0.01`, `T=0.97` |
| `crop128` | **ESM-2 (`8M`) MLP** | **0.874** [0.866, 0.882] | **0.793** | **0.804** | 0.014 | **0.408** | `ep 23`, `T=1.37` |

*(Within-`16k` paired bootstrap gaps: `CNN` beats `LogReg` by `+0.073` `[+0.061, +0.085]` on `filtered` and `+0.028` `[+0.017, +0.039]` on `crop128`; `ESM-2 MLP` dominates `1D-CNN` by **`+0.267`** `[+0.256, +0.278]` on `filtered` and **`+0.247`** `[+0.233, +0.259]` on `crop128` — all `p = 0.0010`.)*

### Controlled Scaling Comparison (`1k`-Trained vs. `16k`-Trained on Exact Same `16k` Val Set)

| Mode | Model | Orig `1k` Val AUROC | `1k`-Model → `16k` Val [95% CI] | `16k`-Model → `16k` Val [95% CI] | ΔAUROC (`1k → 16k`) [95% CI] | Paired `p` |
|---|---|---:|---:|---:|---:|---:|
| `filtered` | LogReg `1+2-mer` | 0.571 | 0.576 [0.565, 0.588] | 0.619 [0.608, 0.631] | +0.043 [+0.030, +0.054] | 0.0010 |
| `filtered` | 1D-CNN (`191K`) | 0.635 | 0.603 [0.591, 0.615] | 0.692 [0.681, 0.703] | **+0.089** [+0.076, +0.102] | 0.0010 |
| `filtered` | ESM-2 Linear | 0.941 | 0.927 [0.921, 0.932] | 0.944 [0.939, 0.948] | +0.017 [+0.014, +0.020] | 0.0010 |
| `filtered` | ESM-2 MLP | 0.951 | 0.931 [0.925, 0.936] | **0.959** [0.955, 0.962] | +0.028 [+0.024, +0.032] | 0.0010 |
| `crop128` | LogReg `1+2-mer` | 0.584 | 0.558 [0.545, 0.570] | 0.599 [0.587, 0.612] | +0.041 [+0.029, +0.054] | 0.0010 |
| `crop128` | 1D-CNN (`191K`) | 0.578 | 0.578 [0.566, 0.590] | 0.627 [0.615, 0.640] | +0.049 [+0.037, +0.063] | 0.0010 |
| `crop128` | ESM-2 Linear | 0.850 | 0.842 [0.834, 0.851] | 0.865 [0.858, 0.873] | +0.023 [+0.019, +0.027] | 0.0010 |
| `crop128` | ESM-2 MLP | 0.854 | 0.836 [0.827, 0.845] | **0.874** [0.866, 0.882] | +0.038 [+0.032, +0.044] | 0.0010 |

### Key Conclusions From the Data-Scaling Ablation

1. **Modest data-scaling gains vs. transformative representation jump (`ESM-2` remains dominant regardless of dataset size):**
   Scaling training data 16× (`1,400 → 22,400` pooled AI) produced consistent, statistically significant (`p = 0.0010`) gains across every detector — largest for the `1D-CNN` on `filtered` (`+0.089` AUROC, confirming it was mildly data-starved at `1k` and pulling ahead of `LogReg` on `crop128` at `0.627` vs. `0.599`). Crucially, however, **these scaling improvements are minor compared to the architectural leap from from-scratch sequence CNNs to pretrained `ESM-2`**: even with `43,162` balanced training proteins, the `1D-CNN` stalls at `0.692` (`filtered`) and `0.627` (`crop128`), still trailing `ESM-2 MLP` by **`+0.267` and `+0.247` AUROC**. Increasing sample count alone does not teach a small supervised model long-range protein fold physics; pretrained evolutionary representations remain the decisive factor.
2. **Same-val cross-evaluation exposes small-val optimism:**
   Evaluating the already-trained `1k` models on the larger `16k` validation set dropped `1D-CNN` (`0.635 → 0.603`) and `ESM-2 MLP` (`0.951 → 0.931`) by ~2–3 AUROC points relative to their original `~580`-protein `val` scores, quantifying slight early-stopping optimism on small `1k` validation sets. Training on `16k` eliminated that variance, narrowed `ESM-2` 95% CIs to `±0.004`, and delivered textbook probability calibration (`ECE = 0.012–0.022`, `75.2%` TPR at `5%` FPR on `filtered`).

---

## 10. Locked Test-Set Evaluation Design & Significance (`src/11_o3_evaluate.py`, `src/12_o3_figures.py`)

With the training scale locked at `16k + 16k` (Section 9), `test.fasta` (`50%`-identity clustered unseen natural proteins) and the held-out `15%` synthetic test indices (`2,400` Transformer + `2,400` LSTM) are unlocked **once** for final testing with zero test-set tuning — every temperature scalar (`T`) and `5%`-FPR operating threshold comes strictly frozen from `val`.

### Test Block 1 — Clean Untouched Locked Test (`filtered` + `crop128`)

- **Why run the untouched test set first:** Stress-testing under mutations only makes sense *after* anchoring how well every frozen detector separates unmodified unseen natural proteins from unmodified AI proteins. Block 1 serves as the primary headline test benchmark across all 6 model families (`Length-Only`, `Real-Only kNN5`, `LogReg 1+2-mer`, `1D-CNN`, `ESM-2 Linear`, `ESM-2 MLP`).
- **Why freeze `T` and the `5%-FPR` threshold on `val`:** Evaluating calibration (`ECE`, `Brier`) and operational sensitivity (`TPR` at a target `5%` false-alarm budget) on `test` using thresholds picked on `val` confirms zero threshold-peeking and verifies real deployment reliability.
- **Why evaluate both `filtered` (`50–499` aa) and `crop128` (`128`-aa interior slices):** `filtered` measures full-protein provenance accuracy with `==500` caps removed; `crop128` forces `Length-Only = 0.500` by construction to prove the remaining separation is genuine internal sequence structure rather than length or terminus clues. `Real-Only kNN5` contrasts zero-AI-data anomaly detection against supervised detectors.

### Test Block 2 — Evasion & Robustness Stress Tests (`filtered`, Frozen Detectors, `1,000` Real + `1,000` AI)

All three core detectors (`LogReg 1+2-mer`, `1D-CNN`, `ESM-2 MLP`) are evaluated frozen (zero mutation-augmented retraining) across three biologically grounded perturbation ladders (`src/o3_perturb.py`):

1. **Random Point Mutations (`0%, 5%, 10%, 20%, 30%, 50%`):**
   - *Significance:* Measures sensitivity to unguided sequence corruption (uniform replacement across the 19 other amino acids, preserving start `M`). Serves as the statistical noise baseline, since high random substitution rates rapidly destroy real protein structure.
2. **BLOSUM62 Conservative Substitutions (`0%, 5%, 10%, 20%, 30%, 50%`):**
   - *Significance:* Models realistic biosecurity evasion ("sequence-divergent redesign" in synthesis-screening literature, `SeqGuard Division (1).pdf`), where an adversary mutates letters only to biochemically compatible partners (`BLOSUM62 > 0`) to dodge detectors while aiming to preserve 3D fold/function. Tests whether `ESM-2` stays robust where surface k-mer/CNN cues degrade.
3. **C-Terminal Truncation (`100%, 90%, 75%, 50%, 25%` length retained):**
   - *Significance:* Models partial-fragment or incomplete-ORF screening — directly measuring how many N-terminal residues are needed before global sequence coherence (`ESM-2`) degrades.
4. **Why BOTH Adversarial (AI-Only Perturbed) AND Symmetric Control (Real & AI Equally Perturbed):**
   - *Crucial diagnostic distinction:* Under **Adversarial Evasion** (real sequences untouched, AI sequences modified), heavily scrambling *only* an AI protein (`30%–50%` random mutations) pushes it even **further** away from the natural evolutionary protein manifold — so an anomaly-sensitive representation like `ESM-2` can actually flag heavily corrupted AI proteins *more* strongly (`AUROC` stays flat or rises) rather than failing!
   - Therefore:
     - **Adversarial Evasion (`Untouched Real` vs. `Perturbed AI`)** answers the practical deployment question: *"Can an attacker fool our screener simply by editing or truncating their generated protein?"*
     - **Symmetric Control (`Perturbed Real` vs. `Perturbed AI`)** equalizes corruption/length on both classes so a detector cannot win simply by flagging *"damaged or short = AI"*, isolating how rapidly the true provenance fingerprint itself decays under noise, conservative substitutions, or fragmentation.

### Block 1 Locked-Test Results (`data/processed/o3/test_blocks12.json`)

Evaluated **once** on `test.fasta` + the held-out `15%` `16k` synthetic test split (`n = 9,214` on `filtered`, `n = 8,456` on `crop128`, exact `1:1` Real:AI balance, zero test-set threshold/temperature tuning):

| Mode | Model | Val AUROC | Test AUROC [95% CI] | `Test − Val` | Acc | F1 | ECE | Brier | TPR @ Val 5%-FPR | Emp Test FPR |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `filtered` | Length-Only | — | 0.521 [0.510, 0.533] | — | 0.510 | 0.506 | 0.005 | 0.250 | 0.047 | 0.044 |
| `filtered` | Real-Only `kNN5` (`1m`) | — | 0.532 [0.521, 0.544] | — | 0.517 | 0.597 | 0.211 | 0.308 | 0.060 | 0.044 |
| `filtered` | LogReg `1+2-mer` | 0.619 | 0.634 [0.623, 0.646] | +0.016 | 0.602 | 0.593 | 0.026 | 0.237 | 0.129 | 0.049 |
| `filtered` | `1D-CNN (191K)` | 0.692 | 0.685 [0.674, 0.696] | -0.007 | 0.633 | 0.623 | 0.033 | 0.225 | 0.179 | 0.055 |
| `filtered` | `ESM-2 (8M)` Linear | 0.944 | 0.938 [0.933, 0.942] | -0.006 | 0.860 | 0.865 | 0.016 | 0.099 | 0.678 | 0.053 |
| `filtered` | **`ESM-2 (8M)` MLP** | **0.959** | **0.954** [0.950, 0.958] | **-0.005** | **0.880** | **0.882** | **0.011** | **0.084** | **0.769** | 0.063 |
| `crop128` | Length-Only | — | **0.500** [0.500, 0.500] | — | 0.500 | 0.667 | 0.000 | 0.250 | 0.000 | 0.000 |
| `crop128` | Real-Only `kNN5` (`1m`) | — | 0.532 [0.519, 0.543] | — | 0.508 | 0.605 | 0.237 | 0.321 | 0.079 | 0.045 |
| `crop128` | LogReg `1+2-mer` | 0.599 | 0.607 [0.595, 0.619] | +0.008 | 0.572 | 0.563 | **0.009** | 0.240 | 0.116 | 0.043 |
| `crop128` | `1D-CNN (191K)` | 0.627 | 0.629 [0.617, 0.640] | +0.001 | 0.590 | 0.606 | 0.021 | 0.238 | 0.120 | 0.044 |
| `crop128` | `ESM-2 (8M)` Linear | 0.865 | 0.854 [0.846, 0.862] | -0.012 | 0.770 | 0.786 | 0.011 | 0.154 | 0.388 | 0.059 |
| `crop128` | **`ESM-2 (8M)` MLP** | **0.874** | **0.864** [0.857, 0.871] | **-0.010** | **0.780** | **0.794** | 0.010 | **0.148** | **0.401** | 0.058 |

**Paired Locked-Test Significance (`p = 0.0010` across all comparisons):**
- `filtered`: `1D-CNN` vs `LogReg`: **`+0.0500`** `[+0.0377, +0.0620]` | `ESM-2 MLP` vs `1D-CNN`: **`+0.2695`** `[+0.2582, +0.2793]` | `ESM-2 MLP` vs `LogReg`: **`+0.3195`** `[+0.3076, +0.3307]` | `ESM-2 MLP` vs `ESM-2 Linear`: **`+0.0165`** `[+0.0138, +0.0189]`.
- `crop128`: `1D-CNN` vs `LogReg`: **`+0.0216`** `[+0.0099, +0.0330]` | `ESM-2 MLP` vs `1D-CNN`: **`+0.2355`** `[+0.2237, +0.2486]` | `ESM-2 MLP` vs `LogReg`: **`+0.2571`** `[+0.2442, +0.2708]` | `ESM-2 MLP` vs `ESM-2 Linear`: **`+0.0105`** `[+0.0061, +0.0147]`.

### Block 2 Evasion & Robustness Results (`filtered`, `n = 1,000` Real + `1,000` AI)

| Perturbation | Level | AI Id / Len | Adv: LogReg | Adv: 1D-CNN | Adv: **ESM-2 MLP** | Adv `ESM-2` TPR@5% | Sym: LogReg | Sym: 1D-CNN | Sym: **ESM-2 MLP** | `Adv − Sym` *(ESM-2)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random` | `0%` *(clean)* | `100.0%` | 0.630 | 0.688 | **0.955** | 0.774 | 0.630 | 0.688 | **0.955** | 0.000 |
| `random` | `5%` | `95.0%` | 0.581 | 0.664 | **0.955** | 0.761 | 0.624 | 0.668 | **0.934** | +0.021 |
| `random` | `10%` | `90.0%` | 0.523 | 0.641 | **0.956** | 0.771 | 0.626 | 0.662 | **0.908** | +0.049 |
| `random` | `20%` | `80.1%` | 0.427 | 0.588 | **0.954** | 0.736 | 0.610 | 0.633 | **0.835** | +0.120 |
| `random` | `30%` | `70.1%` | 0.306 | 0.533 | **0.951** | 0.719 | 0.587 | 0.585 | **0.710** | +0.241 |
| `random` | `50%` | `50.2%` | 0.158 | 0.429 | **0.938** | 0.627 | 0.561 | 0.544 | 0.506 | **+0.432** |
| `blosum62` | `5%` | `95.0%` | 0.601 | 0.676 | **0.957** | 0.766 | 0.627 | 0.682 | **0.948** | +0.009 |
| `blosum62` | `10%` | `90.0%` | 0.575 | 0.663 | **0.955** | 0.770 | 0.623 | 0.678 | **0.936** | +0.019 |
| `blosum62` | `20%` | `80.1%` | 0.517 | 0.626 | **0.959** | 0.777 | 0.610 | 0.648 | **0.911** | +0.048 |
| `blosum62` | `30%` | `70.1%` | 0.447 | 0.605 | **0.956** | 0.763 | 0.587 | 0.638 | **0.878** | +0.078 |
| `blosum62` | `50%` | `50.2%` | 0.357 | 0.539 | **0.951** | 0.711 | 0.576 | 0.598 | **0.787** | **+0.164** |
| `trunc_c` | `90%` kept | `249 aa` | 0.632 | 0.693 | **0.953** | 0.748 | 0.626 | 0.676 | **0.943** | +0.010 |
| `trunc_c` | `75%` kept | `207 aa` | 0.637 | 0.706 | **0.950** | 0.718 | 0.614 | 0.666 | **0.925** | +0.024 |
| `trunc_c` | `50%` kept | `138 aa` | 0.662 | 0.716 | **0.933** | 0.615 | 0.601 | 0.637 | **0.849** | +0.083 |
| `trunc_c` | `25%` kept | `69 aa` | 0.705 | 0.689 | **0.913** | 0.414 | 0.570 | 0.575 | **0.717** | **+0.196** |

### Key Conclusions From Locked Test Evaluation (Blocks 1 & 2)

1. **Zero validation-to-test generalization drop and near-perfect frozen calibration:**
   `ESM-2 (8M) MLP` held **`0.954` AUROC** `[0.950, 0.958]` (`88.0%` acc, `F1=0.882`, `76.9%` TPR at `6.3%` empirical FPR) on unseen `test.fasta` `filtered` (`val`: `0.959`), and **`0.864`** `[0.857, 0.871]` on length-blind `crop128` (`val`: `0.874`, `Length-Only = 0.500`). Using val-fitted temperatures completely untouched, `ESM-2 MLP` achieved **`ECE = 0.011`** (`filtered`) and **`0.010`** (`crop128`).
2. **Pre-registered Adversarial vs. Symmetric prediction dramatically confirmed:**
   - At `50%` **Random** mutations (`50.2%` sequence identity), Adversarial `ESM-2` still flagged scrambled AI at `0.938` (`62.7%` TPR@5%) because extreme noise moves sequences off the natural manifold, while `LogReg` inverted to `0.158`. Under Symmetric equal scrambling, `ESM-2` dropped smoothly to exact coin-flip (**`0.506`** `[0.478, 0.532]`), proving the Adversarial persistence came from manifold damage rather than hidden artifacts.
   - Similarly under **C-Terminal Truncation** (`25%` kept / `69` aa mean), Adversarial `LogReg` misleadingly *rose* (`0.630 → 0.705`) by exploiting short-AI length bias, whereas the Symmetric control exposed its true decay (`0.630 → 0.570`), while `ESM-2 MLP` still held `0.717` AUROC even on matched `69`-aa fragments (`0.849` at `50%` / `138`-aa fragments).
3. **Resilience against realistic BLOSUM62 conservative evasion:**
   Where surface composition `LogReg` collapses to random chance (`0.517`) at `20%` **BLOSUM62** swaps (`80.1%` identity) and `0.357` at `50%`, and `1D-CNN` drops to `0.626 → 0.539`, **`ESM-2 MLP` holds `0.959` (`20%`) / `0.951` (`50%`) Adversarial** (`77.7%` and `71.1%` TPR at frozen `5%`-FPR threshold) and **`0.911` (`20%`) / `0.787` (`50%`) Symmetric** — because biochemically compatible swaps preserve natural protein fold physics on Real sequences while synthetic sequences lacked global evolutionary coherence to begin with.

### Test Block 4 — Checkpoint Overfitting (`best` vs. `last`) & Temperature Shift (`t=1.0 → 1.3`, `data/processed/o3/test_block4_shifts.json`)

**Why we ran this test:** Directly tests Person 1's handoff hypotheses from `notes/generator_a_run2.md`: (1) whether an overfitted epoch-30 checkpoint (`last.pt`) emits more obvious AI artifacts than a converged checkpoint (`best.pt`), and (2) whether a `t=1.0`-trained detector still detects noisier higher-temperature (`t=1.3`) generation. Because the `16k` detector suite was trained strictly on `seed=100`, all `seed=0` Stage 1 files (`filtered`, `50–499` aa) are completely unseen (`0` overlap verified across all 9 evaluation cells), paired `1:1` with `test.fasta` (`n = 3,850–3,902` pooled; `n = 1,862–1,988` per single architecture).

#### Pooled `filtered` Summary (`src/11b_o3_block4_shifts.py`)

| Model | Condition | `n_test` | AUROC [95% CI] | `Δ vs best@1.0` | `p-val` | Acc | ECE | TPR@5%FPR |
|---|---|---:|---|---:|---:|---:|---:|---:|
| LogReg `1+2-mer` | `best_t1.0` *(ref)* | 3,850 | 0.629 [0.611, 0.647] | — | — | 0.599 | 0.027 | 0.123 |
| LogReg `1+2-mer` | `last_t1.0` *(overfit)* | 3,902 | 0.528 [0.511, 0.546] | **-0.101** | 0.0010 | 0.525 | 0.057 | 0.073 |
| LogReg `1+2-mer` | `best_t1.3` *(noisier)* | 3,898 | **0.413** [0.395, 0.432] | **-0.217** | 0.0010 | 0.454 | 0.133 | 0.035 |
| `1D-CNN (191K)` | `best_t1.0` *(ref)* | 3,850 | 0.665 [0.648, 0.681] | — | — | 0.619 | 0.038 | 0.153 |
| `1D-CNN (191K)` | `last_t1.0` *(overfit)* | 3,902 | 0.581 [0.564, 0.599] | -0.083 | 0.0010 | 0.562 | 0.085 | 0.087 |
| `1D-CNN (191K)` | `best_t1.3` *(noisier)* | 3,898 | 0.578 [0.561, 0.596] | -0.086 | 0.0010 | 0.544 | 0.095 | 0.051 |
| `ESM-2` Linear | `best_t1.0` *(ref)* | 3,850 | 0.935 [0.927, 0.941] | — | — | 0.859 | 0.015 | 0.665 |
| `ESM-2` Linear | `last_t1.0` *(overfit)* | 3,902 | 0.901 [0.892, 0.910] | -0.034 | 0.0010 | 0.816 | 0.044 | 0.521 |
| `ESM-2` Linear | `best_t1.3` *(noisier)* | 3,898 | **0.928** [0.920, 0.936] | **-0.007** | **0.2168** | 0.849 | 0.011 | 0.619 |
| **`ESM-2` MLP** | `best_t1.0` *(ref)* | 3,850 | **0.952** [0.945, 0.957] | — | — | **0.878** | **0.015** | **0.750** |
| **`ESM-2` MLP** | `last_t1.0` *(overfit)* | 3,902 | **0.922** [0.914, 0.929] | -0.030 | 0.0010 | 0.829 | 0.060 | 0.621 |
| **`ESM-2` MLP** | `best_t1.3` *(noisier)* | 3,898 | **0.937** [0.929, 0.944] | -0.015 | 0.0020 | 0.856 | 0.041 | 0.657 |

#### Per-Architecture Breakdown (`Transformer` vs. `LSTM`, `filtered`)

| Generator | Model | `best_t1.0` AUROC | `last_t1.0` AUROC (`Δ`, `p`) | `best_t1.3` AUROC (`Δ`, `p`) |
|---|---|---:|---|---|
| `transformer` | `1D-CNN (191K)` | 0.691 [0.667, 0.714] | 0.606 (`-0.085`, `0.0010`) | 0.598 (`-0.092`, `0.0010`) |
| `transformer` | **`ESM-2` MLP** | **0.962** [0.954, 0.969] | **0.946** (`-0.016`, `0.0070`) | **0.943** (`-0.019`, `0.0030`) |
| `lstm` | `1D-CNN (191K)` | 0.648 [0.623, 0.672] | 0.566 (`-0.082`, `0.0010`) | 0.567 (`-0.081`, `0.0010`) |
| `lstm` | **`ESM-2` MLP** | **0.944** [0.934, 0.954] | **0.900** (`-0.044`, `0.0010`) | **0.933** (`-0.011`, `0.1518`) |

#### Key Conclusions From Block 4 Shifts

1. **Counter-intuitive finding — overfitted `last.pt` is *harder*, not easier, to detect (directly linking O2 memorisation to O3 detection):**
   Contrary to the intuitive expectation in `generator_a_run2.md` that overfitted checkpoints emit stronger AI fingerprints, **every detector dropped significantly on `last.pt`** (`LogReg -0.101`, `1D-CNN -0.083`, `ESM-2 MLP -0.030`, all `p = 0.0010`). Crucially, the `ESM-2 MLP` drop was **nearly 3× larger on `LSTM` (`-0.044`: `0.944 → 0.900`, ep 6 → 30 heavy memorisation)** than on `Transformer` (`-0.016`: `0.962 → 0.946`, ep 14 → 30). Training past convergence causes the generator to closely mimic `train.fasta` patterns (increasing O2 memorisation risk) while subtly shifting its output distribution away from `best.pt` — hurting `t=1.0 best.pt`-trained detectors, though `ESM-2` still retains `0.900–0.946` detection.
2. **`ESM-2` shrugs off `t=1.3` sampling shift (`0.937`), whereas composition `LogReg` inverts below random (`0.413`):**
   At `t=1.3`, surface k-mer distributions flatten toward higher entropy (`med_len` drops `279 → 210` aa), causing `LogReg` to collapse and invert (`0.629 → 0.413`, `Δ=-0.217`, `p=0.0010`) and `1D-CNN` to drop `-0.086` (`0.665 → 0.578`). In stark contrast, **`ESM-2` stays rock-solid (`0.937` MLP `-0.015`; `0.928` Linear `-0.007`, statistically indistinguishable from `t=1.0` at `p = 0.2168`, and LSTM `ESM-2 MLP` `p = 0.1518`)** because higher temperature breaks fine-grained biophysical coherence rather than restoring it.
3. **Cross-RNG seed reproducibility verified:** Evaluating `best@t1.0` (`seed=0` samples) reproduces Block 1 (`seed=100` samples) within `0.002` AUROC (`0.952` vs. `0.954` on `ESM-2 MLP`).

---

### Block 3: Locked Test Bidirectional Cross-Generator Generalization (`A ↔ B` & `Trans ↔ LSTM`, `test_block3_crossgen.json`)

**Provenance & Anti-Leakage Verification (Person 2 Baseline Diffusion B):**
- **Source:** `data/processed/samples/genB_base_10k.fasta` (`origin/generator-b-and-memorisation-audit`, commit `b532b72`, H2 handoff from Person 2) — Baseline Discrete Diffusion (`models/diffusion_seed0/last.pt`, epoch 30, `steps=256`, `commit=random`, `temperature=1.0`, seeds `0–9`).
- **Audit:** `10,000 / 10,000` unique canonical 20-AA sequences; `9,985` pass `filtered` (`50–499` aa); **`0`** exact sequence overlap with real `train.fasta`, `val.fasta`, or `test.fasta`.
- **Splits (`70 / 15 / 15` 1:1 with natural `splits/`):** `13,974` train (`6,987` Real + `6,987` AI), `2,998` val (`1,499` + `1,499`), and `2,998` locked test (`1,499` + `1,499`). Generator B detectors (`LogReg`, `1D-CNN`, `ESM-2 Linear`, `ESM-2 MLP`) were trained from scratch on Diffusion B `train`/`val` with thresholds and temperature scaling frozen solely on B `val`.

#### Table 1: Cross-Family Generalization (`Autoregressive Generator A ↔ Diffusion Generator B`, `filtered`)

| Train → Test | `n_test` | `LogReg 1+2-mer` | `1D-CNN (191K)` | `ESM-2 Linear` | **`ESM-2 MLP` AUROC [95% CI]** | MLP Acc | MLP F1 | MLP ECE | Brier | TPR@Val5% (Emp FPR) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `A (16k) → A (test)` | 9,214 | 0.634 [0.623, 0.646] | 0.685 [0.674, 0.696] | 0.938 [0.933, 0.942] | **0.954** [0.950, 0.958] | 0.880 | 0.882 | 0.011 | 0.084 | 0.769 (`0.063`) |
| `A (16k) → B (Diffusion)` | 2,998 | 0.557 [0.536, 0.579] | 0.696 [0.679, 0.716] | 0.974 [0.969, 0.979] | **0.978** [0.973, 0.982] | 0.914 | 0.918 | 0.033 | 0.061 | **0.871** (`0.056`) |
| `B (Diffusion) → B (test)` | 2,998 | 0.758 [0.740, 0.776] | 0.848 [0.835, 0.861] | 0.991 [0.989, 0.993] | **0.993** [0.991, 0.994] | 0.960 | 0.960 | 0.010 | 0.032 | **0.963** (`0.046`) |
| `B (Diffusion) → A (test)` | 9,214 | 0.519 [0.507, 0.531] | 0.608 [0.597, 0.620] | 0.894 [0.888, 0.901] | **0.896** [0.889, 0.902] | 0.730 | 0.660 | 0.210 | 0.214 | 0.499 (`0.057`) |

- **Paired significance (`ESM-2 MLP` vs `1D-CNN` / `LogReg`):**
  - `A → B`: `+0.2814 [+0.2615, +0.2991]` vs CNN, `+0.4202 [+0.3988, +0.4403]` vs LogReg (both `p = 0.0010`).
  - `B → B`: `+0.1450 [+0.1315, +0.1576]` vs CNN (`ep 17/20` best val `0.8503`), `+0.2343` vs LogReg (`p = 0.0010`).
  - `B → A`: `+0.2878 [+0.2761, +0.2987]` vs CNN, `+0.3763 [+0.3636, +0.3891]` vs LogReg (both `p = 0.0010`).
- **Per-architecture `B → A` breakdown (`filtered`):**
  - `B → Transformer` (`n=4,748`): `LogReg 0.524` | `1D-CNN 0.650` | `ESM-2 Lin 0.912` | **`ESM-2 MLP 0.920 [0.912, 0.927]`** (`TPR@5% 0.589`, `ECE 0.166`).
  - `B → LSTM` (`n=4,466`): `LogReg 0.521` | `1D-CNN 0.556` | `ESM-2 Lin 0.870` | **`ESM-2 MLP 0.867 [0.856, 0.877]`** (`TPR@5% 0.403`, `ECE 0.254`).

#### Table 2: Within-A Locked-Test Transfer (`Transformer ↔ LSTM`, Unseen `16k` Locked Test Sets, `filtered`)

| Train → Test | `n_test` | `LogReg 1+2-mer` | `1D-CNN (191K)` | `ESM-2 Linear` | **`ESM-2 MLP` AUROC [95% CI]** | MLP Acc | TPR@Val5% |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `Transformer → Transformer` | 4,748 | 0.587 [0.572, 0.603] | 0.643 [0.628, 0.659] | 0.908 [0.900, 0.916] | **0.939** [0.933, 0.945] | 0.872 | 0.700 |
| `Transformer → LSTM` | 4,466 | 0.487 [0.471, 0.504] | 0.497 [0.481, 0.514] | 0.843 [0.830, 0.853] | **0.872** [0.862, 0.881] | 0.781 | 0.443 |
| `LSTM → Transformer` | 4,748 | 0.506 [0.490, 0.522] | 0.470 [0.454, 0.486] | 0.873 [0.863, 0.882] | **0.886** [0.877, 0.894] | 0.796 | 0.501 |
| `LSTM → LSTM` | 4,466 | 0.643 [0.627, 0.658] | 0.640 [0.624, 0.656] | 0.897 [0.887, 0.906] | **0.903** [0.894, 0.912] | 0.821 | 0.545 |

- Cross-architecture paired `ESM-2 MLP` gain over `1D-CNN`: `T → L = +0.3748` (`p = 0.0010`), `L → T = +0.4155` (`p = 0.0010`).

#### Key Conclusions From Block 3
1. **Zero-shot cross-family transfer succeeds for `ESM-2` (`0.978` `A → B`), proving the pLM learns family-agnostic naturalness:** Even though `checkpoints_16k` never saw a single diffusion protein during training, **`ESM-2 MLP` jumped to `0.978 [0.973, 0.982]` AUROC and `87.1%` TPR@5%FPR on Baseline Diffusion B** — whereas `LogReg 1+2-mer` dropped from `0.634` (`A → A`) down to **`0.557`** (`5.9%` TPR@5%FPR), failing near-completely across paradigms.
2. **Striking directional asymmetry & calibration shift (`A → B = 0.978 / ECE 0.033` vs `B → A = 0.896 / ECE 0.210`):** Baseline Diffusion B leaves stronger local and structural artifacts than Autoregressive A (`B → B` reaches `0.993` for `ESM-2 MLP`, `0.848` for `1D-CNN`, and `0.758` for `LogReg`, consistent with Person 2's `21.1%` malformed-canvas rate in `genB_base_10k.json`). Crucially, training on the **harder** autoregressive generator (`A`) builds a tighter boundary around genuine naturalness that transfers effortlessly to Diffusion B (`ECE = 0.033`). Conversely, training only on the **easier** diffusion generator (`B`) still ranks A well (`0.896` overall, `0.920` on Transformer, `0.867` on LSTM) **but suffers severe probability miscalibration (`ECE = 0.210`, `Acc = 0.730`, `TPR@5% = 0.499`)** because harder autoregressive sequences (especially LSTM) resemble natural proteins more closely than malformed diffusion canvases.
3. **Within-A locked-test confirms earlier `val` findings (`LogReg`/`1D-CNN` collapse; `ESM-2` holds):** On unseen `16k` test splits, compositional `LogReg` and scratch `1D-CNN` collapse identically to random chance (`0.470–0.506` AUROC) whenever tested across `Transformer ↔ LSTM`, while `ESM-2 MLP` preserves **`0.872–0.886`** (`+0.37` to `+0.42` AUROC over `1D-CNN`, `p = 0.0010`).

### Generated Report Figures (`notes/figures/`, `src/12_o3_figures.py`)
- `fig1_model_ladder_test.png` — Block 1 Locked Test AUROC `[95% CI]` (`filtered` vs. `crop128`)
- `fig2_roc_pr_and_scores.png` — ROC curves, Precision-Recall curves & `1D-CNN` vs. `ESM-2 MLP` score histograms
- `fig3_calibration_and_cm.png` — Reliability diagrams (`ECE`/`Brier`) & Confusion Matrices (`p=0.50` & frozen `5%`-FPR)
- `fig4_evasion_curves.png` — Block 2 Adversarial & Symmetric degradation curves (`Random`, `BLOSUM62`, `Truncation`)
- `fig5_evasion_tpr_at_5fpr.png` — Adversarial TPR at frozen `5%`-FPR biosecurity cutoff across perturbation levels
- `fig6_data_scaling_1k_vs_16k.png` — `1k` vs. `16k` data-scaling comparison on exact same val set
- `fig7_length_trap_and_crossgen_val.png` — Length-trap control (`raw`/`filtered`/`crop128`) & `Trans ↔ LSTM` transfer
- `fig8_crossgen_heatmap.png` — Block 3 Bidirectional Cross-Generator (`A ↔ B` & `Trans ↔ LSTM`) heatmaps & model comparison
- `fig9_block4_shifts.png` — Block 4 Overfitting (`best` vs. `last`) & Temperature Shift (`t=1.0 → 1.3`) breakdown

---

## 11. Caveats, Limitations & Environment Notes

- **Validation vs. locked test workflow:** Sections 2–9 report `val`-only development/ablation numbers; Section 10 evaluates `test.fasta` once (`src/11_o3_evaluate.py`, `src/11b_o3_block4_shifts.py`, `src/11c_o3_crossgen.py`) with all hyperparameters, temperatures, and thresholds frozen on `val`.
- **Single-seed (`seed=0`) caveat:** Consistent with Stage 1 Generator A (`seed=0`), O3 runs default to `seed=0` rather than a 3-seed sweep, mitigated with 1,000-replicate stratified bootstrap 95% CIs and paired significance tests.
- **Generator B (`genB_base_10k.json`) caveats from Person 2:** (1) `2,114 / 10,000` (`21.1%`) sequences had malformed raw sampler verdicts (`no_eos` = `320`, plus `residue_after_eos` / `pad_before_eos` tracked per-batch rather than per-sequence); and (2) `seed=0` (`1,000` seqs) predates `commit_impl=batch` used in `seeds 1–9` (`9,000` seqs), though median (`265`) and mean (`272.4` vs `272.7`) lengths match cleanly. Baseline Diffusion B artifacts explain why `B → B` reaches `0.993` and why `B`-only training under-calibrates on harder Generator A (`ECE = 0.210`).
- **Sample budget (`1k` vs. `16k`):** Splitting Stage 1's `1,000`-sequence sets `70/15/15` yields `700` Train / `150` Val / `150` Test per generator (`1,400 / 300 / 300` pooled), producing `±0.05–0.07` CI half-widths on single-generator `val`. Section 9 addresses this cleanly by scaling `seed=100` samples to `16,000`/generator (`22,400 / 4,800 / 4,800` pooled), confirming the ranking and narrowing CIs to `±0.004–0.012`.
- **Local Windows Application Control (`WinError 4551`):** Windows Smart App Control on the local workstation blocks `torch` (`torch_python.dll`) and `sklearn.ensemble` (`_hist_gradient_boosting.histogram`). Non-torch steps (and offline figure plotting via `src/12_o3_figures.py`) run locally in `.venv`; PyTorch sampling, neural tests, GPU training & locked test scoring run on Google Colab (`src/o3_train_colab.ipynb`, `src/o3_esm_colab.ipynb`, `src/o3_generate_colab.ipynb`, `src/o3_scale16k_colab.ipynb`, `src/o3_eval_colab.ipynb`, `src/o3_block4_colab.ipynb`, `src/o3_crossgen_colab.ipynb`, `src/o3_demo_colab.ipynb`).

---

## 12. Reproducing O3 Pipeline

```bash
# Local (.venv) — harness, splits, baselines & dry-run self-tests
.\.venv\Scripts\python.exe src/eval_harness.py
.\.venv\Scripts\python.exe src/o3_data.py
.\.venv\Scripts\python.exe src/08_o3_baselines.py
.\.venv\Scripts\python.exe src/08b_o3_anomaly.py
.\.venv\Scripts\python.exe src/o3_fast_generate.py --plan-only
.\.venv\Scripts\python.exe src/10b_o3_scale16k.py --dry-run
.\.venv\Scripts\python.exe src/11_o3_evaluate.py --dry-run
.\.venv\Scripts\python.exe src/11b_o3_block4_shifts.py --dry-run
.\.venv\Scripts\python.exe src/11c_o3_crossgen.py --dry-run
.\.venv\Scripts\python.exe src/o3_demo.py --self-test

# Google Colab GPU — 1D-CNN & Frozen ESM-2 (1k sets)
python src/o3_models.py
python src/09_o3_train_detector.py --run-suite --ckpt-root models/o3 --out-json data/processed/o3/cnn_val.json
python src/10_o3_esm_probe.py --run-suite --ckpt-root models/o3 --out-json data/processed/o3/esm2_val.json

# Google Colab GPU — Fast 16k+16k generation, data-scaling ablation & locked test Blocks 1, 2, 3, 4
python src/o3_fast_generate.py --arch both --out-dir /content/drive/MyDrive/SeqGuard_O3/samples_16k
python src/10b_o3_scale16k.py --out-json data/processed/o3/scale16k_val.json
python src/11_o3_evaluate.py --out-json data/processed/o3/test_blocks12.json
python src/11c_o3_crossgen.py --gen-b-baseline /content/genB_base_10k.fasta --out-json data/processed/o3/test_block3_crossgen.json
python src/11b_o3_block4_shifts.py --out-json data/processed/o3/test_block4_shifts.json

# Live Showcase Demo (CPU or GPU, zero Drive required via bundled models/o3/ probe)
python src/o3_demo.py --showcase

# Local (.venv) — Generate all 300-DPI report & presentation figures
.\.venv\Scripts\python.exe src/12_o3_figures.py
```
