# Track O3 — Data Audit, Shared Harness & Baseline Findings (Steps 1–4b)

**Scope:** Objective O3 (Passive Provenance Detection) & shared evaluation harness, evaluated strictly on the **validation** split (`seed=0`). The frozen test split (`data/processed/splits/test.fasta`) has **not** been touched and remains locked until final Step 6 evaluation.

**Reference artifacts & commits:**
- `src/eval_harness.py` (`48d1d31`, updated `550d2d5`) — shared O2/O3 metrics, calibration, bootstrap CIs & significance tests
- `src/o3_data.py` & `data/processed/o3/o3_splits.json` (`6006cf0`, updated `550d2d5`) — O3 split manifest & length-control loader
- `src/08_o3_baselines.py` & `data/processed/o3/baselines_val.json` (`550d2d5`) — Step 4(a) Length-Only & k-mer Logistic Regression
- `src/08b_o3_anomaly.py` & `data/processed/o3/anomaly_val.json` (`8b52129`) — Step 4(b) Real-only Unsupervised Anomaly Detection

---

## 1. Pipeline Foundations & Anti-Leakage Protections (Steps 1–3)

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

Inspecting the actual Stage 1 splits and Generator A sample FASTAs revealed that the length confound is **two-sided plus interior-shifted**, not only a spike at 500:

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

## 3. Step 4(a) Findings: Length-Only Check & Composition LogReg (`val` only)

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

## 4. Step 4(b) Findings: Unsupervised Real-Only Anomaly Detection (`val` only)

`src/08b_o3_anomaly.py` tested whether an unsupervised **one-class** detector trained **only on unlabeled Real proteins** from `train.fasta` (`45,461` raw / `45,360` filtered / `39,662` crop128; **zero** AI examples and **zero** labels seen during fitting) could avoid supervised cross-generator collapse:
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

6. **Empirical case for Step 5 (Sequence-Order Neural Detectors):**
   Order-blind frequency vectors plateau around `0.56–0.61` AUROC and fail cross-generator generalization. Whether provenance fingerprints exist in **local multi-residue motifs and long-range sequence order** — invisible to `1-mer`/`2-mer` counts — is the exact hypothesis Step 5 (`MultiScale1DCNN` on Colab GPU) is set up to test.

---

## 6. Caveats, Limitations & Environment Notes

- **Validation-only numbers:** All metrics in this note are from `val` only; `test.fasta` and AI `test` indices remain locked for Step 6's single final evaluation pass.
- **Single-seed (`seed=0`) caveat:** Consistent with Stage 1 Generator A (`seed=0`), O3 runs default to `seed=0` rather than a 3-seed sweep, mitigated with 1,000-replicate stratified bootstrap 95% CIs and paired significance tests.
- **Sample budget (`n = 1,000` per generator file):** Splitting 1,000 sequences `70/15/15` yields `700` Train / `150` Val / `150` Test per single generator (`1,400 / 300 / 300` pooled), producing `±0.05–0.07` CI half-widths on single-generator `val`. `src/o3_data.py` auto-scales if larger sample files are drawn later from Person 1's checkpoints.
- **Local Windows Application Control (`WinError 4551`):** Windows Smart App Control on the local workstation blocks `torch` (`torch_python.dll`) and `sklearn.ensemble` (`_hist_gradient_boosting.histogram`). All non-torch Steps 1–4(b) run locally in `.venv`; PyTorch neural training & model tests (Step 5 onward) execute on Google Colab GPU.

---

## 7. Reproducing Steps 1–4(b)

```bash
.\.venv\Scripts\python.exe src/eval_harness.py
.\.venv\Scripts\python.exe src/o3_data.py
.\.venv\Scripts\python.exe src/08_o3_baselines.py
.\.venv\Scripts\python.exe src/08b_o3_anomaly.py
```
