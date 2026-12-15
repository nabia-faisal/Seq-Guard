# Objective O3: Passive AI-Generated Protein Sequence Detection, Calibration, and Robustness

**Author:** Abdul Wasay (Person 3 — Detector Lead, CS320 SeqGuard)  
**Scope:** Passive Provenance Classification, Data-Scaling Ablation, Adversarial & Symmetric Evasion Curves, Checkpoint/Temperature Shift Stress Tests, Cross-Generator Generalization, Live Demo, and Handoff to Stage 3 (H3)

---

## 1. Problem Framing: Passive vs. Active Provenance Detection

Generative protein models such as autoregressive language models and diffusion architectures (e.g., RFdiffusion) can synthesize novel amino-acid sequences *de novo*, creating a growing provenance gap alongside wet-lab biosecurity and dual-use governance concerns. As discussed in recent active-watermarking work (*SynthIDBio*, Nature, 2026), cryptographic or statistical watermarks can verify synthetic origin **only when the generator cooperates** and embeds a signal at sampling time. **SeqGuard Objective O3** addresses the complementary **passive detection** setting: distinguishing real biological proteins from unwatermarked AI-generated sequences using sequence data alone, without modifying or trusting the upstream generator.

Because biosecurity evaluation carries dual-use risks, SeqGuard enforces a **strictly benign allowlist scope**:
- All natural training, validation, and test sequences come exclusively from **10 non-pathogenic model organisms** in `UniProtKB/Swiss-Prot` release `2026_04` (`04-Nov-2026`).
- Zero virulence factors, toxins, or high-consequence pathogens appear in the dataset, classifiers, perturbations, or live inference demos.

The core scientific question of Objective O3 is whether passive detection relies on **brittle surface artifacts** (sequence length, raw amino-acid frequencies, or uncalibrated model checkpoints) or on **deeper biophysical and evolutionary structure** captured by pretrained protein language models (pLMs) such as **ESM-2** (Lin et al., 2023).

---

## 2. Methodology, Anti-Leakage Controls, and Detector Suite

### 2.1 Frozen Stage-1 Corpus and Deduplicated Splits
Starting from `576,073` raw entries across the 10 benign allowlist organisms in `UniProtKB/Swiss-Prot` `2026_04`, Stage 1 applied four canonical cleaning filters and clustered sequences at **50% sequence identity / 80% coverage** via **MMseqs2** (Steinegger & Söding, 2017) to prevent homology leakage between splits. The resulting `56,535` clustered natural sequences were frozen (`splits/`) before any O3 detector training:

| Split File | Total Clustered | `filtered` (`50–499` aa) | `crop128` (`=128` aa) | Role |
| --- | ---: | ---: | ---: | --- |
| `data/processed/corpus.fasta` | 56,535 | — | — | Master frozen natural corpus |
| `data/processed/splits/train.fasta` | 45,461 | 45,360 | 39,662 | Detector fitting & development |
| `data/processed/splits/val.fasta` | 5,447 | 5,434 | 4,835 | Model selection, threshold & temperature calibration |
| `data/processed/splits/test.fasta` | 5,627 | 5,610 | 4,987 | **Locked final evaluation (unlocked once)** |

Synthetic training, validation, and test splits for Generator A (an autoregressive Transformer and an LSTM trained on `splits/train.fasta` without length-bias filtering) follow the same strict 70 / 15 / 15 split separation with zero sequence overlap across splits (`0` train overlap verified in all test harnesses).

### 2.2 Three Evaluation Regimes (`raw`, `filtered`, `crop128`)
Uncontrolled length mismatches allow trivial cheating:
1. **`raw` (all generated sequences):** Contains short stub sequences (`<50` aa) and maximum-length decoding caps (`==500` aa). A naive `Length-Only` classifier exploits this artifact (`AUROC = 0.555` pooled on `1k` validation).
2. **`filtered` (`50–499` aa, primary regime):** Removes `<50` aa stubs and `==500` aa hit-cap truncations, matching realistic full-length sequences while preserving natural sequence-length distributions (`Length-Only` reduces to `0.521` on locked test).
3. **`crop128` (strict length-invariant control):** Takes a deterministic `128`-aa window from every sequence of length `>=128`. By construction, **`Length-Only AUROC = 0.500`** identically across all splits, forcing every detector to rely strictly on sequence composition, motifs, or evolutionary plausibility.

### 2.3 Evaluation, Calibration, and Significance Harness (`src/eval_harness.py`)
All detectors share a unified multi-metric evaluation protocol matching Section 5 of the project proposal:
- **Discrimination:** Area Under ROC (`AUROC`) and Average Precision (`AUPRC`), reported with 1,000-replicate paired bootstrap 95% confidence intervals (`bootstrap_ci`).
- **Statistical Significance:** Two-sided paired permutation / bootstrap p-values (`compare_models_paired`, 1,000 resamples) comparing competing detectors on identical test sequences.
- **Operating Point Selection:** Decision thresholds calibrated on `val` at **5% False Positive Rate** (`find_threshold_at_fpr`, reporting `TPR@Val5%FPR` and realized empirical test `FPR`) to reflect practical biosecurity triage where false alarms are costly.
- **Probability Calibration:** Temperature scaling (`fit_temperature_scaling`, Guo et al., 2017) fitted exclusively on `val`, measuring Expected Calibration Error (`ECE`, 15 bins) and `Brier` score on locked `test`.

### 2.4 Six-Model Detector Ladder
We compare six progressively richer model families:
1. **`Length-Only` (Sanity Control):** 1-feature logistic regression on sequence length alone. Any honest sequence detector must decisively beat this baseline.
2. **`Real-Only kNN5` (Unsupervised Anomaly Detection):** 5-nearest-neighbor cosine distance in standardized 1-mer (`20`-D) amino-acid composition space, fitted exclusively on unlabeled real proteins. Tests whether synthetic proteins drift outside the natural empirical manifold.
3. **`LogReg 1+2-mer` (Linear Compositional Baseline):** L2-regularized logistic regression over normalized 1-mer (`20` features) + 2-mer dipeptide (`400` features) frequencies (`420`-D total).
4. **`1D-CNN (191K)` (Trained-from-Scratch Motif Detector):** Multi-scale 1D TextCNN (Kim, 2014) over learnable 24-token-to-64-channel amino-acid embeddings with parallel convolutions (`k = 3, 5, 7`), masked global average pooling (ignoring `<pad>` tokens), and binary classification head (`191K` parameters).
5. **`ESM-2 (8M) Linear` (Frozen pLM Representation Probe):** L2-regularized logistic regression on frozen `facebook/esm2_t6_8M_UR50D` (`320`-D) sequence representations (mean-pooled residue embeddings concatenated with standard deviation, yielding `640`-D representations).
6. **`ESM-2 (8M) MLP` (Primary SeqGuard Detector):** Compact regularized MLP (`StandardScaler + Linear(640 -> 128) -> LayerNorm -> GELU -> Dropout(0.3) -> Linear(128 -> 1)`, `82,433` trainable parameters) trained on the `640`-D frozen `ESM-2 (8M)` embeddings with early stopping on `val` AUROC and `val`-fitted temperature scaling.

---

## 3. Validation Development & `16k + 16k` Data-Scaling Ablation

### 3.1 Development Ladder (`1k` Regime) and the Anomaly Detection Failure Mode
On the initial `1k`-scale validation set (`filtered`, `pooled` Transformer + LSTM), simple compositional and from-scratch baselines clustered near a low ceiling:
- `LogReg 1+2-mer` reached `0.571` AUROC (`0.584` 1-mer only).
- `Real-Only kNN5` scored `0.552` overall — achieving `0.591` on `transformer` sequences but collapsing to **`0.436`** (worse than random) on `lstm` sequences, because LSTM generation hugs dense high-frequency real composition modes closer than real tail proteins do.
- `1D-CNN (191K)` improved modestly to `0.635 [0.593, 0.680]` (`p = 0.0290` vs. LogReg), showing limited generalization when learning evolutionary constraints from scratch.
- By contrast, transfer learning with `ESM-2 (8M)` broke cleanly past the ceiling: `0.938` (Mean `320`-D), `0.941` (`Linear`, `640`-D), and **`0.951 [0.934, 0.966]`** (`ESM-2 MLP`, `p = 0.0010`).

Even under `crop128` where `Length-Only = 0.500` identically, `ESM-2 MLP` retained `0.854 [0.821, 0.886]` (`raw`: `0.932 [0.910, 0.950]`), whereas `LogReg` (`0.584`) and `1D-CNN` (`0.578`) remained close to chance.

![Length-trap ablation and cross-generator validation preview](figures/fig7_length_trap_and_crossgen_val.png)

### 3.2 `16k + 16k` Data-Scaling Ablation
To determine whether the `1D-CNN` and `LogReg` ceilings reflected data scarcity or missing evolutionary priors, we generated `16,000` Transformer and `16,000` LSTM sequences (`seed=100`, `t=1.0`; `15,999/16,000` unique and `99.5%` EOS-terminated for Transformer; `16,000/16,000` unique and `94.0%` EOS-terminated for LSTM; strict fp32 cache equivalence `max_diff <= 3.81e-06`), split `70/15/15` alongside natural `splits/` (`filtered`: `n_train = 43,162`, `n_val = 9,242`; `crop128`: `n_train = 39,500`, `n_val = 8,392`). Both `1k`-trained and `16k`-trained models were compared directly on the identical `16k` validation set (`data/processed/o3/scale16k_val.json`):

| Regime | Model | `1k`-Trained Val AUROC | `16k`-Trained Val AUROC | Gain (`16k - 1k`) [95% CI] | *p*-value |
| --- | --- | ---: | ---: | --- | ---: |
| `filtered` | `LogReg 1+2-mer` | 0.576 | 0.619 | `+0.043 [+0.030, +0.054]` | `0.0010` |
| `filtered` | `1D-CNN (191K)` | 0.603 | 0.692 | `+0.089 [+0.076, +0.102]` | `0.0010` |
| `filtered` | `ESM-2 (8M) Linear` | 0.927 | 0.944 | `+0.017 [+0.014, +0.020]` | `0.0010` |
| `filtered` | `ESM-2 (8M) MLP` | 0.931 | **0.959** | `+0.028 [+0.024, +0.032]` | `0.0010` |
| `crop128` | `LogReg 1+2-mer` | 0.558 | 0.599 | `+0.041 [+0.029, +0.054]` | `0.0010` |
| `crop128` | `1D-CNN (191K)` | 0.578 | 0.627 | `+0.049 [+0.037, +0.063]` | `0.0010` |
| `crop128` | `ESM-2 (8M) Linear` | 0.842 | 0.865 | `+0.023 [+0.019, +0.027]` | `0.0010` |
| `crop128` | `ESM-2 (8M) MLP` | 0.836 | **0.874** | `+0.038 [+0.032, +0.044]` | `0.0010` |

Scaling training data 16-fold significantly improved every model (`p = 0.0010`), lifting the `1D-CNN` by `+0.089` on `filtered` (`0.603 -> 0.692`). Nevertheless, a massive representation gap persisted: **`ESM-2 MLP` outperformed the `16k`-trained `1D-CNN` by `+0.267` AUROC (`filtered`) and `+0.247` (`crop128`)** (`p = 0.0010`), demonstrating that evolutionary pretraining—not merely larger synthetic sample volume—drives reliable passive detection (`ESM-2 MLP` `16k` val: `Acc = 0.888`, `F1 = 0.888`, `ECE = 0.022`, `TPR@5%FPR = 0.752` on `filtered`; `Acc = 0.793`, `ECE = 0.014`, `TPR@5%FPR = 0.408` on `crop128`).

![1k vs 16k data-scaling ablation across baselines and ESM-2](figures/fig6_data_scaling_1k_vs_16k.png)

---

## 4. Locked Test-Set Results (`splits/test.fasta` Unlocked Once)

### 4.1 Block 1: Headline Detection Performance and Calibration (`test_blocks12.json`)
All six detectors from the `16k + 16k` suite were evaluated on the held-out locked test split (`filtered`: `n = 9,214` = `4,607` Real + `4,607` AI; `crop128`: `n = 8,456` = `4,228` Real + `4,228` AI) using frozen `val`-fitted thresholds and temperature scaling:

| Regime | Model | AUROC [95% CI] | Acc | F1 | ECE | Brier | TPR@Val5%FPR (Emp FPR) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `filtered` | `Length-Only` | `0.521 [0.510, 0.533]` | 0.510 | 0.506 | 0.005 | 0.250 | 0.047 (`0.044`) |
| `filtered` | `Real-Only kNN5` | `0.532 [0.521, 0.544]` | 0.517 | 0.597 | 0.211 | 0.308 | 0.060 (`0.044`) |
| `filtered` | `LogReg 1+2-mer` | `0.634 [0.623, 0.646]` | 0.602 | 0.593 | 0.026 | 0.237 | 0.129 (`0.049`) |
| `filtered` | `1D-CNN (191K)` | `0.685 [0.674, 0.696]` | 0.633 | 0.623 | 0.033 | 0.225 | 0.179 (`0.055`) |
| `filtered` | `ESM-2 (8M) Linear` | `0.938 [0.933, 0.942]` | 0.860 | 0.865 | 0.016 | 0.099 | 0.678 (`0.053`) |
| `filtered` | **`ESM-2 (8M) MLP`** | **`0.954 [0.950, 0.958]`** | **0.880** | **0.882** | **0.011** | **0.084** | **0.769** (`0.063`) |
| `crop128` | `Length-Only` | `0.500 [0.500, 0.500]` | 0.500 | 0.667 | 0.000 | 0.250 | 0.000 (`0.000`) |
| `crop128` | `Real-Only kNN5` | `0.532 [0.519, 0.543]` | 0.508 | 0.605 | 0.237 | 0.321 | 0.079 (`0.045`) |
| `crop128` | `LogReg 1+2-mer` | `0.607 [0.595, 0.619]` | 0.572 | 0.563 | 0.009 | 0.240 | 0.116 (`0.043`) |
| `crop128` | `1D-CNN (191K)` | `0.629 [0.617, 0.640]` | 0.590 | 0.606 | 0.021 | 0.238 | 0.120 (`0.044`) |
| `crop128` | `ESM-2 (8M) Linear` | `0.854 [0.846, 0.862]` | 0.770 | 0.786 | 0.011 | 0.154 | 0.388 (`0.059`) |
| `crop128` | **`ESM-2 (8M) MLP`** | **`0.864 [0.857, 0.871]`** | **0.780** | **0.794** | **0.010** | **0.148** | **0.401** (`0.058`) |

**Key findings from Block 1:**
- **Zero generalization decay:** `Test - Val AUROC` is `-0.005` on `filtered` (`0.959 -> 0.954`) and `-0.010` on `crop128` (`0.874 -> 0.864`), confirming the MMseqs2 50%-identity splits eliminated overfitting.
- **Highly significant margin:** On `filtered`, `ESM-2 (8M) MLP` beats `1D-CNN` by `+0.2695 [+0.2582, +0.2793]`, `LogReg` by `+0.3195`, and `ESM-2 Linear` by `+0.0165` (all paired `p = 0.0010`); on `crop128`, it beats `1D-CNN` by `+0.2355 [+0.2237, +0.2486]` (`p = 0.0010`).
- **Screening utility (`TPR@Val5%FPR`) & calibration:** At a strict 5% false-positive triage target, `ESM-2 MLP` catches **`76.9%`** of `filtered` synthetic sequences (`17.9%` for `1D-CNN`, `12.9%` for `LogReg`) while achieving low probability error (`ECE = 0.011`, `Brier = 0.084`).

![Locked test model ladder across filtered and crop128 regimes](figures/fig1_model_ladder_test.png)
![ROC, Precision-Recall, and score distributions on locked test set](figures/fig2_roc_pr_and_scores.png)
![Reliability calibration curves and confusion matrices at Val 5% FPR threshold](figures/fig3_calibration_and_cm.png)

---

### 4.2 Block 2: Evasion and Robustness Curves (`src/o3_perturb.py`)
In synthesis-screening evasion scenarios, adversaries alter AI-generated sequences without destroying biological function. Using `n = 1,000` Real + `1,000` AI `filtered` test sequences (clean baseline: `LogReg = 0.630`, `1D-CNN = 0.688`, `ESM-2 MLP = 0.955 [0.946, 0.962]`, `TPR@5% = 0.774`, mean length `276` aa), we evaluate three post-generation perturbations (`mutate_random`, evolutionarily conservative `mutate_blosum62` from Henikoff & Henikoff 1992, and C-terminal `truncate_sequence`) under two diagnostic protocols:
- **Adversarial Evasion (AI perturbed, Real clean):** Models an adversary trying to disguise an AI protein.
- **Symmetric Degradation Control (both Real and AI perturbed equally):** Isolates genuine loss of signal from distribution-shift artifacts (where scrambling only AI makes it look *even less natural*).

| Perturbation | Level (Mean ID / Len) | Adversarial AUROC (`LR / CNN / ESM`) | Adv `ESM TPR@5%` | Symmetric AUROC (`LR / CNN / ESM`) |
| --- | --- | --- | ---: | --- |
| Clean baseline | `0%` (`100%`, `276 aa`) | `0.630 / 0.688 / 0.955` | `0.774` | `0.630 / 0.688 / 0.955` |
| `random` | `5%` (`95.0%` id) | `0.581 / 0.664 / 0.955` | `0.761` | `0.624 / 0.668 / 0.934` |
| `random` | `10%` | `0.523 / 0.641 / 0.956` | `0.771` | `0.626 / 0.662 / 0.908` |
| `random` | `20%` (`80.1%` id) | `0.427 / 0.588 / 0.954` | `0.736` | `0.610 / 0.633 / 0.835` |
| `random` | `30%` | `0.306 / 0.533 / 0.951` | `0.719` | `0.587 / 0.585 / 0.710` |
| `random` | `50%` (`50.2%` id) | `0.158 / 0.429 / 0.938` | `0.627` | `0.561 / 0.544 / 0.506 [0.478, 0.532]` |
| `blosum62` | `5%` | `0.601 / 0.676 / 0.957` | `0.766` | `0.627 / 0.682 / 0.948` |
| `blosum62` | `10%` | `0.575 / 0.663 / 0.955` | `0.770` | `0.623 / 0.678 / 0.936` |
| `blosum62` | `20%` | `0.517 / 0.626 / 0.959` | `0.777` | `0.610 / 0.648 / 0.911` |
| `blosum62` | `30%` | `0.447 / 0.605 / 0.956` | `0.763` | `0.587 / 0.638 / 0.878` |
| `blosum62` | `50%` | `0.357 / 0.539 / 0.951` | `0.711` | `0.576 / 0.598 / 0.787` |
| `trunc_c` | `90%` (`249 aa`) | `0.632 / 0.693 / 0.953` | `0.748` | `0.626 / 0.676 / 0.943` |
| `trunc_c` | `75%` (`207 aa`) | `0.637 / 0.706 / 0.950` | `0.718` | `0.614 / 0.666 / 0.925` |
| `trunc_c` | `50%` (`138 aa`) | `0.662 / 0.716 / 0.933` | `0.615` | `0.601 / 0.637 / 0.849` |
| `trunc_c` | `25%` (`69 aa`) | `0.705 / 0.689 / 0.913` | `0.414` | `0.570 / 0.575 / 0.717` |

**Interpretation of Block 2:**
1. **`LogReg` and `1D-CNN` invert under adversarial noise:** Because `LogReg` relies on background dipeptide frequencies, `30–50%` random substitutions invert `LogReg` to `0.306 -> 0.158` (scoring mutated AI sequences as *more natural* than real sequences). `ESM-2 MLP`, instead, flags high-randomness mutations even in adversarial mode (`0.938` AUROC at `50%` random mutation) because destroying local biophysical coherence looks abnormal to a pLM.
2. **Symmetric check separates real robustness from scramble artifacts:** When both Real and AI proteins receive `50%` random mutations, `ESM-2 MLP` drops to chance (`0.506 [0.478, 0.532]`), confirming that `50%` random noise destroys native evolutionary signal in both classes. Conversely, under **biophysically plausible `50%` BLOSUM62 substitutions**, symmetric `ESM-2 MLP` retains **`0.787` AUROC** (and adversarial maintains **`0.951`**, `TPR@5% = 0.711`), showing that AI sequences still carry detectable non-native statistical signatures under conservative homology drift.
3. **Truncation limits:** Keeping `>=75%` sequence length leaves `ESM-2 MLP` nearly intact (`0.950` Adv / `0.925` Sym), whereas trimming down to `25%` (`69` aa) cuts `TPR@5%FPR` from `0.774` to `0.414` (`Sym = 0.717`), matching our earlier `crop128` finding that detection degrades when long-range fold context is removed.

![Adversarial and symmetric evasion curves across random, BLOSUM62, and truncation](figures/fig4_evasion_curves.png)
![ESM-2 MLP TPR at 5% FPR under adversarial and symmetric perturbations](figures/fig5_evasion_tpr_at_5fpr.png)

---

### 4.3 Block 3: Bidirectional Cross-Generator Generalization (`A <-> B`)
A critical deployment requirement is whether a detector trained on autoregressive **Generator A** (Person 1: Transformer + LSTM) generalizes zero-shot to a completely different generative paradigm such as **Generator B** (Person 2: Discrete Diffusion, `genB_base_10k.fasta`, commit `b532b72` on `generator-b-and-memorisation-audit`, `models/diffusion_seed0/last.pt` ep 30, `10,000` unique sequences, `9,985` `filtered`, `0` overlap with real splits), and reciprocally whether a diffusion-trained detector transfers back to Generator A (`test_block3_crossgen.json`).

**Table 1: Locked Cross-Family Generalization (`Autoregressive Generator A <-> Diffusion Generator B`, `filtered`):**

| Train Generator -> Locked Test Generator | `n_test` | `LogReg 1+2-mer` | `1D-CNN (191K)` | `ESM-2 Linear` | **`ESM-2 MLP` [95% CI]** | MLP Acc / ECE / TPR@5% |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `Gen A (16k) -> Gen A (test)` | 9,214 | 0.634 | 0.685 | 0.938 | **0.954** `[0.950, 0.958]` | `0.880 / 0.011 / 0.769` |
| `Gen A (16k) -> Gen B (Diffusion)` | 2,998 | 0.557 | 0.696 | 0.974 | **0.978** `[0.973, 0.982]` | `0.914 / 0.033 / 0.871` |
| `Gen B (Diffusion) -> Gen B (test)` | 2,998 | 0.758 | 0.848 | 0.991 | **0.993** `[0.991, 0.994]` | `0.960 / 0.010 / 0.963` |
| `Gen B (Diffusion) -> Gen A (test)` | 9,214 | 0.519 | 0.608 | 0.894 | **0.896** `[0.889, 0.902]` | `0.730 / 0.210 / 0.499` |

Per-architecture `B -> A` zero-shot breakdown (`filtered`): `B -> Transformer` (`n=4,748`: `LogReg 0.524`, `1D-CNN 0.650`, `ESM-2 Lin 0.912`, **`ESM-2 MLP 0.920 [0.912, 0.927]`**, `TPR@5% = 0.589`, `ECE = 0.166`) vs. `B -> LSTM` (`n=4,466`: `LogReg 0.521`, `1D-CNN 0.556`, `ESM-2 Lin 0.870`, **`ESM-2 MLP 0.867 [0.856, 0.877]`**, `TPR@5% = 0.403`, `ECE = 0.254`). On all cross-family evaluations (`A -> B`, `B -> B`, `B -> A`), `ESM-2 MLP` beats both `1D-CNN` and `LogReg` by `+0.1450` to `+0.4202` AUROC (`p = 0.0010`).

**Table 2: Within-A Locked-Test Cross-Architecture Transfer (`Transformer <-> LSTM`, Unseen `16k` Test Sets, `filtered`):**

| Train Arch -> Locked Test Arch | `n_test` | `LogReg 1+2-mer` | `1D-CNN (191K)` | `ESM-2 Linear` | **`ESM-2 MLP` [95% CI]** | MLP TPR@5% |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `Transformer -> Transformer` | 4,748 | 0.587 | 0.643 | 0.908 | **0.939** `[0.933, 0.945]` | 0.700 |
| `Transformer -> LSTM` | 4,466 | 0.487 | 0.497 | 0.843 | **0.872** `[0.862, 0.881]` | 0.443 |
| `LSTM -> Transformer` | 4,748 | 0.506 | 0.470 | 0.873 | **0.886** `[0.877, 0.894]` | 0.501 |
| `LSTM -> LSTM` | 4,466 | 0.643 | 0.640 | 0.897 | **0.903** `[0.894, 0.912]` | 0.545 |

**Key findings from Block 3:**
1. **Family-agnostic zero-shot detection (`A -> B = 0.978` AUROC):** Without seeing a single diffusion sequence during training, `ESM-2 MLP` detects Baseline Diffusion B at **`0.978 [0.973, 0.982]`** (`TPR@Val5%FPR = 87.1%`, `ECE = 0.033`), whereas `LogReg 1+2-mer` drops to `0.557` (`5.9%` TPR).
2. **Directional asymmetry & calibration shift (`A -> B = 0.978 / ECE 0.033` vs. `B -> A = 0.896 / ECE 0.210`):** Baseline Diffusion B leaves stronger distributional artifacts (`B -> B = 0.993`; `1D-CNN = 0.848`; `LogReg = 0.758`), consistent with Person 2's `21.1%` malformed-canvas caveat (`2,114/10,000` raw canvases with `no_eos`, `residue_after_eos`, or `pad_before_eos`). Training on the **harder** autoregressive generator (`A`) teaches a sharper natural-protein boundary that transfers cleanly zero-shot (`ECE = 0.033`); training solely on the **easier** diffusion generator (`B`) retains strong discrimination on A (`0.896`) but suffers severe probability miscalibration (`ECE = 0.210`, `Acc = 0.730`, `TPR@5% = 0.499`) against harder autoregressive outputs (`LSTM = 0.867`).
3. **Within-A compositional failure:** Both `LogReg` (`0.487–0.506`) and `1D-CNN` (`0.470–0.497`) fail completely at zero-shot `Transformer <-> LSTM` transfer, while `ESM-2 MLP` retains **`0.872–0.886`** (`p = 0.0010`).

![Bidirectional cross-generator generalization heatmaps (A <-> B and Transformer <-> LSTM)](figures/fig8_crossgen_heatmap.png)

---

### 4.4 Block 4: Checkpoint Overfitting (`best` vs. `last`) and Decoding Temperature Shift (`t=1.0 -> 1.3`)
Detectors trained solely on samples from a generator's validation-loss minimum (`best.pt`, `t=1.0`) may overfit to decoding artifacts. Using fresh Generator A samples (`0` train overlap verified, `filtered`, `test_block4_shifts.json`), we tested whether the Block 1 detectors generalize under two generator shifts:
1. **Checkpoint Overfitting (`last_t1.0`, `n=3,902` vs. `best_t1.0`, `n=3,850`):** Further training epochs sharpen synthetic likelihood distributions closer to natural sequences.
2. **Temperature Shift (`best_t1.3`, `n=3,898`):** Raising sampling temperature injects entropy, pushing generated sequences away from degenerate modes and degrading composition-matching heuristics.

| Slice (`filtered`, `pooled`) | `LogReg 1+2-mer` (`delta`, *p*) | `1D-CNN (191K)` (`delta`, *p*) | `ESM-2 Linear` (`delta`, *p*) | `ESM-2 MLP` (`delta`, *p*, Acc / ECE / TPR@5%) |
| --- | --- | --- | --- | --- |
| `best_t1.0` (`n=3,850`) | `0.629` | `0.665` | `0.935` | **`0.952`** (`0.878 / 0.015 / 0.750`) |
| `last_t1.0` (`n=3,902`) | `0.528 (-0.101, 0.0010)` | `0.581 (-0.083, 0.0010)` | `0.901 (-0.034, 0.0010)` | **`0.922`** (`-0.030, 0.0010`, `0.829 / — / 0.621`) |
| `best_t1.3` (`n=3,898`) | `0.413 (-0.217, 0.0010)` | `0.578 (-0.086, 0.0010)` | `0.928 (-0.007, 0.2168)` | **`0.937`** (`-0.015, 0.0020`, `0.856 / — / 0.657`) |

Per-architecture breakdown for **`ESM-2 (8M) MLP`**:
- **`transformer`:** `0.962` (`best_t1.0`, `n=1,988`) -> `0.946` (`last_t1.0`, `-0.016, p=0.0070`, `n=1,978`) | `0.943` (`best_t1.3`, `-0.019, p=0.0030`, `n=1,960`).
- **`lstm`:** `0.944` (`best_t1.0`, `n=1,862`) -> `0.900` (`last_t1.0`, `-0.044, p=0.0010`, `n=1,924`) | `0.933` (`best_t1.3`, `-0.011, p=0.1518`, `n=1,938`).

While `LogReg` collapses under temperature shift (`0.629 -> 0.413`, inverting below random) and `last.pt` (`0.629 -> 0.528`), **`ESM-2 MLP` preserves >`0.92` AUROC across both distribution shifts**, proving that checkpoint convergence does not trivialize passive pLM detection.

![Checkpoint overfitting and temperature shift stress tests](figures/fig9_block4_shifts.png)

---

## 5. Limitations, Live Demo, and H3 Handoff Manifest

### 5.1 Scientific & Practical Limitations
1. **Short-sequence ceiling (`crop128` and `25%` truncation):** Removing global length and C-terminal context drops `ESM-2 MLP` `TPR@Val5%FPR` from `0.769` (`filtered`) to `0.401` (`crop128`) and `0.414` (`25%` truncated, `69` aa). Passive detection requires sufficient sequence context (`>=128` aa) to achieve strong true-positive rates at low false-alarm budgets.
2. **Unsupervised anomaly detection insufficiency:** Simple distance-based kNN density in composition space failed (`0.532` AUROC on test; `0.436` on LSTM val) because modern neural generators match global amino-acid frequencies closely; discriminative pLM representations are necessary.
3. **Benign-domain scope & Generator B caveats:** Detectors were evaluated strictly on the 10-organism non-pathogenic corpus; generalization to unseen taxonomic clades or membrane proteins must always respect homology and organism allowlists. Additionally, Person 2's `genB_base_10k.json` records `21.1%` malformed raw sampler verdicts (`2,114/10,000`) and mixed `seed 0` vs `seeds 1–9` commit implementations, which helps explain why `B -> B` is `0.993` and why `B`-only training miscalibrates on harder `A` (`ECE = 0.210`).
4. **Compute & future headroom:** `facebook/esm2_t6_8M_UR50D` (`8M` params) already exceeded `0.95` on `A -> A` (`0.954`) and `0.97` on `A -> B` (`0.978`); larger ESM-2 backbones (`35M`/`650M`) and a follow-up stress test on fine-tuned Diffusion B (`--gen-b-finetuned` in `src/11c_o3_crossgen.py`) remain straightforward extensions if future diffusion checkpoints close the gap further.

### 5.2 Live Interactive Demo (`src/o3_demo.py`)
A self-contained live detector CLI and Colab showcase notebook (`src/o3_demo_colab.ipynb`) are ready for project presentation:
```bash
# Built-in curated showcase (real Swiss-Prot vs Transformer/LSTM vs adversarial BLOSUM62/random/truncation)
python src/o3_demo.py --showcase

# Score any custom FASTA or single sequence with live permutation tests
python src/o3_demo.py --seq "MKTLLLTLVVVTIVCLDLGY..." --perturb blosum62 --level 0.20 --json
python src/o3_demo.py --fasta my_sequences.fasta --mode filtered
```

### 5.3 H3 Handoff Manifest to Person 1 (Stage 3 Integration)
All Objective O3 deliverables in `Seq-Guard` are verified and ready for shared slide synthesis, final report assembly, and Stage 3 cross-team integration:

| Category | Repository Artifact | Purpose / Status |
| --- | --- | --- |
| **Evaluation & Perturbation Core** | `src/eval_harness.py`, `src/o3_perturb.py` | Shared bootstrap CIs, paired p-values, Val 5%-FPR calibration, temperature scaling, Random/BLOSUM62/Truncation |
| **Training & Evaluation Runners** | `src/10b_o3_scale16k.py`, `src/11_o3_evaluate.py`, `src/11b_o3_block4_shifts.py`, `src/11c_o3_crossgen.py` | `16k+16k` scaling, Locked Blocks 1 & 2, Bidirectional Block 3 (`A <-> B` & `Trans <-> LSTM`), Block 4 shifts |
| **Colab Notebooks** | `src/o3_scale16k_colab.ipynb`, `src/o3_eval_colab.ipynb`, `src/o3_block4_colab.ipynb`, `src/o3_crossgen_colab.ipynb`, `src/o3_demo_colab.ipynb` | One-click GPU/CPU reproducibility for team & grading verification |
| **Bundled Probe & Live Demo** | `src/o3_demo.py`, `models/o3/esm2_mlp_pooled_filtered_scale16k_seed0.pt` | Interactive sequence scoring & live evasion stress-testing (`~332 KB`, Git LFS bundled — zero Drive needed) |
| **Locked JSON Metrics** | `data/processed/o3/scale16k_val.json`, `test_blocks12.json`, `test_block3_crossgen.json`, `test_block4_shifts.json` | Complete machine-readable records for every table |
| **Publication Figures (300 DPI)** | `notes/figures/fig1_*.png` through `fig9_*.png` (`src/12_o3_figures.py`) | Complete 9-figure suite ready for slides & report |
| **Detailed Decision Log** | `notes/o3_baselines.md` | Complete audit trail, design justifications, and significance rationale |

---

## 6. Objective O3 References

1. **Lin et al. (2023).** *Evolutionary-scale prediction of atomic-level protein structure with a language model (ESM-2).* **Science** (`facebook/esm2_t6_8M_UR50D`).
2. **Watson et al. (2023).** *De novo design of protein structure and function with RFdiffusion.* **Nature**.
3. **Jumper et al. (2021).** *Highly accurate protein structure prediction with AlphaFold.* **Nature**.
4. **Henikoff & Henikoff (1992).** *Amino acid substitution matrices from protein blocks (BLOSUM62).* **PNAS** (implemented in `src/o3_perturb.py`).
5. **Guo et al. (2017).** *On calibration of modern neural networks (Temperature Scaling).* **ICML** (implemented in `src/eval_harness.py`).
6. **Kim (2014).** *Convolutional neural networks for sentence classification (TextCNN architecture).* **EMNLP**.
7. **Steinegger & Söding (2017).** *MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets.* **Nature Biotechnology**.
8. **UniProt Consortium.** *UniProtKB/Swiss-Prot*, release `2026_04` (`04-Nov-2026`).
9. **Li et al. (2024).** *The WMDP benchmark: Measuring and reducing malicious use with unlearning.* **ICML**.
10. **Shokri et al. (2017).** *Membership inference attacks against machine learning models.* **IEEE Symposium on Security and Privacy (S&P)**.
11. **Carlini et al. (2023).** *Extracting training data from diffusion models.* **USENIX Security**.
12. **SynthIDBio (Nature, 2026).** Active generative protein watermarking *(contrasted against SeqGuard O3's passive non-cooperative provenance detection scope)*.
