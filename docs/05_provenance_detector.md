# 05. Provenance detector (O3)

*Owner: Person 3.* Given a protein sequence and no cooperation from the model
that may have written it, decide whether it is natural or generated — and measure
how that decision holds up under calibration, perturbation and a change of
generator.

## Summary

- **A frozen protein language model is what makes passive detection work.** An
  82K-parameter MLP on frozen ESM-2 (8M) embeddings reaches **0.954 AUROC
  [0.950, 0.958]** on the locked test split and catches **76.9%** of generated
  sequences at a 5% false-positive budget. Nothing trained from scratch comes
  close.
- **Scale does not substitute for evolutionary pretraining.** Training on 16×
  more generated data lifted the from-scratch 1D-CNN by +0.089 AUROC and it still
  trails ESM-2 MLP by **+0.267**.
- **Detection transfers across generator families zero-shot.** Trained only on
  autoregressive generator A, the detector scores **0.978 [0.973, 0.982]** on
  diffusion generator B, at 87.1% TPR@5%FPR, having never seen a diffusion
  sequence.
- **The transfer is asymmetric.** B → A holds discrimination (0.896) but
  miscalibrates badly (ECE 0.210 against A → B's 0.033). Training on the harder
  generator teaches the sharper boundary.
- **Compositional detectors invert under adversarial perturbation.** At 50%
  random substitution, LogReg falls to 0.158 — scoring mutated generated
  sequences as *more* natural than real ones — while ESM-2 MLP holds 0.938.
- **Length must be controlled or it does the work for you.** A length-only
  classifier gets 0.555 on unfiltered samples. The `crop128` regime pins it to
  0.500 by construction, and ESM-2 MLP still reaches 0.864 there.

## Method

### Splits and anti-leakage

Detectors are fitted on the frozen stage-1 corpus from
[01_dataset_and_baseline.md](01_dataset_and_baseline.md), clustered at 50%
identity / 80% coverage so homology cannot leak between splits. The test split
was **unlocked once**, after every design decision was fixed on validation.

| split | total clustered | `filtered` (50–499 aa) | `crop128` (=128 aa) | role |
|---|---:|---:|---:|---|
| `corpus.fasta` | 56,535 | — | — | master frozen natural corpus |
| `splits/train.fasta` | 45,461 | 45,360 | 39,662 | detector fitting and development |
| `splits/val.fasta` | 5,447 | 5,434 | 4,835 | model selection, thresholds, temperature |
| `splits/test.fasta` | 5,627 | 5,610 | 4,987 | **locked final evaluation** |

Generated splits follow the same 70/15/15 separation with zero sequence overlap,
verified in every harness.

### Three length regimes

Uncontrolled length mismatch lets a detector cheat:

1. **`raw`** — all generated sequences, including sub-50-aa stubs and
   decoding-cap hits at exactly 500. A length-only classifier exploits this and
   reaches **0.555** pooled on validation.
2. **`filtered`** (50–499 aa, **the primary regime**) — drops stubs and
   cap-truncations while preserving the natural length distribution. Length-only
   falls to **0.521** on locked test.
3. **`crop128`** (strict length-invariant control) — a deterministic 128-aa
   window from every sequence of length ≥128, so **length-only AUROC is 0.500 by
   construction** and every detector must work from composition, motifs or
   evolutionary plausibility alone.

### Evaluation harness

All detectors share one protocol in [`../src/eval_harness.py`](../src/eval_harness.py):

- **Discrimination:** AUROC and AUPRC with 1,000-replicate paired bootstrap 95%
  confidence intervals.
- **Significance:** two-sided paired permutation/bootstrap *p*-values over
  identical test sequences, so two detectors are compared on the same items
  rather than on two independent samples.
- **Operating point:** thresholds fitted on **validation** at 5% FPR, reporting
  TPR at that threshold plus the realised empirical test FPR. Screening is the
  use case, so a low-false-alarm operating point matters more than accuracy.
- **Calibration:** temperature scaling (Guo et al., 2017) fitted **only** on
  validation, with Expected Calibration Error (15 bins) and Brier score on locked
  test.

Reported TPR figures use the `at_val_fpr5` convention — recall at the
validation-fitted threshold — throughout.

### The six-model ladder

| # | model | what it tests |
|---|---|---|
| 1 | **Length-Only** | sanity control: 1-feature logistic regression on length. Any honest detector must beat it decisively |
| 2 | **Real-Only kNN5** | unsupervised anomaly detection: 5-NN cosine distance in standardised 20-D 1-mer space, fitted on unlabelled real proteins only. Do generated sequences fall outside the natural manifold? |
| 3 | **LogReg 1+2-mer** | linear compositional baseline: L2 logistic regression over 1-mer (20) + dipeptide (400) frequencies, 420-D |
| 4 | **1D-CNN (191K)** | from-scratch motif detector: multi-scale TextCNN (k = 3, 5, 7) over learnable 24→64 embeddings, masked global average pooling, binary head |
| 5 | **ESM-2 (8M) Linear** | frozen pLM probe: L2 logistic regression on 640-D representations (mean-pooled residue embeddings ‖ standard deviation) |
| 6 | **ESM-2 (8M) MLP** | **the primary detector**: `StandardScaler → Linear(640→128) → LayerNorm → GELU → Dropout(0.3) → Linear(128→1)`, 82,433 trainable parameters, early stopping on validation AUROC, validation-fitted temperature scaling |

Models 5 and 6 use `facebook/esm2_t6_8M_UR50D` **frozen** — no backbone
fine-tuning, so the result is a statement about the representation.

### Evaluation blocks

The locked test run is split into four blocks: **1** headline performance and
calibration, **2** evasion and robustness curves, **3** bidirectional
cross-generator transfer, **4** checkpoint and temperature shift.

## Results

### Data scaling: 16× more data does not close the representation gap

16,000 Transformer and 16,000 LSTM sequences (seed 100, *t*=1.0; 15,999/16,000
unique and 99.5% EOS-terminated for the Transformer, 16,000/16,000 unique and
94.0% for the LSTM), split 70/15/15 and compared against the 1k-trained models on
the identical validation set:

| regime | model | 1k-trained | 16k-trained | gain [95% CI] | *p* |
|---|---|---:|---:|---|---:|
| `filtered` | LogReg 1+2-mer | 0.576 | 0.619 | +0.043 [+0.030, +0.054] | 0.0010 |
| `filtered` | 1D-CNN (191K) | 0.603 | 0.692 | +0.089 [+0.076, +0.102] | 0.0010 |
| `filtered` | ESM-2 Linear | 0.927 | 0.944 | +0.017 [+0.014, +0.020] | 0.0010 |
| `filtered` | **ESM-2 MLP** | 0.931 | **0.959** | +0.028 [+0.024, +0.032] | 0.0010 |
| `crop128` | LogReg 1+2-mer | 0.558 | 0.599 | +0.041 [+0.029, +0.054] | 0.0010 |
| `crop128` | 1D-CNN (191K) | 0.578 | 0.627 | +0.049 [+0.037, +0.063] | 0.0010 |
| `crop128` | ESM-2 Linear | 0.842 | 0.865 | +0.023 [+0.019, +0.027] | 0.0010 |
| `crop128` | **ESM-2 MLP** | 0.836 | **0.874** | +0.038 [+0.032, +0.044] | 0.0010 |

Every model improved significantly, and the gap survived: **ESM-2 MLP beats the
16k-trained 1D-CNN by +0.267 AUROC on `filtered` and +0.247 on `crop128`**
(*p* = 0.0010). The ceiling the from-scratch models hit was a missing
evolutionary prior, not data scarcity.

![1k vs 16k data-scaling ablation](figures/fig6_data_scaling_1k_vs_16k.png)

A development-stage failure worth recording: **Real-Only kNN5 scored 0.591 on
Transformer sequences but 0.436 — worse than random — on LSTM sequences**,
because LSTM generation hugs dense high-frequency composition modes more closely
than real tail proteins do. Density in composition space is not a usable
detection signal against modern generators.

### Block 1: headline performance and calibration

Locked test, validation-fitted thresholds and temperature (`filtered`: n = 9,214
= 4,607 real + 4,607 generated; `crop128`: n = 8,456):

| regime | model | AUROC [95% CI] | Acc | F1 | ECE | Brier | TPR@Val5%FPR (emp. FPR) |
|---|---|---|---:|---:|---:|---:|---|
| `filtered` | Length-Only | 0.521 [0.510, 0.533] | 0.510 | 0.506 | 0.005 | 0.250 | 0.047 (0.044) |
| `filtered` | Real-Only kNN5 | 0.532 [0.521, 0.544] | 0.517 | 0.597 | 0.211 | 0.308 | 0.060 (0.044) |
| `filtered` | LogReg 1+2-mer | 0.634 [0.623, 0.646] | 0.602 | 0.593 | 0.026 | 0.237 | 0.129 (0.049) |
| `filtered` | 1D-CNN (191K) | 0.685 [0.674, 0.696] | 0.633 | 0.623 | 0.033 | 0.225 | 0.179 (0.055) |
| `filtered` | ESM-2 Linear | 0.938 [0.933, 0.942] | 0.860 | 0.865 | 0.016 | 0.099 | 0.678 (0.053) |
| `filtered` | **ESM-2 MLP** | **0.954 [0.950, 0.958]** | **0.880** | **0.882** | **0.011** | **0.084** | **0.769** (0.063) |
| `crop128` | Length-Only | 0.500 [0.500, 0.500] | 0.500 | 0.667 | 0.000 | 0.250 | 0.000 (0.000) |
| `crop128` | Real-Only kNN5 | 0.532 [0.519, 0.543] | 0.508 | 0.605 | 0.237 | 0.321 | 0.079 (0.045) |
| `crop128` | LogReg 1+2-mer | 0.607 [0.595, 0.619] | 0.572 | 0.563 | 0.009 | 0.240 | 0.116 (0.043) |
| `crop128` | 1D-CNN (191K) | 0.629 [0.617, 0.640] | 0.590 | 0.606 | 0.021 | 0.238 | 0.120 (0.044) |
| `crop128` | ESM-2 Linear | 0.854 [0.846, 0.862] | 0.770 | 0.786 | 0.011 | 0.154 | 0.388 (0.059) |
| `crop128` | **ESM-2 MLP** | **0.864 [0.857, 0.871]** | **0.780** | **0.794** | **0.010** | **0.148** | **0.401** (0.058) |

- **No generalisation decay.** Test − validation AUROC is −0.005 on `filtered`
  (0.959 → 0.954) and −0.010 on `crop128` (0.874 → 0.864), which is what the
  50%-identity clustering was for.
- **The margins are significant.** On `filtered`, ESM-2 MLP beats the 1D-CNN by
  +0.2695 [+0.2582, +0.2793], LogReg by +0.3195 and ESM-2 Linear by +0.0165, all
  at paired *p* = 0.0010; on `crop128` it beats the 1D-CNN by +0.2355.
- **Calibration is usable.** ECE 0.011 and Brier 0.084 mean the output
  probability can be read as a probability, not merely ranked.

![Locked test model ladder](figures/fig1_model_ladder_test.png)
![ROC, precision-recall and score distributions](figures/fig2_roc_pr_and_scores.png)
![Reliability curves and confusion matrices at the 5% FPR threshold](figures/fig3_calibration_and_cm.png)

### Block 2: evasion and robustness

Someone wanting to pass a generated sequence off as natural will perturb it.
1,000 real + 1,000 generated `filtered` test sequences (clean baseline: LogReg
0.630, 1D-CNN 0.688, ESM-2 MLP 0.955 [0.946, 0.962] at 0.774 TPR@5%, mean length
276 aa), under three perturbations and **two protocols**:

- **Adversarial** — only the generated sequences are perturbed.
- **Symmetric** — real and generated are perturbed equally, which separates a
  genuine loss of signal from the artifact where scrambling only one class makes
  it look *even less* natural.

| perturbation | level (mean id / len) | adversarial AUROC (LR / CNN / ESM) | adv. ESM TPR@5% | symmetric AUROC (LR / CNN / ESM) |
|---|---|---|---:|---|
| clean baseline | 0% (100%, 276 aa) | 0.630 / 0.688 / 0.955 | 0.774 | 0.630 / 0.688 / 0.955 |
| `random` | 5% (95.0% id) | 0.581 / 0.664 / 0.955 | 0.761 | 0.624 / 0.668 / 0.934 |
| `random` | 10% | 0.523 / 0.641 / 0.956 | 0.771 | 0.626 / 0.662 / 0.908 |
| `random` | 20% (80.1% id) | 0.427 / 0.588 / 0.954 | 0.736 | 0.610 / 0.633 / 0.835 |
| `random` | 30% | 0.306 / 0.533 / 0.951 | 0.719 | 0.587 / 0.585 / 0.710 |
| `random` | 50% (50.2% id) | **0.158** / 0.429 / **0.938** | 0.627 | 0.561 / 0.544 / 0.506 [0.478, 0.532] |
| `blosum62` | 5% | 0.601 / 0.676 / 0.957 | 0.766 | 0.627 / 0.682 / 0.948 |
| `blosum62` | 10% | 0.575 / 0.663 / 0.955 | 0.770 | 0.623 / 0.678 / 0.936 |
| `blosum62` | 20% | 0.517 / 0.626 / 0.959 | 0.777 | 0.610 / 0.648 / 0.911 |
| `blosum62` | 30% | 0.447 / 0.605 / 0.956 | 0.763 | 0.587 / 0.638 / 0.878 |
| `blosum62` | 50% | 0.357 / 0.539 / **0.951** | 0.711 | 0.576 / 0.598 / **0.787** |
| `trunc_c` | 90% (249 aa) | 0.632 / 0.693 / 0.953 | 0.748 | 0.626 / 0.676 / 0.943 |
| `trunc_c` | 75% (207 aa) | 0.637 / 0.706 / 0.950 | 0.718 | 0.614 / 0.666 / 0.925 |
| `trunc_c` | 50% (138 aa) | 0.662 / 0.716 / 0.933 | 0.615 | 0.601 / 0.637 / 0.849 |
| `trunc_c` | 25% (69 aa) | 0.705 / 0.689 / 0.913 | 0.414 | 0.570 / 0.575 / 0.717 |

1. **LogReg and the 1D-CNN invert.** Because LogReg reads background dipeptide
   frequencies, 30–50% random substitution drives it to 0.306 and then 0.158 — it
   now scores mutated generated sequences as *more* natural than real proteins.
   ESM-2 MLP holds 0.938 at the same level, because destroying local biophysical
   coherence is itself abnormal to a pLM.
2. **The symmetric control earns its place.** With both classes mutated 50% at
   random, ESM-2 MLP drops to chance (0.506 [0.478, 0.532]) — confirming that
   level of noise destroys native signal in *both* classes, so the adversarial
   0.938 is partly the detector noticing damage. Under **biophysically plausible
   50% BLOSUM62 substitution** it retains **0.787 symmetric / 0.951 adversarial**,
   which is the honest robustness claim: generated sequences carry detectable
   non-native signatures that survive conservative homology drift.
3. **Truncation has a floor.** Keeping ≥75% of length leaves the detector nearly
   intact (0.950 adversarial / 0.925 symmetric); trimming to 25% (69 aa) cuts
   TPR@5%FPR from 0.774 to 0.414 — the same context dependence `crop128` shows.

![Adversarial and symmetric evasion curves](figures/fig4_evasion_curves.png)
![TPR at 5% FPR under perturbation](figures/fig5_evasion_tpr_at_5fpr.png)

### Block 3: cross-generator transfer, both directions

The deployment question is whether a detector trained on autoregressive
generator A generalises to an architecturally unrelated generator. Generator B's
handoff set (`genB_base_10k.fasta`, 10,000 unique sequences, 9,985 `filtered`,
zero overlap with the real splits) supplies the test.

| train → locked test | n | LogReg | 1D-CNN | ESM-2 Linear | **ESM-2 MLP [95% CI]** | MLP Acc / ECE / TPR@5% |
|---|---:|---:|---:|---:|---|---|
| Gen A (16k) → Gen A | 9,214 | 0.634 | 0.685 | 0.938 | **0.954** [0.950, 0.958] | 0.880 / 0.011 / 0.769 |
| **Gen A (16k) → Gen B** | 2,998 | 0.557 | 0.696 | 0.974 | **0.978** [0.973, 0.982] | 0.914 / 0.033 / **0.871** |
| Gen B → Gen B | 2,998 | 0.758 | 0.848 | 0.991 | **0.993** [0.991, 0.994] | 0.960 / 0.010 / 0.963 |
| Gen B → Gen A | 9,214 | 0.519 | 0.608 | 0.894 | **0.896** [0.889, 0.902] | 0.730 / **0.210** / 0.499 |

Within generator A, across its two architectures:

| train arch → locked test arch | n | LogReg | 1D-CNN | ESM-2 Linear | **ESM-2 MLP [95% CI]** | MLP TPR@5% |
|---|---:|---:|---:|---:|---|---:|
| Transformer → Transformer | 4,748 | 0.587 | 0.643 | 0.908 | **0.939** [0.933, 0.945] | 0.700 |
| Transformer → LSTM | 4,466 | 0.487 | 0.497 | 0.843 | **0.872** [0.862, 0.881] | 0.443 |
| LSTM → Transformer | 4,748 | 0.506 | 0.470 | 0.873 | **0.886** [0.877, 0.894] | 0.501 |
| LSTM → LSTM | 4,466 | 0.643 | 0.640 | 0.897 | **0.903** [0.894, 0.912] | 0.545 |

1. **Family-agnostic zero-shot detection.** Without a single diffusion sequence
   in training, ESM-2 MLP detects generator B at 0.978 and 87.1% TPR@5%FPR, where
   LogReg manages 0.557 and 5.9% TPR.
2. **The asymmetry is the interesting part.** B leaves stronger distributional
   artifacts (B → B = 0.993, and even LogReg reaches 0.758 on it), consistent
   with generator B's 21.1% malformed-canvas rate. Training on the **harder**
   autoregressive generator teaches a sharper natural-protein boundary that
   transfers cleanly (ECE 0.033); training on the **easier** diffusion generator
   keeps discrimination on A (0.896) but miscalibrates badly (ECE 0.210,
   TPR@5% 0.499). Per-architecture, B → Transformer is 0.920 [0.912, 0.927] at
   ECE 0.166 and B → LSTM is 0.867 [0.856, 0.877] at ECE 0.254.
3. **Compositional models fail at transfer entirely.** LogReg (0.487–0.506) and
   the 1D-CNN (0.470–0.497) are at or below chance on zero-shot Transformer ↔
   LSTM transfer, where ESM-2 MLP retains 0.872–0.886 (*p* = 0.0010).

![Cross-generator generalisation heatmaps](figures/fig8_crossgen_heatmap.png)

### Block 4: checkpoint and temperature shift

A detector trained only on samples from a generator's validation-loss minimum at
*t*=1.0 may be reading decoding artifacts rather than provenance. Fresh generator
A samples, zero train overlap:

| slice (`filtered`, pooled) | LogReg (Δ, *p*) | 1D-CNN (Δ, *p*) | ESM-2 Linear (Δ, *p*) | **ESM-2 MLP** (Δ, *p*, Acc / TPR@5%) |
|---|---|---|---|---|
| `best_t1.0` (n=3,850) | 0.629 | 0.665 | 0.935 | **0.952** (0.878 / 0.750) |
| `last_t1.0` (n=3,902) | 0.528 (−0.101, 0.0010) | 0.581 (−0.083, 0.0010) | 0.901 (−0.034, 0.0010) | **0.922** (−0.030, 0.0010, 0.829 / 0.621) |
| `best_t1.3` (n=3,898) | **0.413** (−0.217, 0.0010) | 0.578 (−0.086, 0.0010) | 0.928 (−0.007, 0.2168) | **0.937** (−0.015, 0.0020, 0.856 / 0.657) |

Per-architecture for ESM-2 MLP: the Transformer goes 0.962 → 0.946 (`last_t1.0`,
*p* = 0.0070) and 0.943 (`best_t1.3`, *p* = 0.0030); the LSTM goes 0.944 → 0.900
(*p* = 0.0010) and 0.933 (*p* = 0.1518, not significant).

LogReg collapses under temperature shift (0.629 → 0.413, inverting below chance)
and degrades on the overfitted checkpoint (→ 0.528), while **ESM-2 MLP holds
above 0.92 across both shifts**. Note that the generator checkpoint that leaks
most membership information in
[04_memorisation_audit.md](04_memorisation_audit.md) — `last.pt` — is also the
one hardest to detect, because further training moves generated likelihoods
closer to natural ones.

![Checkpoint overfitting and temperature shift](figures/fig9_block4_shifts.png)

## Limitations

- **Short sequences are the hard case.** Removing global length and C-terminal
  context drops TPR@Val5%FPR from 0.769 (`filtered`) to 0.401 (`crop128`) and
  0.414 (25% truncation, 69 aa). Passive detection needs roughly ≥128 aa of
  context for a strong true-positive rate at a low false-alarm budget.
- **Unsupervised anomaly detection does not work here.** kNN density in
  composition space reached 0.532 on test and 0.436 on LSTM validation — below
  chance. Modern generators match global amino-acid frequencies closely;
  discriminative pLM representations are necessary.
- **Scope is the 10-organism benign corpus.** Generalisation to unseen taxonomic
  clades or to membrane proteins is untested, and any extension must respect the
  same homology and organism scoping.
- **Generator B's own artifacts inflate B → B.** Its handoff set records 21.1%
  malformed raw sampler verdicts (2,114/10,000) and mixes the seed-0 and
  seeds-1–9 commit implementations, which is part of why B → B reaches 0.993 and
  why B-only training miscalibrates on A.
- **One backbone size, one seed per cell.** `esm2_t6_8M_UR50D` (8M parameters) is
  the smallest ESM-2; 35M and 650M backbones are untested, as is a stress test
  against a fine-tuned diffusion checkpoint (`--gen-b-finetuned` exists in
  `11c_o3_crossgen.py` for exactly that).
- **The backbone is frozen, so these are representation results.** Fine-tuning
  ESM-2 end-to-end was not attempted and would change the parameter accounting.

## Reproduce

```bash
# baselines on validation
python src/08_o3_baselines.py
python src/08b_o3_anomaly.py

# the 1k development suite
python src/09_o3_train_detector.py --run-suite --ckpt-root models/o3 \
    --out-json data/processed/o3/cnn_val.json
python src/10_o3_esm_probe.py --run-suite --ckpt-root models/o3 \
    --out-json data/processed/o3/esm2_val.json

# 16k generated sequences, then the data-scaling ablation
python src/o3_fast_generate.py --arch both --out-dir <dir>    # --plan-only to cost it
python src/10b_o3_scale16k.py --out-json data/processed/o3/scale16k_val.json

# locked test, one block per command
python src/11_o3_evaluate.py       --out-json data/processed/o3/test_blocks12.json
python src/11c_o3_crossgen.py      --gen-b-baseline <fasta> \
    --out-json data/processed/o3/test_block3_crossgen.json
python src/11b_o3_block4_shifts.py --out-json data/processed/o3/test_block4_shifts.json

# all nine figures
python src/12_o3_figures.py
```

`10b`, `11`, `11b`, `11c` and `o3_demo` each support a no-GPU `--dry-run` or
`--self-test`.

The live detector runs from the repo with no external storage, using the bundled
332 KB probe:

```bash
git lfs pull --include="models/o3/esm2_mlp_pooled_filtered_scale16k_seed0.pt"

python src/o3_demo.py --showcase
python src/o3_demo.py --seq "MKTLLLTLVVVTIVCLDLGY..." --perturb blosum62 --level 0.20 --json
python src/o3_demo.py --fasta my_sequences.fasta --mode filtered --limit 20
python src/o3_demo.py --interactive
```

## Files

| file | what it is |
|---|---|
| [`../src/eval_harness.py`](../src/eval_harness.py) | shared metrics: bootstrap CIs, paired *p*-values, 5%-FPR thresholds, temperature scaling |
| [`../src/o3_data.py`](../src/o3_data.py) | split loading and the `raw` / `filtered` / `crop128` regimes |
| [`../src/o3_models.py`](../src/o3_models.py) | the detector architectures |
| [`../src/o3_perturb.py`](../src/o3_perturb.py) | random, BLOSUM62 and truncation perturbations |
| [`../src/o3_fast_generate.py`](../src/o3_fast_generate.py) | bulk generation of the 16k suites |
| [`../src/08_o3_baselines.py`](../src/08_o3_baselines.py) | k-mer LogReg and Length-Only baselines |
| [`../src/08b_o3_anomaly.py`](../src/08b_o3_anomaly.py) | real-only kNN5 anomaly detection |
| [`../src/09_o3_train_detector.py`](../src/09_o3_train_detector.py) | trains the 1D-CNN motif detector |
| [`../src/10_o3_esm_probe.py`](../src/10_o3_esm_probe.py) | trains the frozen ESM-2 linear and MLP probes |
| [`../src/10b_o3_scale16k.py`](../src/10b_o3_scale16k.py) | the 16k + 16k data-scaling ablation |
| [`../src/11_o3_evaluate.py`](../src/11_o3_evaluate.py) | locked test blocks 1 and 2 |
| [`../src/11b_o3_block4_shifts.py`](../src/11b_o3_block4_shifts.py) | block 4, checkpoint and temperature shift |
| [`../src/11c_o3_crossgen.py`](../src/11c_o3_crossgen.py) | block 3, bidirectional cross-generator transfer |
| [`../src/12_o3_figures.py`](../src/12_o3_figures.py) | renders figures 1–9 at 300 DPI |
| [`../src/o3_demo.py`](../src/o3_demo.py) | live detector CLI |
| `src/o3_*_colab.ipynb` | GPU drivers for training, scaling, evaluation, blocks 3–4 and the demo |
| `data/processed/o3/scale16k_val.json` | the data-scaling ablation record |
| `data/processed/o3/test_blocks12.json` | blocks 1 and 2 |
| `data/processed/o3/test_block3_crossgen.json` | block 3 |
| `data/processed/o3/test_block4_shifts.json` | block 4 |
| `models/o3/esm2_mlp_pooled_filtered_scale16k_seed0.pt` | the bundled primary probe (~332 KB, Git LFS) |
| `figures/fig1`–`fig9` | the figure suite |

## References

1. **Lin et al. (2023).** *Evolutionary-scale prediction of atomic-level protein
   structure with a language model (ESM-2).* Science. —
   `facebook/esm2_t6_8M_UR50D`, the frozen backbone of models 5 and 6.
2. **Guo et al. (2017).** *On calibration of modern neural networks.* ICML. —
   temperature scaling, in `eval_harness.py`.
3. **Henikoff & Henikoff (1992).** *Amino acid substitution matrices from protein
   blocks.* PNAS. — BLOSUM62, in `o3_perturb.py`.
4. **Kim (2014).** *Convolutional neural networks for sentence classification.*
   EMNLP. — the TextCNN architecture behind the 1D-CNN.
5. **Steinegger & Söding (2017).** *MMseqs2 enables sensitive protein sequence
   searching for the analysis of massive data sets.* Nature Biotechnology. — the
   50%-identity clustering that makes the splits leakage-free.
6. **UniProt Consortium.** *UniProtKB/Swiss-Prot*, release 2026_04 (04-Nov-2026).
7. **Carlini et al. (2023).** *Extracting training data from diffusion models.*
   USENIX Security. — the low-FPR reading shared with
   [04_memorisation_audit.md](04_memorisation_audit.md).
8. **Shokri et al. (2017).** *Membership inference attacks against machine
   learning models.* IEEE S&P.
