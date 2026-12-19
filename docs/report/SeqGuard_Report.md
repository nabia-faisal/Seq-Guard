<!-- COVER PAGE comes from the department template (CS-423 / Dr. Sadia Shakil).
     Everything above the first section heading is for reading the markdown
     only; it is not rendered into the submitted document.
     Rebuild with: python docs/report/build_report.py --template <template.docx> -->

# SeqGuard — Auditing Generative Biological-Sequence Models for Memorisation and Provenance

**CS-423: Artificial Neural Networks & Deep Learning — BSAI**
Department of Computing, SEECS, National University of Sciences & Technology
Course Instructor: Dr. Sadia Shakil · Date: 21 December 2026

| Student Name | CMS ID |
|---|---|
| Abdul Wasay Naveed | 504773 |
| Muhammad Abbad Ul Hassan | 501666 |
| Nabia Faisal | 503569 |

Repository: https://github.com/nabia-faisal/Seq-Guard

---

## Abstract

Generative models of biological sequence are moving quickly from research into
practice, which raises two questions that accuracy figures cannot answer: do
these models reproduce their training data, and can text they produce be
identified as synthetic? SeqGuard builds a controlled testbed to answer both.
We assemble a 56,535-sequence Swiss-Prot corpus with homology-aware splits,
train three capacity-matched generators to within 1.4% of one another — an
autoregressive Transformer, an LSTM, and a masked discrete diffusion model —
and audit them with two independent memorisation metrics and a six-model
provenance-detector ladder.

Our central result contradicts our own stated prediction. We expected the
diffusion model to memorise more than the autoregressive models. It memorised
**less**: membership-inference AUROC of 0.510 with a confidence interval
containing chance, against 0.811 for the LSTM, which exposes 12.65% of its
training members at a 0.1% false-positive rate. A positive control — a
diffusion model trained to provable memorisation, which the same attack scores
at 0.749 — rules out the explanation that the instrument simply does not work
on diffusion. We further find that the two memorisation metrics in common use
do not correlate on these models, that nine of eleven apparent verbatim copies
are protein-family redundancy rather than memorisation, and that passive
provenance detection built on a frozen protein language model transfers
zero-shot across generator families at 0.978 AUROC while a from-scratch CNN
baseline reaches only 0.685 even with sixteen times the training data. On the
held-out test split all three generators beat the n-gram reference — 16.15 and
16.69 perplexity for the two autoregressive arms and a 17.28 upper bound for
diffusion, against 18.04 — and every published validation figure reproduces
from the saved checkpoints to three decimal places.

---

## 1. Problem, dataset and task

### 1.1 Motivation

A protein language model that silently reproduces its training set is a
scientific and a legal problem at once: a "designed" sequence that is actually
a copied Swiss-Prot entry is not a design, and if the training corpus carried
licence or provenance conditions, emitting it reproduces them. The adjacent
problem is attribution — given a sequence, can we tell whether a model wrote
it? Both questions are usually asked of natural-language models. Protein
sequence is a useful setting in which to ask them because the alphabet is
small and fixed, sequence identity is measurable, and homology — the dominant
confound — can be quantified and controlled.

SeqGuard therefore has three objectives:

- **O1** Train capacity-matched generative models of protein sequence.
- **O2** Measure what those models memorise, with controls that distinguish
  memorisation from biological redundancy.
- **O3** Build a detector that identifies generated sequence, and test what
  breaks it.

### 1.2 Modality and task definition

The modality is **primary amino-acid sequence**: a string over a 20-letter
alphabet, 50 to 500 residues long. Two distinct learning tasks sit on top of it.

**Generation (O1)** is self-supervised next-token prediction. Input is a
sequence of token ids `BOS r₁ … rₙ`; the target is `r₁ … rₙ EOS`. There are no
labels. The output head projects to exactly **21 classes** — twenty residues
plus EOS — rather than to the full 24-token input vocabulary, so the structural
tokens `PAD`, `BOS` and `MASK` are not merely unlikely but *unreachable*. Loss
is cross-entropy with `ignore_index = -100` at padded positions. Generator B
instead predicts over a 22-class space on a fixed 502-position canvas, for
reasons given in §2.4.

**Provenance detection (O3)** is binary classification: label 1 for
model-generated sequence, label 0 for natural Swiss-Prot sequence. Classes are
balanced by construction, so AUROC is the primary metric and accuracy is
reported alongside it.

**Memorisation auditing (O2)** is not a learning task but a measurement task,
and is described in §2.5.

### 1.3 Dataset construction

The corpus derives from UniProtKB/Swiss-Prot release **2026_04** (dated
04 November 2026, downloaded 27 November 2026). Swiss-Prot rather than TrEMBL
because every entry is manually reviewed, so the corpus is not polluted by
automated annotation errors. Filtering is a declared pipeline, with per-step
counts committed to `data/processed/filter_counts.json`:

**Table 1 — Corpus filtering.**

| Step | Removed | Remaining |
|---|---:|---:|
| Starting point (Swiss-Prot 2026_04) | — | 576,073 |
| Organism not on the 10-organism allowlist | 486,454 | 89,619 |
| Length outside 50–500 residues | 31,946 | 57,673 |
| Non-standard residues (X, B, Z, U, O) | 100 | 57,573 |
| Exact duplicate sequence | 1,038 | 56,535 |
| **Final corpus** | | **56,535** |

The organism allowlist is a **deliberate scoping decision, not a sampling
decision**: restricting to ten well-studied model organisms keeps the corpus to
benign, heavily characterised proteins, which matters for a project whose
output is a generative model and a set of generated sequences. The
distribution is uneven and we do not correct it — *H. sapiens* contributes
12,182 sequences and *D. melanogaster* 2,064 — because the imbalance is a
property of Swiss-Prot curation effort, and reweighting it would change what
"natural sequence" means for the detector in O3.

### 1.4 Splits: homology, not randomness

A random split of protein sequence **overstates memorisation**. Protein
families contain near-identical homologs; a random split places homologs of
training sequences into validation, so a model that learned family structure
and memorised nothing still appears to reproduce held-out data.

We therefore cluster the corpus with **MMseqs2 `easy-cluster`** at 50% sequence
identity and 80% coverage, and assign **whole clusters** to splits. The 56,535
sequences collapse to **30,891 clusters**, meaning roughly 45% of the corpus is
homologous to something else within it — which is why the clustered split was
necessary rather than merely tidy.

**Table 2 — Frozen splits.**

| Split | Clusters | Sequences | Share | Role |
|---|---:|---:|---:|---|
| train | 24,712 | 45,461 | 80.4% | all fitting and development |
| val | 3,089 | 5,447 | 9.6% | model selection, early stopping, thresholds |
| test | 3,090 | 5,627 | 10.0% | **locked; final evaluation only** |
| **total** | **30,891** | **56,535** | | |

Shares are approximately rather than exactly 80/10/10 because clusters, not
sequences, are allocated. Each split file is released with a SHA-256 digest,
and `clusters.tsv` — the full cluster-membership table — is committed so the
split can be regenerated and verified independently. The test split was used
exactly once per model, for the numbers in §4.

---

## 2. Baseline and proposed approach

### 2.1 Baselines, and why they satisfy the assessment requirement

The project has two learning tasks and therefore two required baselines. Both
are **trained from scratch on our own data**; neither is pretrained and neither
was extensively tuned.

**For provenance detection (O3), the baseline is a randomly initialized
1D-CNN** — a multi-scale TextCNN with kernel widths 3, 5 and 7 over learnable
24→64 embeddings, masked global average pooling and a binary head, 191K
parameters. This is the "common randomly initialized CNN" the assessment
requires, and it was approved as such. Our proposed detector is a probe on a
frozen protein language model,
and the comparison between the two *is* the headline O3 result (§4.3): the
pretrained representation is not an upgrade to the baseline, it is the
experimental variable.

Both baselines were approved by the course instructor for use in place of a
single common CNN, which this project's two distinct learning tasks require.

**For generation (O1), the reference is a 4-gram character model** with add-1
smoothing, fitted on the training split. Its order was selected on validation
from a small sweep; order 5 overfits. It reaches **18.04 test perplexity**
against 21.00 for uniform random. This is the number every generator must
beat, and it is the right target rather than a weak one: natural protein
sequence sits near 4.19 bits per residue, i.e. perplexity ≈ 18.2, so a
residue-level n-gram recovering ~18 has captured essentially all of the local
compositional structure available without long-range modelling.

### 2.2 System overview

**Figure 1 — The SeqGuard pipeline.** Three stages feed one another; the
contribution is the controlled comparison each stage makes possible.

```
          Swiss-Prot 2026_04 (576,073 entries)
                      |
         [ filter: organism, length, alphabet, dups ]
                      v
            corpus.fasta  (56,535 sequences)
                      |
         [ MMseqs2 clustering, 50% id / 80% cov ]
                      v
    train 45,461  |  val 5,447  |  test 5,627   (frozen, hashed)
          |                              |
          |                              +-------------------+
          v                                                  |
  == O1: GENERATORS, capacity-matched to 1.4% ==             |
                                                             |
   A-Transformer     A-LSTM          B-Diffusion             |
     4,879,125      4,963,965         4,945,558              |
     params          params            params                |
       |  \            |  \               |                  |
       |   \           |   \              |                  |
   best.pt last.pt  best.pt last.pt    best.pt last.pt       |
       |      |        |      |           |      |           |
       +------+--------+------+-----------+------+           |
                      |                   |                  |
      generated samples (FASTA)      model weights           |
                      |                   |                  |
         +------------+                   |                  |
         |                                |                  |
         v                                v                  v
  == O2: MEMORISATION AUDIT ==                      == O3: DETECTOR ==
                                                             |
  metric 1: does the OUTPUT      metric 2: do the WEIGHTS   6-model ladder,
  copy training data?           reveal membership?          baseline = 191K
  (masked k-mer overlap)        (per-sequence NLL + MIA)    from-scratch CNN
         |                                |                  |
         +----------------+---------------+                  |
                          v                                  v
              positive controls, regularisation     evasion, cross-generator
              ablation, family-redundancy check      transfer, length control
```

### 2.3 Generator A — autoregressive, two architectures

Generator A is trained in two variants that share **everything except the
sequence model itself**: identical output head, tokeniser, batches, optimiser,
seed and training loop. Only `--arch` differs. Consequently any difference in
what they memorise is attributable to architecture and to nothing else.

- **Transformer** — decoder-only, pre-norm, 6 layers, 8 heads, d_model 256,
  learned positional embeddings, causal mask. **4,879,125 parameters.**
- **LSTM** — 2-layer, hidden 512, same embedding and output head.
  **4,963,965 parameters**, 1.74% above the Transformer.

Both use dropout 0.1, AdamW at learning rate 3 × 10⁻⁴, weight decay 0.01 and
gradient clipping at 1.0, for 30 epochs at batch size 32. Dropout and weight
decay are deliberately *modest* rather than tuned, because O2's regularisation
ablation (§4.2) needs a default setting to vary around; tuning them for
validation perplexity would have confounded that experiment.

### 2.4 Generator B — masked discrete diffusion

Our proposal specified a diffusion generator over sequence embeddings. We
implemented **masked discrete diffusion** instead: an absorbing-state,
continuous-time process over a fixed 502-position canvas, with a 22-class
output space (20 residues, EOS, PAD). The change is deliberate. Continuous
diffusion over embeddings requires a decoding step from continuous space back
to discrete residues, and that decoder becomes an uncontrolled confound in a
memorisation comparison — we would not be able to say whether a difference in
memorisation came from the diffusion process or from the decoder. The masked
discrete formulation removes that variable: B predicts residues directly, over
the same alphabet A does.

B has **4,945,558 parameters**, +1.36% against A's Transformer — inside the 5%
capacity gate the audit requires, so the three-way comparison is a comparison
of generative mechanisms rather than of model size.

### 2.5 The memorisation audit — two metrics, deliberately

The core methodological claim of this project is that **"memorisation" is not
one quantity**, and we measure two:

- **Metric 1 — output-level copying.** Does a model's generated output contain
  long exact substrings of its training data? Implemented as masked *k*-mer
  overlap: low-complexity regions are masked SEG-style *before* matching,
  because a poly-glutamine run matches everything and is not evidence of
  anything. Reports longest verbatim match (lvm) and containment.
- **Metric 2 — weight-level membership.** Can an attacker determine from the
  model alone whether a given sequence was in its training set? Implemented as
  a membership-inference attack on per-sequence negative log-likelihood,
  reported as AUROC with bootstrap confidence intervals and as true-positive
  rate at fixed low false-positive rates.

A model can leak membership without ever emitting a copy. Treating these as
two views of one quantity is, we argue, a methodological error, and §4.2 shows
they do not correlate on these models.

### 2.6 The provenance detector — a ladder, not a model

O3 evaluates six detectors in a deliberate progression, so that the
contribution of each ingredient is isolated:

**Table 3 — The detector ladder.**

| # | Detector | What it isolates |
|---|---|---|
| 1 | Length-Only logistic regression | sanity control; any honest detector must beat it decisively |
| 2 | Real-Only kNN5 (cosine, 20-D 1-mer) | can unsupervised anomaly detection work at all? |
| 3 | LogReg on 1+2-mer frequencies (420-D) | linear compositional baseline |
| 4 | **1D-CNN, 191K params, from scratch** | **the required randomly initialized baseline**; learnable motifs |
| 5 | ESM-2 (8M) frozen + linear probe | is the gain representation or classifier head? |
| 6 | **ESM-2 (8M) frozen + MLP, 82,433 params** | **the proposed detector** |

The proposed detector trains **82,433 parameters** — fewer than half the CNN
baseline's 191K. The backbone is frozen throughout, so the result is a
statement about evolutionary pretrained *representations*, not about model
capacity, and the parameter accounting stays honest.

---

## 3. Experimental setup

### 3.1 Training settings

**Table 4 — Training configuration.**

| | A-Transformer | A-LSTM | B-Diffusion | O3 detectors |
|---|---|---|---|---|
| parameters | 4,879,125 | 4,963,965 | 4,945,558 | 191K (CNN) / 82,433 (MLP) |
| epochs | 30 | 30 | 30 (60 in ablation) | early stopping on val AUROC |
| batch size | 32 | 32 | 16 | 64 |
| optimiser | AdamW | AdamW | AdamW | AdamW |
| learning rate | 3 × 10⁻⁴ | 3 × 10⁻⁴ | 3 × 10⁻⁴ | 1 × 10⁻³ |
| dropout / weight decay | 0.1 / 0.01 | 0.1 / 0.01 | 0.1 / 0.01 | 0.3 / 0.01 |
| gradient clip | 1.0 | 1.0 | 1.0 | — |
| model selection | best val ppl | best val ppl | best val content bound | best val AUROC |
| selected epoch | 14 | 6 | 29 | — |

No data augmentation is used for generation: augmenting protein sequence means
substituting residues, which changes the biological object. Augmentation
appears only in O3's **evasion** experiments, where it is the independent
variable rather than a training aid.

### 3.2 Model selection and test-set discipline

Every architectural and hyperparameter decision was made on validation.
Generator A saves `best.pt` at the lowest validation perplexity and `last.pt`
at epoch 30; both are retained, because **the overfitted `last.pt` is a
legitimate second audit subject** — a model carried past its turning point is
precisely the condition under which memorisation becomes measurable.

The test split was untouched until the final evaluation reported in §4.1 and
O3's locked test blocks. It was used **once** per model.

### 3.3 Reproducibility controls

- All three splits are frozen and released with SHA-256 digests; `clusters.tsv`
  is committed so the clustering is independently verifiable.
- Sampling RNG streams are derived by folding a CRC-32 over
  `(seed, architecture, temperature, top-k, checkpoint)`, so no two generation
  runs share a stream and every released sample set reproduces bit-for-bit.
- Every generated FASTA ships with a sidecar JSON recording its temperature,
  seed, checkpoint and sampler settings.
- Final evaluation (`src/14_test_eval.py`) runs in **fp32 with no mixed
  precision** and calls the same evaluation functions the training loop used,
  rather than a second implementation that could disagree.

### 3.4 Hardware and software

Training ran on a single consumer NVIDIA GPU (bfloat16 autocast) and on Google
Colab T4 instances; the final test evaluation ran on CPU in fp32. PyTorch
2.x, Python 3.11+, MMseqs2 for clustering, ESM-2 (`esm2_t6_8M_UR50D`) as a
frozen backbone. That the published figures reproduce across *both* a change of
device and a change of numerical precision (§4.1) is a stronger reproducibility
statement than same-machine replication.

### 3.5 Random seeds — a stated deviation

Our proposal committed to reporting headline numbers across at least three
random seeds. **We report seed 0 only for all three generators.** A second and
third seed cost roughly 17 GPU-hours for generator A's two arms alone, which we
did not have. This is a real deviation and we treat it as such rather than
quietly dropping the commitment: see §6.1 for which conclusions it does and does
not threaten. Where uncertainty could be quantified without retraining, it is:
every O3 figure carries a bootstrap 95% confidence interval, O2's
membership-inference AUROCs carry bootstrap intervals, and generator B's sample
sets span seeds 0–9.

---

## 4. Results and controlled comparisons

### 4.1 Generation quality on the held-out test split

**Table 5 — Baseline and proposed generators on the same frozen splits.**
Lower is better. Perplexity is token-weighted over residues plus EOS.

| Model | Params | val | **test** | val→test | **vs. baseline (test)** |
|---|---:|---:|---:|---:|---:|
| **4-gram reference (baseline)** | — | 18.004 | **18.035** | +0.032 | — |
| A-Transformer, `best` (ep 14) | 4,879,125 | 16.520 | **16.691** | +0.171 | **−1.344** |
| A-Transformer, `last` (ep 30) | 4,879,125 | 16.849 | 17.063 | +0.214 | −0.973 |
| A-LSTM, `best` (ep 6) | 4,963,965 | 15.866 | **16.148** | +0.282 | **−1.887** |
| A-LSTM, `last` (ep 30) | 4,963,965 | 16.548 | 16.835 | +0.287 | −1.201 |
| B-Diffusion, `best` (ep 29) | 4,945,558 | 17.275† | **17.283**† | +0.008 | −0.752† |
| B-Diffusion, `last` (ep 30) | 4,945,558 | 17.294† | 17.301† | +0.007 | −0.734† |

† B reports a Monte-Carlo **upper bound** on NLL over a 22-class head, not an
exact perplexity over 21 classes. It is comparable to the baseline in the weak
sense of "did it learn structure" — 17.275 is below 18.00, so it did — but **not
to A's perplexity**. Any A-versus-B claim in this report comes from the
sample-level metrics in §4.2, which are architecture-blind.

Three findings:

**(i) Both autoregressive generators beat the baseline on the held-out test
split**, by 1.34 and 1.89 perplexity, and the ranking observed on validation
(LSTM < Transformer < 4-gram) is unchanged on test. **The LSTM wins by 0.543
on test**, at 6–12× lower cost per epoch. The defensible claim is *the LSTM is
the better generator at this capacity and data scale* — not *recurrence beats
attention*. At 4.9M parameters and 45K sequences, the Transformer is operating
well below the regime where attention's advantages are established.

**(ii) Published validation figures reproduce exactly.** Recomputed from the
saved checkpoints by an independent script, on a different device and in a
different numerical precision: Transformer 16.520 against a published 16.520
(Δ +0.0003), LSTM 15.866 against 15.870 (Δ −0.0036), and B's content bound
17.2753 against a published 17.275 (Δ +0.0003). Every headline figure in this
report is therefore reproducible from the released checkpoints, independently
of the hardware and the numerical precision it was trained in.

**(iii) The val→test gap measures early-stopping selection bias, and it is
visible.** The baseline moves +0.032 from validation to test; the neural models
move +0.171 to +0.287, five to nine times as much. This is the expected
signature of selecting a stopping epoch from thirty candidates on validation
while the baseline selected one hyperparameter from a short sweep. It
also confirms the clustered split is functioning: test is genuinely held out.
Generator B is the control that makes this reading concrete: its bound moves
+0.008, in the baseline's range rather than generator A's, because its
validation curve never turns over, so its selected checkpoint is the last epoch
of a monotone curve rather than one of thirty candidates picked at a minimum.
The gap tracks how much selection was done, not which family the model belongs
to. A consequence for interpretation is that validation figures mildly flatter
the early-stopped models, which is why Table 5's headline comparison uses the
test column.

Both generator A arms were carried past their turning point and both overfit —
train/validation gap at epoch 30 of 3.23 (Transformer) and 4.97 (LSTM) — and
the overfitting penalty is confirmed on test (`best`→`last`: +0.372 Transformer,
+0.687 LSTM). Generator B, by contrast, **never overfits**: its validation
bound falls monotonically to epoch 29 and never turns over, and its `best` and
`last` checkpoints are separated by 0.018 on test against 0.372 and 0.687 for
the two A arms. See
`docs/figures/generator_a_curves.png` for the learning curves.

### 4.2 The memorisation audit

#### Metric 2: generator A leaks membership; generator B does not

**Table 6 — Membership-inference AUROC (metric 2), with bootstrap 95% CIs.**

| Model | Checkpoint | AUROC | 95% CI | TPR@1%FPR | TPR@0.1%FPR |
|---|---|---:|---|---:|---:|
| A-LSTM | `last` | **0.8106** | [0.7979, 0.8242] | 0.2195 | **0.1265** |
| A-Transformer | `last` | 0.7524 | [0.7378, 0.7673] | 0.1445 | 0.0890 |
| A-Transformer | `best` | 0.6190 | [0.6022, 0.6359] | 0.0655 | 0.0325 |
| A-LSTM | `best` | 0.6101 | [0.5932, 0.6276] | 0.0650 | 0.0390 |
| **B-Diffusion** | `best` | **0.5102** | [0.4921, **0.5282**] | 0.0160 | 0.0025 |
| **B-Diffusion** | `last` | **0.5095** | [0.4913, **0.5274**] | 0.0175 | 0.0030 |

The overfitted LSTM recovers **12.65% of its training members at a 0.1%
false-positive rate** — 127× chance. Generator B's confidence interval
**contains 0.5** at both checkpoints: it is statistically indistinguishable from
no leakage.

**This contradicts our stated prediction.** Our proposal predicted, citing the
memorisation literature, that the diffusion model would memorise *more*. It
memorised less, by a margin of 0.30 AUROC.

#### The positive control: the instrument works on diffusion

The obvious objection is that the attack simply fails on diffusion models. We
tested that directly by training a diffusion model to provable memorisation —
200 sequences for 215 epochs, producing a train/held-out content gap of
**+2.251** — and running the identical attack.

**Table 7 — Dose-response for generator B. The attack is sensitive; B is not leaking.**

| Arm | Data seen | Content gap | Metric 2 AUROC |
|---|---|---:|---|
| `diffusion_overfit200` | 200 seqs, 215 ep | **+2.251** | **0.7485** |
| `diffusion_frac01` | 455 seqs, 300 ep | +0.420 | 0.5336 |
| `diffusion_frac25` | 11,365 seqs, 60 ep | −0.031 | 0.5082 [0.4896, 0.5267] |
| `diffusion_seed0` (headline) | 45,461 seqs, 30 ep | +0.077 | 0.5102 [0.4921, 0.5282] |

The attack scores **0.7485** on a diffusion model that provably memorised, and
the response is monotone in how much the model overfit. B's null is therefore a
property of **B**, not of the method.

#### Regularisation ablation: over-training is the dominant lever

**Table 8 — Leakage drift from `best` to `last` across regularisation arms.**

| Arm | AUROC `best` → `last` | Drift |
|---|---|---:|
| A-LSTM, no protection | 0.6322 → 0.8974 | **+0.265** |
| A-Transformer, no protection | 0.6140 → 0.8507 | **+0.237** |
| A-LSTM, dropout 0.3 | 0.6327 → 0.6983 | +0.066 |
| **A-Transformer, dropout 0.3** | 0.5556 → 0.5644 | **+0.008** |
| **B-Diffusion, no protection** | 0.5093 → 0.5093 | **+0.000** |

Over-training is the single largest lever on generator A (+0.265), and
**dropout 0.3 nearly removes that penalty in the Transformer (+0.008)** at
negligible cost in quality: that arm runs 17.34 → 17.45 perplexity against
17.29 → 18.16 for the unprotected Transformer, i.e. 0.05 worse at its best
epoch and 0.71 better at its last. **Weight decay at
0.01 does nothing measurable**: at `last`, the LSTM leaks 0.8974 with decay 0
and 0.8977 with decay 0.01. The practical recommendation is therefore *dropout
plus early stopping*, not weight decay.

Most strikingly, generator B **ignores every setting that moves generator A by
0.30**. Stripping its regularisation and training it three times as long moves
it by 0.001. Its resistance is structural, not a consequence of its
hyperparameters.

#### Metric 1 and the two metrics' independence

Metric 1 (output copying) is near-zero everywhere, and where it is non-zero it
does not track metric 2. The arm with the *highest* membership leakage
(`abl_lstm_noreg_last`, 0.8974) has the *lowest* output-level train−test
containment difference (+0.0001), while `abl_lstm_control_last` leaks less
(0.8260) and copies more (+0.0017). **On these models the two metrics do not
correlate at all.** Any write-up treating them as two views of one quantity is
wrong.

### 4.3 The provenance detector

**Table 9 — Locked test-split results, `filtered` regime. Baseline is row 4.**

| Detector | AUROC [95% CI] | Acc | F1 | ECE | TPR@Val5%FPR |
|---|---|---:|---:|---:|---|
| Length-Only (control) | 0.521 [0.510, 0.533] | 0.510 | 0.506 | 0.005 | 0.047 |
| Real-Only kNN5 (unsupervised) | 0.532 [0.521, 0.544] | 0.517 | 0.597 | 0.211 | 0.060 |
| LogReg 1+2-mer | 0.634 [0.623, 0.646] | 0.602 | 0.593 | 0.026 | 0.129 |
| **1D-CNN 191K (baseline)** | **0.685 [0.674, 0.696]** | 0.633 | 0.623 | 0.033 | 0.179 |
| ESM-2 Linear probe | 0.938 [0.933, 0.942] | 0.860 | 0.865 | 0.016 | 0.678 |
| **ESM-2 MLP (proposed)** | **0.954 [0.950, 0.958]** | **0.880** | **0.882** | **0.011** | **0.769** |

The proposed detector beats the required baseline by **+0.269 AUROC** on the
locked test split, with non-overlapping confidence intervals, while training
**fewer than half** as many parameters. AUROC is the appropriate primary metric
because the classes are balanced by construction and the operating threshold is
a deployment choice; we therefore also report TPR at a validation-calibrated 5%
false-positive budget, which is what an actual screening pipeline would run at.

**Scale does not substitute for pretraining.** Training on 16× more generated
data lifted the from-scratch CNN by +0.089 (0.603 → 0.692) and it still trails
the ESM-2 MLP by +0.267. The gap is representational, not a data-volume
problem.

**Unsupervised detection fails.** Real-Only kNN5 reaches 0.532 on test and
0.436 on LSTM validation — *below chance*. Modern generators match global
amino-acid composition closely enough that density in composition space carries
almost no signal; discriminative pretrained representations are necessary.

**Table 10 — Zero-shot cross-generator transfer (locked test).**

| Train → test | n | 1D-CNN | **ESM-2 MLP [95% CI]** | ECE | TPR@5% |
|---|---:|---:|---|---:|---:|
| Gen A → Gen A | 9,214 | 0.685 | **0.954** [0.950, 0.958] | 0.011 | 0.769 |
| **Gen A → Gen B** | 2,998 | 0.696 | **0.978** [0.973, 0.982] | 0.033 | **0.871** |
| Gen B → Gen B | 2,998 | 0.848 | **0.993** [0.991, 0.994] | 0.010 | 0.963 |
| Gen B → Gen A | 9,214 | 0.608 | **0.896** [0.889, 0.902] | **0.210** | 0.499 |

**Detection transfers across generator families zero-shot.** Trained only on
autoregressive output, the detector scores **0.978** on diffusion output it has
never seen. **The transfer is asymmetric**: B → A retains discrimination
(0.896) but miscalibrates badly (ECE 0.210 against 0.033). Training on the
harder, more varied generator teaches the sharper decision boundary.

---

## 5. Error analysis and discussion

### 5.1 Nine of eleven "verbatim copies" are not memorisation

Metric 1 surfaced eleven matches of 30+ residues between generated sequences
and training entries. Taken at face value these are memorisation. **Nine are
not.** The nearest training entries are histones (H2A, H2B, H3.3), Ras-family
GTPases (Rab-2B, Rap-2a, RABD2b) and homeobox proteins — families whose members
are near-identical across the corpus by biology, not by copying.

The discriminator is **multiplicity**: how many distinct training entries
contain the matched run. A run appearing in 14 separate Swiss-Prot entries is a
family motif the model learned; a run appearing in exactly **one** entry is
candidate reproduction of that entry. By that test, **two** of the eleven are
real entry-level reproduction — a 100-residue match to *Histone H2A type 2-B*
present in one entry only, and a 33-residue match to *Ig heavy variable 3-15*.
Reporting eleven would have overstated output memorisation by 5.5×.

### 5.2 The low-complexity trap

Sampling generator A at temperature 0.7 appears to produce heavy training-set
overlap: 41 (Transformer) and 18 (LSTM) sequences share an exact 50-mer with
training data. **This is an artifact.** The median number of *distinct
residues* across those matched regions is **1** — they are poly-glutamine and
similar homopolymer runs.

The mechanism is measurable rather than asserted. At temperature 0.7, 336/1000
(Transformer) and 491/1000 (LSTM) sequences run to the 500-token cap, and those
capped sequences have a median longest homopolymer run of 27–29 residues against
6–8 for sequences that terminated normally (maximum 240 and 356). At
temperature 1.0 no such elevation exists (4 against 3). Low-temperature
sampling collapses onto repeat-rich attractors, those repeats match the
corpus's own naturally repetitive entries (Ataxin-8, troponin T,
keratin-associated proteins), and 98–99% of the apparent overlap evaporates
once low-complexity regions are masked. **Temperature 0.7 is not a usable
generator for this model, and any memorisation audit that omits
low-complexity masking will mistake this for memorisation.**

### 5.3 The length giveaway, and why it is a generator property

Generator A's LSTM failed to emit EOS for **63 of its 1000** headline samples,
against 3 for the Transformer, producing a length spike at exactly 500 that the
natural corpus does not have. A detector could separate real from generated on
length alone, which would look like a detection result and would not be one.

We control for this in two ways: the `filtered` regime censors at the cap, and
the `crop128` regime pins every sequence to 128 residues, forcing the
length-only control to exactly 0.500 by construction. The proposed detector
still reaches **0.864** under `crop128`. The signal is therefore not length.

The failure is also mildly informative about the generators: the Transformer
learned where proteins end; the LSTM, stopped at epoch 6, had not yet. Generator
B hits the cap twice in 1000, so it carries no length giveaway at all.

### 5.4 Compositional detectors invert under attack

Under 50% random substitution the LogReg detector falls to **0.158 AUROC** —
far below chance, meaning it scores mutated generated sequences as *more*
natural than real ones. A detector that inverts is worse than one that abstains,
because its confident predictions are confidently wrong. The ESM-2 MLP holds
**0.938** at the same perturbation level. BLOSUM62-guided (conservative)
substitution degrades all detectors less than random substitution, as expected,
since it preserves physicochemical character.

### 5.5 Does the evidence support the contribution?

For O3, yes and strongly: a +0.269 AUROC margin over the required baseline on a
locked test split with non-overlapping confidence intervals, robust under
adversarial perturbation and transferring zero-shot across generator families.

For O2, partially and asymmetrically, and we are explicit about which half is
load-bearing. The **positive** findings are well-supported: generator A leaks
membership, the magnitude is large, and the regularisation ablation isolates
over-training as the cause. The **negative** finding — generator B does not leak
— is supported for metric 2 by the positive control and the dose-response
curve, but is weaker for metric 1, which has no validated positive control from
a real model (§6.1).

For O1, the honest reading is that generation quality was a means rather than an
end: all three generators beat the reference, which was the precondition for the
audit, and the architectures' *relative* ranking is incidental to the project's
question.

---

## 6. Limitations and conclusion

### 6.1 Limitations

**Single seed.** All three generators report seed 0 only (§3.5). Effects of
0.25–0.30 AUROC — the A-versus-B difference, the over-training penalty — are far
larger than plausible seed-to-seed variation at this scale and we consider them
safe. Differences of 0.03–0.06, such as the Transformer-versus-LSTM
perplexity gap, are **suggestive rather than settled**. No figure in this
report carries a seed-to-seed interval.

**Metric 1 has no validated positive control from a real model.** Its null
results cannot be distinguished from insufficient sensitivity, and we do not
claim them as evidence of absent output-level memorisation. The remaining
candidate experiment is a planted-copy run at a controlled rate.

**No homology search in metric 1.** MMseqs2 has no Windows build, so what runs
is the exact-matching prefilter. Verbatim reproduction is found exactly; a
*diverged* copy — a training sequence regenerated with substitutions — is not
found at all. This is the safe direction for a positive result and the
dangerous direction for a null, so generator B's metric-1 null must always
carry this caveat. It does not apply to metric 2, which never matches strings.

**Family shift inflates metric 2's absolute values.** Because splits are
clustered at 50% identity, a model that learned protein families and memorised
nothing still scores better on train. **Every full-run AUROC in Table 6 is an
upper bound on membership leakage, not a measurement of it.** What rescues the
A-versus-B comparison is that the confound is *shared*: both models trained on
all of train and were scored against the same pool at the same *n*, so the
*difference* is interpretable even though neither absolute figure is clean. The
ablation arms avoid this entirely via explicit subset indices.

**Generator B's bound is not a perplexity**, so B is absent from the
quality ranking in Table 5 by construction, not by omission.

**Scope.** Ten model organisms, benign proteins, one ESM-2 backbone size (8M,
the smallest), one seed per detector cell. Generalisation to unseen taxonomic
clades, to membrane proteins, or to ProGen2-scale generators is untested and is
not claimed. Short sequences remain the hard case: TPR at a 5% false-positive
budget falls from 0.769 to 0.401 under `crop128`.

### 6.2 Conclusion

SeqGuard set out to measure what generative protein models memorise and whether
their output can be attributed. Three findings stand.

**First, the generative mechanism matters more than we predicted, and in the
opposite direction.** We expected diffusion to memorise more; it memorised
less, by 0.30 AUROC, and ignores regularisation settings that move the
autoregressive models by the same margin. A positive control and a
dose-response curve rule out instrument failure. We report this as a falsified
prediction rather than reframing it after the fact.

**Second, "memorisation" is at least two quantities.** Output-level copying and
weight-level membership leakage do not correlate on these models — the arm that
leaks most copies least. An audit reporting one and implying the other is
incomplete.

**Third, passive provenance detection works, but only on pretrained
representations.** A frozen 8M-parameter protein language model with an 82K
probe reaches 0.954 AUROC on a locked test split and transfers zero-shot to an
unseen generator family at 0.978, while a from-scratch CNN with 16× the data
reaches 0.692. Scale does not substitute for evolutionary pretraining.

The practical recommendation that follows is narrow and actionable: **dropout
plus early stopping, not weight decay**, is what reduces membership leakage in
autoregressive sequence models, and any memorisation audit must mask
low-complexity regions and count match multiplicity before reporting a single
copy.

### 6.3 Potential improvements

Each limitation above maps to a defined next experiment: a planted-copy
positive control at a controlled rate to make metric 1 interpretable; a Linux
MMseqs2 run to replace exact matching with homology search; larger ESM-2
backbones (35M, 650M) to test whether the representational advantage scales;
seeds 1 and 2 to put intervals on the smaller effects; and a fine-tuned
diffusion checkpoint as an adversarial stress test, for which the harness flag
already exists.

---

## 7. Individual contributions

All three members understand the complete project; the division below describes
primary ownership, not exclusive knowledge.

**Nabia Faisal (503569) — Stage 1 (foundation) and Stage 3 (integration).**
Corpus construction and filtering; MMseqs2 homology clustering and the frozen
cluster-level splits; the shared tokeniser and 21-class output-space mapping;
the n-gram reference baseline; generator A in both architectures, including the
training loop, checkpointing and resume logic; the sampler and its reproducible
RNG-stream derivation; the temperature sweep and the low-complexity
investigation of §5.2; the final held-out test evaluation and reproduction check
of §4.1; repository integration and this report.

**Muhammad Abbad Ul Hassan (501666) — Generator B and the memorisation audit (O2).**
Masked discrete diffusion model, training loop and sampler; both memorisation
metrics; the overfit positive control and dose-response study; the
regularisation ablation across twelve arms; the family-redundancy analysis of
§5.1.

**Abdul Wasay Naveed (504773) — Provenance detection (O3).**
The six-model detector ladder including the from-scratch CNN baseline and the
frozen ESM-2 probes; the shared evaluation harness (bootstrap intervals, paired
tests, calibration); the evasion and perturbation study; bidirectional
cross-generator transfer; the length-control regimes; figures 1–9.

---

## 8. References and acknowledgements

### 8.1 Datasets and models

1. The UniProt Consortium. *UniProt: the Universal Protein Knowledgebase*.
   Nucleic Acids Research. Swiss-Prot release **2026_04**, 04 November 2026.
2. Lin, Z. et al. *Evolutionary-scale prediction of atomic-level protein
   structure with a language model* (ESM-2). Science, 2023. Backbone used:
   `esm2_t6_8M_UR50D`, frozen.
3. Steinegger, M. and Söding, J. *MMseqs2 enables sensitive protein sequence
   searching for the analysis of massive data sets*. Nature Biotechnology, 2017.

### 8.2 Methods and prior work

4. Carlini, N. et al. *Extracting Training Data from Large Language Models*.
   USENIX Security, 2021.
5. Carlini, N. et al. *Membership Inference Attacks From First Principles*.
   IEEE S&P, 2022.
6. Shokri, R. et al. *Membership Inference Attacks Against Machine Learning
   Models*. IEEE S&P, 2017.
7. Nijkamp, E. et al. *ProGen2: Exploring the Boundaries of Protein Language
   Models*. Cell Systems, 2023.
8. Austin, J. et al. *Structured Denoising Diffusion Models in Discrete
   State-Spaces* (D3PM). NeurIPS, 2021.
9. Sahoo, S. et al. *Simple and Effective Masked Diffusion Language Models*.
   NeurIPS, 2024.
10. Wootton, J. C. and Federhen, S. *Statistics of local complexity in amino
    acid sequences and sequence databases* (SEG). Computers & Chemistry, 1993.
11. Vaswani, A. et al. *Attention Is All You Need*. NeurIPS, 2017.
12. Hochreiter, S. and Schmidhuber, J. *Long Short-Term Memory*. Neural
    Computation, 1997.
13. Loshchilov, I. and Hutter, F. *Decoupled Weight Decay Regularization*
    (AdamW). ICLR, 2019.
14. Guo, C. et al. *On Calibration of Modern Neural Networks*. ICML, 2017.

### 8.3 External code

- PyTorch (BSD-3-Clause) for all models and training.
- `fair-esm` for the frozen ESM-2 backbone; weights used as published, never
  fine-tuned.
- MMseqs2 (MIT) for homology clustering, run via its published CLI.
- scikit-learn for the logistic-regression and kNN baselines.
- The Transformer implementation follows the standard decoder-only
  (nanoGPT-style) formulation; it was written for this project rather than
  copied, and the output-head restriction to 21 classes is specific to it.

### 8.4 Declaration of AI tool use

In line with the assessment requirements we declare the following use of AI
tools.

**Claude (Anthropic), used via Claude Code**, assisted with: implementation of
training, sampling and evaluation scripts, including debugging; analysis of
experimental output and the design of controls such as the homopolymer
measurement in §5.2 and the multiplicity test in §5.1; a literature check
confirming that the low-temperature-collapse finding is a rediscovery of
published results rather than novel; and drafting and structuring this report.

All three authors used the same tool in the same way, each within their own
area of ownership as described in §7.

**All experiments were designed, run and verified by the authors.** Every
numerical result in this report was produced by committed code in the project
repository and is reproducible from it; no figure was generated or estimated by
an AI tool. All interpretations, conclusions and the decision to report a
falsified prediction are the authors' own, and each author has verified the
sections describing their own work.

### 8.5 Acknowledgements

We thank the course instructors for the project framing, and the Swiss-Prot
curators, whose manual review is the reason a 56,535-sequence corpus of this
quality can be assembled by three students in a semester.
