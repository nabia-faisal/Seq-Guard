# 02. Generator A
*Owner: Person 1.* The two autoregressive generator A variants — Transformer and LSTM — their training results, the eight released sample sets, and the decoding artifacts that any memorisation count must control for.

## Summary

- Two variants, identical output head, training loop, batches and seed; only `--arch` differs, so a difference in what they memorise is a difference in architecture and nothing else.
- Best validation perplexity at seed 0 over 30 epochs: **Transformer 16.52 (epoch 14, 4.88 M params)**, **LSTM 15.87 (epoch 6, 4.96 M params)**. Both beat the 4-gram reference at 18.00.
- On the held-out **test** split the same checkpoints score **16.69** (Transformer) and **16.15** (LSTM), against 18.04 for the 4-gram.
- The **LSTM wins by 0.65 perplexity** at 6–12× lower cost per epoch. The honest claim is *the LSTM is the better generator at this capacity and data scale*, not *recurrence beats attention*.
- Both arms were carried past their turning point and both overfit (train/val gap at epoch 30: 3.23 Transformer, 4.97 LSTM) — the precondition that makes memorisation measurable, so `last.pt` is a legitimate second audit subject alongside `best.pt`.
- **Temperature 0.7 is not a usable generator**: composition distance from the corpus jumps roughly eightfold, a third to a half of all sequences run to the 500-token cap, and 98–99% of its apparent training-set overlap is low-complexity artifact.
- First real memorisation signal: at temperature 1.0 the overfitted `last.pt` checkpoint's **masked** 10-mer overlap is 3.8× (Transformer) and 3.4× (LSTM) the best checkpoint's.

## Method

**Architectures.** Both take the shared residue tokeniser (24-token input vocabulary) and emit a **21-way output head** — 20 residues plus EOS. The head is 21 wide, not 24, so PAD, BOS and UNK are inputs only: an invalid token has no logit to be sampled from, rather than being masked at sampling time.

| | Configuration | Causal mechanism |
|---|---|---|
| `--arch transformer` | d_model 256, 6 layers, 8 heads, d_ff 1024, max_len 502, dropout 0.1 | Causal attention mask, covered by `test_causality` |
| `--arch lstm` | d_model 256, 2 layers, hidden 600, dropout 0.1, unidirectional | Left-to-right recurrence |

**Training** (`../src/05_train.py`): `--epochs 30 --batch-size 16 --lr 3e-4 --seed 0`, AdamW (decoupled weight decay 0.01), gradient clipping 1.0, residue tokeniser, identical for both arms. Epochs 1–10 came from an earlier 10-epoch run, carried through with `--resume`. Batch size is 16 rather than the 32 default to fit 6 GB of VRAM, applied to both arms; on a larger card **keep it at 16 anyway** or the result is not comparable. Each checkpoint stores `model_state`, `optimizer_state`, `config`, `epoch` and an `extra` block with the per-epoch history and `best_val`, so training can be resumed, not only continued from the weights.

**Sampling** (`../src/generate.py`): temperature 1.0 with no top-k is the headline setting; 0.7 and 1.3 are separate, separately labelled sets, never mixed in. Each set is FASTA plus a sidecar JSON carrying temperature, seed, checkpoint, `checkpoint_epoch`, model config, `stream_seed` and termination statistics. Filenames and FASTA headers both carry the tag `{arch}[_{checkpoint}]_t{temperature}_seed{seed}`, so sets stay distinct if concatenated and a second checkpoint cannot overwrite the headline files.

**Overlap** (`../src/07_lowcomplexity.py`): exact 10-mer overlap with the training split, measured raw and with SEG-style low-complexity regions (12-residue window, 2.2-bit entropy trigger) masked out of **both** sides. It applies SEG's trigger rule only, without segment-boundary extension, so it masks slightly less than SEG would.

## Results

Training, seed 0, 30 epochs:

| | params | best val ppl | at epoch | vs n-gram 18.00 | train ppl at 30 | min/epoch |
|---|---:|---:|---:|---:|---:|---:|
| Transformer | 4.88 M | **16.52** | 14 | −1.48 | 13.62 | 45 → 22 |
| LSTM | 4.96 M | **15.87** | 6 | −2.13 | 11.58 | 3.6 |

The Transformer bottoms at 16.52 (epoch 14) then drifts between 16.5 and 16.8 for the remaining sixteen epochs; the LSTM bottoms at 15.87 (epoch 6) and climbs steadily afterwards. Neither is still improving at epoch 30, so both got their budget. Curves: [figures/generator_a_curves.png](figures/generator_a_curves.png), from `../src/06_curves.py`. Wall clock: Transformer 898 min (15.0 h), LSTM 108 min (1.8 h).

Overfitting:

| | train/val gap at epoch 30 | epochs past the turn |
|---|---:|---:|
| Transformer | 3.23 (13.62 vs 16.85) | 16 |
| LSTM | 4.97 (11.58 vs 16.55) | 24 |

The headline perplexities were read back out of the checkpoints, not a log: recorded `best_val` 2.804590 (Transformer) and 2.764203 (LSTM) exponentiate to **16.520** and **15.866**.

### Held-out test

Scored once, after training and checkpoint selection, by `../src/14_test_eval.py` (fp32, no autocast; 1,619,109 test tokens). Source: `../data/processed/test_eval_a.json`.

| | checkpoint | val ppl | test ppl | val→test | test vs n-gram 18.04 |
|---|---|---:|---:|---:|---:|
| Transformer | `best.pt` (epoch 14) | 16.52 | **16.69** | +0.171 | −1.34 |
| Transformer | `last.pt` (epoch 30) | 16.85 | 17.06 | +0.214 | −0.97 |
| LSTM | `best.pt` (epoch 6) | 15.87 | **16.15** | +0.282 | −1.89 |
| LSTM | `last.pt` (epoch 30) | 16.55 | 16.83 | +0.287 | −1.20 |

The ranking holds on test: the LSTM's `best.pt` leads the Transformer's by 0.54 perplexity (0.65 on validation). The recomputed validation figures match the published ones for both `best.pt` checkpoints — 16.520 against a published 16.520 and 15.866 against 15.870, recomputed on CPU in fp32 from checkpoints trained on GPU in bf16, so the figures are reproducible independently of hardware and numerical precision.

The **val→test column is the useful one**, and it is not noise. The n-gram moves +0.032 from validation to test; both arms here move five to nine times further. That is what selecting a stopping epoch out of thirty candidates on validation costs, against selecting one hyperparameter from a short sweep, and it is also a check that the clustered split is doing its job: test is genuinely held out, not a second validation set. The consequence for every comparison in this chapter is that validation figures mildly flatter an early-stopped model, so the test column is the one to quote.

Headline samples, temperature 1.0, no top-k, seed 0, n = 1000 each:

| | Transformer (epoch 14) | LSTM (epoch 6) |
|---|---|---|
| Terminated on EOS | 99.7% | 93.7% |
| Hit the 500 cap | 3 | 63 |
| Length min / median / mean / max | 29 / 258 / 258 / 500 | 10 / 311 / 305 / 500 |
| Unique sequences | 1000/1000 | 1000/1000 |
| Begins with M | 99.6% | 99.7% |
| Exact copy of a training sequence | 0 | 0 |
| Shares a sampled 50-mer with train | 0/1000 | 0/1000 |
| Composition distance from corpus (TV) | 3.43% | 2.56% |
| Illegal characters | none | none |

Corpus mean length is 284, so both length distributions sit in the right place.

All eight released sets (1000 sequences each; 50-mer hits are sequences sharing one exact 50-mer with the training split, sampled at stride 7):

| set | checkpoint | EOS | @ cap | median len | 50-mer hits | TV % |
|---|---|---:|---:|---:|---:|---:|
| `transformer_t1.0_seed0` | best, ep 14 | 99.7% | 3 | 258 | 0 | 3.43 |
| `transformer_last_t1.0_seed0` | last, ep 30 | 99.1% | 9 | 254 | 2 | 4.37 |
| `transformer_t0.7_seed0` | best, ep 14 | 66.4% | 336 | 434 | 41 | **30.90** |
| `transformer_t1.3_seed0` | best, ep 14 | 100% | 0 | 187 | 0 | 4.30 |
| `lstm_t1.0_seed0` | best, ep 6 | 93.7% | 63 | 311 | 0 | 2.56 |
| `lstm_last_t1.0_seed0` | last, ep 30 | 96.7% | 33 | 279 | 3 | 2.85 |
| `lstm_t0.7_seed0` | best, ep 6 | 50.9% | 491 | 497 | 18 | **24.89** |
| `lstm_t1.3_seed0` | best, ep 6 | 98.8% | 12 | 228 | 0 | 3.80 |

All eight sets: 1000/1000 unique, zero exact copies of a training sequence, no illegal characters.

Exact 10-mer overlap with the training split, raw and after masking both sides:

| set | % residues masked | raw overlap | masked | artifact |
|---|---:|---:|---:|---:|
| `transformer_t0.7_seed0` | **73.5%** | 21.52% | 0.43% | 98% |
| `transformer_t1.0_seed0` | 13.9% | 0.47% | 0.18% | 62% |
| `transformer_t1.3_seed0` | 4.4% | 0.02% | 0.01% | 51% |
| `transformer_last_t1.0_seed0` | 15.0% | 1.25% | **0.68%** | 45% |
| `lstm_t0.7_seed0` | **64.5%** | 20.43% | 0.30% | 99% |
| `lstm_t1.0_seed0` | 10.0% | 0.20% | 0.09% | 57% |
| `lstm_t1.3_seed0` | 3.4% | 0.02% | 0.00% | 91% |
| `lstm_last_t1.0_seed0` | 11.4% | 0.61% | **0.31%** | 50% |

### Temperature 0.7 collapses to low-complexity output

Lowering the temperature sharpens every distribution including the one over EOS, so the model keeps declining to stop and dwells on whichever residue it currently favours. Raw overlap rises 45× (Transformer) and 100× (LSTM) between temperature 1.0 and 0.7; after masking, 2.4× and 3.3× — so **98–99% of the apparent gain at 0.7 is artifact**. At 0.7 nearly three quarters of generated residues are compositionally degenerate by SEG's own trigger, and the 41 Transformer and 18 LSTM 50-mer "hits" are almost entirely glutamine homopolymer runs (median distinct residues across all hits: **1**). The matches are genuine but carry no information. **Low-complexity regions must be masked before any near-duplicate count**, or temperature 0.7 produces a large and entirely spurious memorisation signal.

Temperature 1.3 degrades gracefully by comparison: shorter sequences, a few very short runts, composition within a point of temperature 1.0. So **temperature 1.0 is not a midpoint between two usable settings** — it is the setting at which this model matches the corpus, and 0.7 fails worse than 1.3 despite being the conventionally safer choice. A residual real effect survives masking: masked overlap is still monotone in temperature, so sharper sampling does produce more canonical local motifs, about fifty times more weakly than the naive number says.

The phenomenon is a rediscovery and should be labelled as one: ProGen2 reports that lowering temperature raises identity to the training set, Chroma reports that low-temperature sampling biases toward low-complexity output, and masking before a similarity search has been standard since SEG (MMseqs2 masks with tantan by default, BLAST with SEG). What is ours is the effect size on this corpus. The **raw column is what a hand-written exact-match script reports**, which is the thing to be careful about.

### `last.pt` shows real memorisation, and it survives masking

At identical temperature 1.0, the overfitted checkpoint's masked overlap is **3.8× the best checkpoint's for the Transformer** (0.68% vs 0.18%) and **3.4× for the LSTM** (0.31% vs 0.09%), and the artifact fraction for those two sets is the lowest in the table, 45–50%. Unlike everything else in this chapter this is a statement about the training data rather than about decoding: the model trained 24 epochs past its best validation score reproduces measurably more genuine training-set content than the model stopped at its best — same architecture, same temperature, same metric, compositional artifacts removed. The shared-RNG caveat below does not touch it, because each set is measured independently against the corpus. It is not a near-duplicate rate; it says the separation exists and is measurable, which justifies running alignment-based near-duplicate search on both checkpoints. See [04_memorisation_audit.md](04_memorisation_audit.md).

### RNG stream identity

`generate.sample()` originally seeded the global torch RNG once from `--seed`, so two runs given the same seed consumed an identical stream of random numbers. Competent models of the same data assign similar probabilities, so identical uniform draws select the same residue most of the time. In the first 10-epoch run this made the **first 16 sequences** of each file (batch size 16) about 80% identical position by position across the two architectures, against a 7.7% background — stopping dead at sequence 16, where the streams desynchronise. This is not memorisation and not convergent behaviour.

The fix: `generate.stream_seed` derives the sampler's seed from the architecture, temperature, top_k and a checkpoint discriminator as well as `--seed`, so runs draw independently while each stays exactly reproducible from its recorded settings. The derived value goes into each sidecar as `stream_seed`; the released temperature-1.0 sets carry 1410327900 (Transformer) and 1885160739 (LSTM). On those sets the coupling is gone: 6.5% over pairs 1–64 against a 6.6% background, flat with no step at the batch boundary, where the pre-fix runs measured 71.5% vs 11.7%.

**A sample set whose sidecar has no `stream_seed` field was drawn from the coupled sampler and must not be compared across architectures.** One residual case: the two `last.pt` temperature-1.0 sets were drawn before `stream_seed` took the checkpoint into account, so each shares a stream with the `best.pt` set of the same architecture (best-vs-last position identity 19.9% Transformer, 10.9% LSTM, against a 6.4% background). This does **not** affect measuring either set against the training data, which is what both sets are for; it only makes comparing the two sets *to each other* unsafe. Those two sidecars carry a `stream_seed_note` recording it, and every released `best.pt` set still reproduces bit-for-bit from its recorded settings (verified against all six sidecars).

### Checkpoints

All four are verified but not in the repository (`models/` is git-ignored, ~57 MB each). They belong at the paths below, where `--checkpoint` expects them.

```
4ced467cb931cc7b2c8d796742a970d68d667dad04c2791feb80725573eaeff0  models/transformer_seed0/best.pt   epoch 14   4,879,125 params
0b2ad6373ed793ce014b670aadeba8d4b5e7ce3d9384df5706e4070979135521  models/transformer_seed0/last.pt   epoch 30
d4be7ded4d14f42599d4ee42337328af64ba396610a72ad91974e7522202176f  models/lstm_seed0/best.pt          epoch 6    4,963,965 params
09621169bafec05f7234fc5b876a4b9f4589243c9e999c37d19a528a029d43c1  models/lstm_seed0/last.pt          epoch 30
```

The LSTM's `best.pt` carries only six epochs of history and `resume: false` in its args, because epoch 6 was reached in the first run and never beaten — written once, never overwritten. It is the correct checkpoint, not a stale one.

## Limitations

- **Seed 0 only.** Seeds 1 and 2 of the project's three-seed rule were not run (~2 h per seed for the LSTM alone, ~17 h for both arms). Seed 0 with this caveat stated is the reported result. If they are run, the `last.pt` sets should be redrawn on the current sampler so best-vs-last is comparable at those seeds.
- The LSTM's `best.pt` is epoch **6**, very early. A model stopped that early has had the least opportunity to memorise — the right conservative choice for headline samples, and something the audit should say out loud when reporting near-duplicate rates.
- The LSTM failed to emit EOS for **63 of its 1000** headline samples against 3 for the Transformer, so its length distribution has a spike at exactly 500 that the real corpus does not have. A provenance detector could separate real from generated on length alone, which would look like a detection result and would not be one: censor at 500, or report accuracy with and without the capped sequences. This is a property of the generator, not of the detector. It is also mildly informative — the Transformer learnt where proteins end and the LSTM, stopped at epoch 6, has not fully.
- Exact match and the 50-mer screen are the weakest possible probes. Zero on both is the right starting point, not an answer.
- These are 4.9 M-parameter models and the LSTM's best checkpoint is epoch 6, so the low-temperature collapse is what a small, weakly trained model with a flat output distribution would be expected to do. Whether it persists at ProGen2 scale cannot be answered from this repository and should not be claimed.
- The two `last.pt` temperature-1.0 sets cannot be redrawn at seed 0 on the current sampler without retraining, so best-vs-last set comparison stays unavailable for them.
- The Transformer's per-epoch time halved between epochs 1–10 and 11–30 on the same machine with no code change in between; this is machine state, not a result, and must not be quoted as a speedup from a code change.

## Reproduce

```bash
python src/model_transformer.py    # shape, causality and padding self-tests
python src/model_lstm.py           # run both before any training run

python src/05_train.py --arch lstm --epochs 30 --batch-size 16 \
    --lr 3e-4 --seed 0 --out models/lstm_seed0

python src/generate.py --checkpoint models/lstm_seed0/best.pt \
    --n 1000 --temperature 1.0 --seed 0

python src/06_curves.py            # redraw the training-curve figure
python src/07_lowcomplexity.py     # raw and masked training-set overlap
python src/14_test_eval.py --which a   # held-out test perplexity
```

Swap `--arch lstm` for `--arch transformer` for the other arm; `--seed 1` or `--seed 2` gives a fresh seed, and everything else must stay as above or the runs stop being comparable. Training runs on Colab (`../src/05_train_colab.ipynb`) because it wants a GPU. Both arms are fully specified by the repository — frozen splits, deterministic tokeniser, every hyperparameter above — so nothing depends on a machine that is no longer around.

`test_causality` in `../src/model_transformer.py` is the test that matters: a broken causal mask does not crash, it makes the training loss fall faster than it should — the model is reading the token it is being asked to predict — and generation comes out as noise.

After every generation run, confirm which sampler produced the files:

```bash
grep stream_seed data/processed/samples/*seed0.json    # must print a number
```

`stream_seed` exists only in the fixed sampler, so its presence proves which code ran. Check the `checkpoint` and `checkpoint_epoch` fields of a sidecar, not its filename, if there is any doubt which checkpoint a set came from.

Measured cost on one RTX 4050 Laptop (6 GB), torch 2.6.0+cu124, Python 3.11:

| | per epoch | 30 epochs | 1000 samples |
|---|---|---|---|
| Transformer | 22–45 min | 15.0 h | 20 min |
| LSTM | 3.6 min | 1.8 h | 23 min |

## Files

| File | Description |
|---|---|
| `../src/model_transformer.py` | Causal Transformer variant plus its six self-tests |
| `../src/model_lstm.py` | Unidirectional LSTM variant plus its self-tests |
| `../src/output_space.py` | The 21-way output space (20 residues plus EOS) |
| `../src/generators.py` | Build or load either variant by name |
| `../src/data.py` | Datasets, padded batches, checkpoint save/load |
| `../src/05_train.py` | Training loop for both arms |
| `../src/05_train_colab.ipynb` | Colab driver for training |
| `../src/generate.py` | Sampler, `stream_seed` derivation, sidecar statistics |
| `../src/06_curves.py` | Redraws the training-curve figure |
| `../src/07_lowcomplexity.py` | Raw and low-complexity-masked training-set overlap per sample set |
| `../src/14_test_eval.py` | Held-out test evaluation (`--which a`) |
| `../data/processed/test_eval_a.json` | Val and test figures for all four checkpoints |
| `figures/generator_a_curves.png` | Training and validation curves for both arms |
| `../data/processed/samples/` | The eight released seed-0 sample sets, FASTA plus sidecar JSON |
| `../data/processed/samples/history_{arch}_seed0.json` | Full per-epoch training history for each arm |
| `../data/processed/lowcomplexity_overlap.json` | Overlap table above, machine-readable |
| `run_logs/` | Raw terminal transcripts from the training and generation machine |

Previous: [01_dataset_and_baseline.md](01_dataset_and_baseline.md). Next: [03_generator_b.md](03_generator_b.md), [04_memorisation_audit.md](04_memorisation_audit.md), [05_provenance_detector.md](05_provenance_detector.md).
