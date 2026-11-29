# Generator A — run 1 (seed 0)

> **Fully superseded by `generator_a_run2.md`. Nothing here is current.**
> The Transformer was stopped at epoch 10 while still improving, so the
> comparison below is between a converged model and a stopped one and must
> not be quoted; run 2 carried both arms to 30 epochs. The sample files in
> `data/processed/samples/` have been replaced with run 2's, drawn from the
> fixed sampler, and no longer carry the artifact described at the bottom of
> this note. That section is kept because the artifact is instructive and
> because it explains what `stream_seed` in each sidecar JSON is for.

First real training run of both generator A variants. Read this before using
anything in `data/processed/samples/` — one known artifact is described at the
bottom.

Hardware: RTX 4050 Laptop (6 GB), torch 2.6.0+cu124, Python 3.11.
Settings: `--epochs 10 --batch-size 16 --lr 3e-4 --seed 0`, residue tokeniser.
Batch size 16 rather than 32 because of the 6 GB VRAM limit, applied to **both**
arms so the comparison stays like-for-like.

## Result

| | best val ppl | at epoch | vs n-gram 18.00 | min/epoch |
|---|---:|---:|---:|---:|
| Transformer (4.88 M) | 16.67 | 10 | −1.33 | 48 |
| LSTM (4.96 M) | 15.87 | 6 | −2.14 | 3.6 |

Both beat the n-gram reference baseline. Curves in `generator_a_curves.png`.

The LSTM scores better, but the two runs are not at the same point in their
training. The LSTM converged and then overfitted: validation perplexity
bottomed at epoch 6 and rose afterwards while train perplexity kept falling
(13.56 against 15.99 at epoch 10, a gap of 2.43). The Transformer never
converged — validation was still falling at epoch 10 and the train/val gap was
only 0.62. **The Transformer is undertrained, not worse**, and the comparison
should not be reported as architecture A beating architecture B until both
have been given a budget that lets them converge.

For O2 the overfitting is not only a nuisance. A model that has started
memorising its training set is the condition under which memorisation is
measurable at all, so the LSTM's late epochs are of interest in their own
right — but `best.pt` is epoch 6 and that is the checkpoint the headline
numbers use.

## Sample quality (temperature 1.0, no top-k, seed 0, n = 1000 each)

| | Transformer | LSTM |
|---|---|---|
| Terminated on EOS | 99.4% | 94.5% |
| Length min / median / max | 12 / 305 / 500 | 18 / 300 / 500 |
| Unique sequences | 1000/1000 | 1000/1000 |
| Begins with M | 99.4% | 99.6% |
| Exact copy of a training sequence | 0 | 0 |
| Composition distance from corpus (TV) | 1.4% | 1.8% |

Corpus mean length is 284, so the generated length distribution is in the right
place and sequences are stopping on their own rather than hitting the 500 cap.
Nothing here is a memorisation result yet — exact-match is the weakest possible
probe and O2 needs near-duplicate search — but zero exact copies is the right
starting point.

## Known artifact: the first 16 sequences of each file

In `transformer_t1.0_seed0.fasta` and `lstm_t1.0_seed0.fasta`, **sequences 1–16
are about 80% identical to each other position by position**. Sequences 17–1000
sit at 7.7%, which is background for two models of the same corpus.

```
T MATPADQPPLDLSGTSDDMGESYEPLEHVVKKTPKQNRKRKLDPMCWINKETNEKNVEVE
L MATPASQPPLSLSGTSTDMGYSYSPSAHFVKKTPKQNRKGLLDPMPWINKSTNTKNVGVE
  ***** **** ***** *** ** *  * **********  **** **** ** *** **
```

This is not memorisation and not convergent behaviour. `generate.sample()`
seeds the global torch RNG once with `--seed`, both runs were given seed 0, and
the first sampling batch of each therefore consumes an identical stream of
random numbers. Two competent models of the same data assign similar
probabilities, so identical uniform draws select the same residue most of the
time. The streams desynchronise after batch 1 because the two batches take
different numbers of steps, which is why the effect stops dead at sequence 16.

Batch size was 16, hence exactly 16 affected sequences, 1.6% of each set.

**Do not read those 16 pairs as a finding.**

Fixed in the commit that follows this run. `generate.stream_seed` now derives
the sampler's seed from the architecture, the temperature and top_k as well as
`--seed`, so separate runs draw independently while each stays exactly
reproducible from its recorded settings. The derived value is written into
each sidecar JSON as `stream_seed`. The sample files in
`data/processed/samples/` are now run 2's, drawn from the fixed sampler, and
measure 6.5% over the first 64 pairs against a 6.6% background — flat, with
no step at the batch boundary. See `generator_a_run2.md`.

A sample set whose sidecar JSON has no `stream_seed` field was drawn from the
coupled sampler. Check for it before comparing two sets with each other.
