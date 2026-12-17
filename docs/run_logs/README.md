# Run logs

Raw transcripts and result JSONs from the machines the generators were trained and
sampled on (RTX 4050 Laptop, torch 2.6.0+cu124). Kept as provenance: the
history JSONs hold the numbers, these hold the context — which command, which
commit, which errors, how long each epoch actually took.

| file | what it covers |
|---|---|
| `run1_seed0_session_a.txt` | generator A run 1, both arms, epochs 1–10 |
| `run1_seed0_session_b.txt` | generator A run 1, both arms, epochs 1–10 (second session) |
| `run2_seed0_generation.txt` | generator A run 2, the generation that produced the released samples |
| `eos_decode_test.json` | generator B's three-way re-decode: is its length distribution a decoding artifact? (chapter 03) |
| `overfit_gap.json` | the likelihood-level gap on the 200-sequence positive control (chapter 04) |
| `overfit_gap_frac01.json` | the same, for the 455-sequence arm |
| `overfit_gap_frac25.json` | the same, for the 11,365-sequence arm |

Run 1's epochs 1–10 are also epochs 1–10 of the final 30-epoch curve, carried
through by `--resume`, so these logs document half of the released training
even though run 1's own conclusions are superseded.

`run2_seed0_generation.txt` is the one that matters most: it shows the
`git pull` succeeding to `1e7f926`, all six model tests passing, and the two
`stream_seed` values that prove the released samples came from the decoupled
sampler.

The run 2 *training* transcript (epochs 11–30) was not kept. Its numbers are
in `data/processed/samples/history_*.json`.
