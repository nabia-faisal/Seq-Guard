# Run 1 sample sets — superseded, kept as evidence

These four files are the **first** generation run from generator A, made before
`stream_seed` existed in `src/generate.py`. Both arms were sampled with
`--seed 0` and therefore consumed the *same* stream of random numbers, so their
sequences came out around 80% identical to each other against a 7.7%
background — an artefact that reads exactly like a memorisation finding, and
the reason the seed derivation in `generate.py` now folds in the architecture,
the temperature and `top_k`.

They are kept because that is a claim the project makes in
`docs/02_generator_a.md`, and a claim about data should be checkable against
the data. **They are not an input to any result**: every number in the report
and in `docs/` comes from `../samples/`, which is the run 2 release.

Two things to know before using them:

- Their sidecar JSONs have **no `stream_seed` field** — it did not exist yet.
  `src/15_verify.py seeds` therefore skips them, by design.
- They carry the same base filenames as the run 2 sets in `../samples/`. That
  collision is why they previously sat in a top-level `SeqGuard_Results/`
  folder and were removed from it: two files with one name and different
  contents is a reproducibility hazard. Never mix the two directories.

The run 1 training histories that sat alongside them were **not** kept: they
are the first 10 epochs of `models/{arch}_seed0/history.json`, value for value,
so nothing is lost.
