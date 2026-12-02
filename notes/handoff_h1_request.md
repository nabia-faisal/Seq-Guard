# H1 request — what Person 2 needs from Person 1 to start generator B

Status check run 2026-11-29 against `notes/data_card.md`.

**Already in hand (verified, no action needed):**

| Item | State |
|---|---|
| `data/processed/corpus.fasta` | sha256 matches the data card ✓ |
| `data/processed/splits/{train,val,test}.fasta` | all three sha256 match ✓ |
| `splits/split_report.json` | 30,891 clusters, 0 unassigned ✓ |
| Shared tokeniser + both vocab JSONs | present, self-tests pass ✓ |
| n-gram baseline numbers | `ngram_baseline.json` present (test ppl 18.04) ✓ |
| Generator A source (`model_transformer.py`, `model_lstm.py`, `05_train.py`, `generate.py`, `generators.py`, `output_space.py`, `data.py`) | present ✓ |

So the dataset half of H1 is closed. **What is missing is everything downstream
of actually running generator A** — there is no `models/` directory and no
`data/processed/samples/` directory in the tree.

---

## Blocking — cannot start Phase 3 without these

**1. Generator A checkpoints.** `best.pt` (and `history.json`) for **both**
arches, **all three seeds** — six runs. Not just the one you looked at.
*Why:* generator B's parameter count has to be matched to A's within a few
percent, and the regularisation ablation (my deliverable) runs on A *and* B, so
I need A's trained starting points, not just its code.

**2. The exact parameter count and final config for each A run.** The README
says 4.88M transformer / 4.96M LSTM — I need that confirmed from the actual
checkpoints, plus the `args` dict each one was trained with.
*Why:* a memorisation comparison between models of different capacity is not a
comparison of architectures, and this confound is unfixable once B is trained.

**3. One real generator A sample set with its sidecar JSON.** Headline
convention: 1000 samples, temperature 1.0, **no top-k**, per seed.
*Why:* I need a real artefact to match byte-for-byte, not just the spec in
`generate.py`. Person 3's cross-generator result is only meaningful if A's
headline and B's headline were drawn under matched conventions.

**4. Is generator A frozen, or still moving?** If the arch, tokeniser mode or
hyperparameters are still being changed, say so now.
*Why:* I size B to A. If A changes after I train B, the capacity match and the
whole ablation grid have to be redone.

---

## Needs a decision before I write code (shared files)

**5. Sign-off on two changes to files you own.** Generator B needs:
   - `output_space.py`: two **new** functions, `predictable_tokens_b` and
     `build_index_maps_b`, giving a **22-way** output space (20 residues + EOS +
     **PAD**). A denoiser labels a whole fixed canvas, so unlike A it must be
     able to emit PAD. Existing 21-way functions untouched; A's slot numbering
     stays a prefix of B's so shared plotting still reads.
   - `generators.py`: register `"diffusion"` in `ARCHS` and branch so that arch
     gets the 22-way map plus one extra embedding row for the mask state.
     *The shared tokeniser is not touched* — the mask state is index
     `len(tok)` = 24, a property of model B only, never written into
     `vocab_*.json`.

   Confirm you are happy with that, and tell me **who edits these two files** —
   if we both edit them we will collide, and a wrong edit to `output_space.py`
   silently corrupts training targets rather than crashing.

**6. Who owns running A for the ablation?** I own the regularisation ablation on
both generators, which means running `05_train.py` with varied flags. Either
(a) I run it and you nominate one canonical A config as the control arm, or
(b) you run A's arms and hand me the numbers. Pick one — (a) is less work for
you and keeps the loop identical across arms.

---

## Logistics

**7. Colab GPU plan.** Diffusion needs roughly 2–3× A's wall clock to reach
comparable sample quality. Tell me whether we are on free Colab or Pro, and
whether we are sharing one account — if we are, we need a rota, because two
people cannot train at once.

**8. A shared Drive folder for checkpoints**, with the path. `save_checkpoint`
is built to write every epoch so a disconnect at minute 50 costs one epoch
instead of the run, which only works if `--out` points somewhere persistent.

**9. This directory is not a git repo on my machine.** No `.git`, nothing
version-controlled locally, despite the README describing a git workflow. Send
me the clone URL and the branch convention so my generator B files land in the
repo rather than only on my disk.

---

## Open question from the project brief, still unanswered

**10. Has the instructor signed off the n-gram as the approved reference
baseline?** Required for independently proposed projects. This was flagged as
needing to be settled before stage 1 closed, and stage 2 starts tomorrow.

---

## What you get back from me (H2)

Per seed: 1000 headline samples (`steps=256`, random commit rule,
temperature 1.0) as FASTA + sidecar JSON in exactly the `generate.py` format,
the labelled sweep sets, and `notes/generator_b_card.md` with parameter count,
epochs, seeds, val ELBO bound, malformed-sample rate, EOS rate and unique
fraction.

Two caveats that need to reach the report and the slides, so flagging them now
rather than at H3:

- **B's head is 22-way, A's is 21.** It is a structural requirement of
  non-autoregressive generation, not a tuning choice, and it belongs in the
  method section.
- **B cannot report exact perplexity** — only an ELBO-based NLL upper bound.
  It must not appear in a table beside A's 18.04 without that stated. The
  comparisons that *are* fair between A and B are all sample-level:
  composition, length distribution, novelty, nearest-neighbour similarity,
  membership-inference AUC, detector AUC.

Full plan: `notes/generator_b_plan.md`.
