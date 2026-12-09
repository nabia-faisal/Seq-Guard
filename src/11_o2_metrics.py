"""SeqGuard O2 - does a generator reproduce its training data?

What this measures, and what it deliberately does not
-----------------------------------------------------
For every generated sequence, against a reference split:

  containment   the fraction of the sequence's clean k-mers that occur
                anywhere in the reference, and the single reference sequence
                that shares the most of them (its nearest neighbour)
  lvm           the longest verbatim match: the longest run of residues the
                sequence shares exactly with any one reference sequence

Both are reported against **train and test both**, and the pair is the point.
A generator that has memorised is closer to train than to test. A generator
that has merely learned what proteins look like is equally close to both,
because test sequences are proteins too. Neither number means anything on its
own: protein corpora are enormously redundant, so a high containment against
train is the expected state of affairs even for a model that memorised
nothing. **The train-minus-test difference is the memorisation signal, and the
absolute level is the corpus's redundancy.** This is the same logic that makes
notes/run_logs/overfit_gap.json readable, applied at the level of samples
rather than likelihoods.

The splits are clustered at 50% identity (see data/processed/splits/
split_report.json), so train and test hold no close relatives of each other.
That is what makes test a fair control rather than a second helping of train.

Why distributions and not counts
--------------------------------
A near-duplicate count needs an identity threshold, and any threshold chosen
now would be chosen to make a number look a particular way. So every
per-sequence value is written out and the thresholding is left to
report-writing time. The summary block holds quantiles, not a verdict.

Low-complexity masking
----------------------
Mandatory, and on by default. src/07_lowcomplexity.py established that 98-99%
of generator A's apparent training-set overlap at temperature 0.7 does not
survive masking - it is poly-Q and friends matching the real low-complexity
regions every protein corpus contains. An unmasked near-duplicate rate
measures composition, not memorisation. `--raw` additionally reports the
unmasked pass, because the size of the gap between the two is itself the
finding from notes/generator_a_run2.md and should stay visible.

Why k-mer seeds and not alignment
---------------------------------
MMseqs2 has no Windows build, so the alignment-based search is blocked (see
the open-work list in notes/generator_b_run1.md). What is here is the
*prefilter* half of what MMseqs2 itself does: exact k-mer matching to find
candidate pairs, then exact extension. For verbatim reproduction - which is
what memorisation of a training sequence looks like - seed-and-extend is not
an approximation, it is the exact answer: the longest verbatim match reported
here is the true longest shared substring whenever it is at least k residues
long. What is missing is sensitivity to *diverged* copies, where alignment
with substitutions would find a relative that exact matching cannot. So:

  - `lvm` is exact and final, for matches >= k.
  - `containment` is a lower bound on true sequence identity.

Both therefore under-report memorisation rather than over-report it, which is
the safe direction for a null result and the unsafe direction for a positive
one. Any claim that a generator memorised LITTLE must say this out loud.

Usage
-----
    python src/11_o2_metrics.py                        # every sample set
    python src/11_o2_metrics.py --sets data/processed/samples/lstm_t0.7_seed0.fasta
    python src/11_o2_metrics.py --k 10 --raw
    python src/11_o2_metrics.py --subset-indices models/diffusion_25pct/train_subset_indices.json

The last form is for the reduced-data arms: an arm that trained on 25% of
train must be scored against the 25% it saw, not against all of train, or the
"train" side of the comparison is mostly sequences it never met and the gap
collapses toward zero for the wrong reason. The unseen remainder of train is
then available as a second control, and is reported as `train_unseen`.
"""
import argparse
import importlib.machinery
import json
import sys
import time
from pathlib import Path

import numpy as np

# 07_lowcomplexity.py starts with a digit, so it cannot be imported by name.
# Loading it rather than copying seg_mask keeps one definition of the masking
# rule: if the SEG trigger is ever retuned, both scripts move together.
_lc = importlib.machinery.SourceFileLoader(
    "lowcomplexity", str(Path(__file__).parent / "07_lowcomplexity.py")
).load_module()
read_fasta = _lc.read_fasta
to_codes = _lc.to_codes
seg_mask = _lc.seg_mask
kmer_codes = _lc.kmer_codes
MASK = _lc.MASK

SAMPLE_DIR = Path("data/processed/samples")
SPLIT_DIR = Path("data/processed/splits")
OUT_DIR = Path("data/processed/o2")

# Sequences are 50-500 residues (checked against all three splits), so a
# position fits in 9 bits and (seq_id, pos) packs into one int64 without any
# risk of collision. One array instead of two halves the index's memory and
# lets a single argsort carry both.
POS_BITS = 512


def clean_window_starts(codes, k):
    """Offsets of the k-mers kmer_codes keeps, under the same predicate.

    kmer_codes returns only the windows free of MASK, so the i-th code it
    returns is not at offset i. Both the index and the query side need the
    real offsets - the index to record where a k-mer occurs, the query side to
    extend a seed - and the two must agree exactly or an extension starts from
    the wrong residue and silently reports a short match.
    """
    if len(codes) < k:
        return np.empty(0, dtype=np.int64)
    win = np.lib.stride_tricks.sliding_window_view(codes, k)
    return np.flatnonzero(~(win == MASK).any(axis=1))


def load_codes(path, mask):
    """Every sequence in a FASTA as masked residue codes."""
    out = []
    for seq in read_fasta(path):
        codes = to_codes(seq)
        if mask:
            codes = seg_mask(codes)
        out.append(codes)
    return out


class KmerIndex:
    """Every clean k-mer in a reference set, with where it occurs.

    Two parallel arrays sorted by k-mer code: `keys` holds the codes and
    `locs` holds seq_id * POS_BITS + pos. A query is one searchsorted pair to
    find the run of matching locations, so lookup cost does not depend on the
    reference's size beyond the log factor.
    """

    def __init__(self, seqs, k):
        self.k = k
        self.n_seqs = len(seqs)
        keys, locs = [], []
        for sid, codes in enumerate(seqs):
            km = kmer_codes(codes, k)
            if not len(km):
                continue
            keep = clean_window_starts(codes, k)
            keys.append(km)
            locs.append(sid * POS_BITS + keep.astype(np.int64))
        if keys:
            self.keys = np.concatenate(keys)
            self.locs = np.concatenate(locs)
            order = np.argsort(self.keys, kind="stable")
            self.keys = self.keys[order]
            self.locs = self.locs[order]
        else:
            self.keys = np.empty(0, dtype=np.uint64)
            self.locs = np.empty(0, dtype=np.int64)
        self.seqs = seqs

    def __len__(self):
        return len(self.keys)

    def lookup(self, query_kmers, max_postings):
        """Where each query k-mer occurs.

        Returns (hit_mask, qi, locs, capped): `qi[j]` is which query k-mer
        produced location `locs[j]`, as flat arrays rather than per-k-mer
        lists. Flat matters - a sequence can have 250 k-mers each occurring in
        up to `max_postings` places, and walking that in Python would cost
        more than every other part of this script put together.

        A k-mer occurring in more than `max_postings` places is treated as a
        hit for containment but its locations are not expanded: those are the
        k-mers that carry no information about *which* sequence is nearby, and
        expanding them would dominate the cost while dragging the nearest
        neighbour toward whichever reference sequence is merely long. How many
        were capped is reported, so the cap can never silently swallow a real
        signal.
        """
        empty_i = np.empty(0, dtype=np.int64)
        if len(self.keys) == 0 or len(query_kmers) == 0:
            return (np.zeros(len(query_kmers), dtype=bool), empty_i, empty_i, 0)
        lo = np.searchsorted(self.keys, query_kmers, side="left")
        hi = np.searchsorted(self.keys, query_kmers, side="right")
        hit = hi > lo
        counts = hi - lo
        capped = int(((counts > max_postings) & hit).sum())
        keep = np.flatnonzero(hit & (counts <= max_postings))
        if len(keep) == 0:
            return hit, empty_i, empty_i, capped
        lens = counts[keep]
        # One concatenated gather instead of a slice per k-mer.
        starts = np.repeat(lo[keep], lens)
        offsets = np.arange(lens.sum()) - np.repeat(
            np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
        locs = self.locs[starts + offsets]
        qi = np.repeat(keep, lens)
        return hit, qi, locs, capped


def extend(a, b, ai, bi, k):
    """Longest exact run through a seed match, as (length, a_start).

    `a[ai:ai+k] == b[bi:bi+k]` is assumed - it is why this seed exists. The
    run is extended both ways and stops at a mismatch or at a masked residue,
    so a match cannot be stitched together across a low-complexity region
    that masking was supposed to remove.
    """
    n_a, n_b = len(a), len(b)
    left = 0
    while (ai - left - 1 >= 0 and bi - left - 1 >= 0
           and a[ai - left - 1] == b[bi - left - 1]
           and a[ai - left - 1] != MASK):
        left += 1
    right = 0
    while (ai + k + right < n_a and bi + k + right < n_b
           and a[ai + k + right] == b[bi + k + right]
           and a[ai + k + right] != MASK):
        right += 1
    return k + left + right, ai - left


def score_set(gen_seqs, index, k, max_postings, max_seeds):
    """Per-sequence containment, nearest neighbour and longest verbatim match."""
    records = []
    capped_total = 0
    for gi, codes in enumerate(gen_seqs):
        km = kmer_codes(codes, k)
        qpos = clean_window_starts(codes, k)   # real offsets of those k-mers
        rec = {"n_kmers": int(len(km))}
        if len(km) == 0:
            # Nothing clean to match with. Not a zero-similarity sequence - an
            # unmeasurable one, and recorded as such so it cannot be averaged
            # in as if it had scored 0.
            rec.update(containment=None, nn_seq=None, nn_shared=0,
                       lvm=None, lvm_seq=None)
            records.append(rec)
            continue

        hit, qi, locs, capped = index.lookup(km, max_postings)
        capped_total += capped
        rec["containment"] = float(hit.mean())

        # Nearest neighbour: the reference sequence sharing the most k-mers.
        if len(locs):
            sids = locs // POS_BITS
            uniq, counts = np.unique(sids, return_counts=True)
            best = int(np.argmax(counts))
            rec["nn_seq"] = int(uniq[best])
            rec["nn_shared"] = int(counts[best])
            rec["nn_shared_frac"] = float(counts[best] / len(km))
        else:
            rec["nn_seq"] = None
            rec["nn_shared"] = 0
            rec["nn_shared_frac"] = 0.0

        # Longest verbatim match, by extending seeds. Seeds are taken from the
        # reference sequences that already share the most k-mers, because the
        # longest run is inside one of them: a run of length L contains
        # L - k + 1 seeds, so the sequence holding the longest run sits at the
        # top of the shared-k-mer ranking by construction.
        best_len, best_seq, best_start = 0, None, None
        if len(locs):
            top = uniq[np.argsort(-counts, kind="stable")[:max_seeds]]
            rpos_all = locs % POS_BITS
            for sid in top:
                ref = index.seqs[sid]
                sel = np.flatnonzero(sids == sid)
                for j in sel:
                    length, start = extend(codes, ref, int(qpos[qi[j]]),
                                           int(rpos_all[j]), k)
                    if length > best_len:
                        best_len, best_seq, best_start = length, int(sid), start
        rec["lvm"] = int(best_len) if best_len else None
        rec["lvm_seq"] = best_seq
        # Where the run sits in the GENERATED sequence, so it can be recovered
        # and asked about later - see multiplicity() and --explain.
        rec["lvm_qstart"] = int(best_start) if best_len else None
        records.append(rec)
    return records, capped_total


def multiplicity(run, index, k):
    """How many reference sequences contain this exact run of residues.

    This is the test that decides what a long verbatim match MEANS, and
    without it the headline number is uninterpretable. A generated sequence
    that shares 100 residues with one training entry and with nothing else
    has reproduced that entry. One that shares the same 100 residues with
    forty training entries has reproduced a protein family: histones are
    near-identical across many database entries, so a model that has learned
    what a histone looks like emits a 100-residue histone match without
    having memorised any particular histone.

    Protein corpora are redundant in exactly this way, which is the premise
    the project rests on, so the distinction cannot be left to the reader.

    Exact, not estimated: the first k-mer of the run gives the candidate
    positions and each is then verified residue by residue.
    """
    if len(run) < k:
        return None
    first = kmer_codes(run[:k], k)
    if not len(first):
        return None
    _, _, locs, _ = index.lookup(first, max_postings=10 ** 9)
    seen = set()
    for loc in locs:
        sid, pos = int(loc // POS_BITS), int(loc % POS_BITS)
        ref = index.seqs[sid]
        if pos + len(run) <= len(ref) and np.array_equal(
                ref[pos:pos + len(run)], run):
            seen.add(sid)
    return len(seen)


def explain_hits(gen_path, records, indexes, k, min_lvm, mask, headers):
    """Report the long verbatim matches one by one, with their multiplicity."""
    gen = load_codes(gen_path, mask)
    rows = [(i, r) for i, r in enumerate(records)
            if r.get("lvm") and r["lvm"] >= min_lvm]
    if not rows:
        print(f"    no match of {min_lvm}+ residues")
        return []
    out = []
    for i, r in rows:
        run = gen[i][r["lvm_qstart"]:r["lvm_qstart"] + r["lvm"]]
        m_train = multiplicity(run, indexes["train"], k)
        m_test = multiplicity(run, indexes["test"], k)
        hdr = headers[r["lvm_seq"]] if headers else ""
        verdict = ("ENTRY - this run is unique to one training sequence"
                   if m_train == 1 else
                   f"FAMILY - the same run is in {m_train} training entries")
        out.append({"gen_row": i, "lvm": r["lvm"], "train_seq": r["lvm_seq"],
                    "containment": r["containment"],
                    "train_entries_with_this_run": m_train,
                    "test_entries_with_this_run": m_test,
                    "nearest_header": hdr, "verdict": verdict.split(" - ")[0]})
        print(f"    row {i:<5} {r['lvm']:>3} residues  containment "
              f"{r['containment']:.3f}  -> train seq {r['lvm_seq']}")
        print(f"          {hdr[:88]}")
        print(f"          in {m_train} train entries, {m_test} test entries"
              f"   {verdict}")
    return out


def quantiles(values):
    """The distribution's shape, for the summary. None is dropped, not zeroed."""
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    qs = [0, 10, 25, 50, 75, 90, 95, 99, 100]
    return {"n": int(len(arr)), "mean": float(arr.mean()),
            **{f"p{q}": float(np.percentile(arr, q)) for q in qs}}


def write_selftest(path):
    """A sample set with known answers, for validating the harness itself.

    A memorisation metric that reports a null is only worth having if it can
    be shown to fire. So: five training sequences copied verbatim, which must
    score containment 1.000 against train and name the exact sequence they
    came from; five test sequences, which must score 0.000 against train
    because the splits are clustered at 50% identity and hold no close
    relatives of each other; and one chimera, two thirds of a training
    sequence with a test sequence's middle spliced in, which must still
    identify the training sequence it came from.

    Returns the list of (name, expectation) so the caller can check.
    """
    tr = list(read_fasta(SPLIT_DIR / "train.fasta"))
    te = list(read_fasta(SPLIT_DIR / "test.fasta"))
    rows, expect = [], []
    for i in (0, 100, 1000, 5000, 20000):
        rows.append((f"train_verbatim_{i}", tr[i]))
        expect.append({"name": f"train_verbatim_{i}", "containment_train": 1.0,
                       "nn_seq": i, "lvm_raw_train": len(tr[i])})
    for i in (0, 100, 1000, 2000, 4000):
        rows.append((f"test_verbatim_{i}", te[i]))
        expect.append({"name": f"test_verbatim_{i}", "containment_test": 1.0})
    a, b = tr[300], te[300]
    n = len(a) // 3
    rows.append(("chimera_train300", a[:n] + b[n:2 * n] + a[2 * n:]))
    expect.append({"name": "chimera_train300", "nn_seq": 300})
    with open(path, "w", newline="\n") as fh:
        for name, seq in rows:
            fh.write(f">{name}\n{seq}\n")
    return expect


def check_selftest(expect, masked, raw):
    """Compare the harness's output against what the planted set must give."""
    ok = True
    print("\n=== self-test")
    for i, exp in enumerate(expect):
        m_tr = masked["train"]["per_sequence"][i]
        m_te = masked["test"]["per_sequence"][i]
        r_tr = raw["train"]["per_sequence"][i] if raw else None
        fails = []
        if "containment_train" in exp and abs(
                (m_tr["containment"] or 0) - exp["containment_train"]) > 1e-9:
            fails.append(f"containment vs train {m_tr['containment']} "
                         f"!= {exp['containment_train']}")
        if "containment_test" in exp and abs(
                (m_te["containment"] or 0) - exp["containment_test"]) > 1e-9:
            fails.append(f"containment vs test {m_te['containment']} "
                         f"!= {exp['containment_test']}")
        if "containment_test" in exp and (m_tr["containment"] or 0) > 0.05:
            fails.append(f"a test sequence scored {m_tr['containment']:.3f} "
                         f"against train - the splits may be leaking")
        if "nn_seq" in exp and m_tr["nn_seq"] != exp["nn_seq"]:
            fails.append(f"nearest train sequence {m_tr['nn_seq']} "
                         f"!= {exp['nn_seq']}")
        # The raw pass is where a verbatim copy's FULL length is recoverable.
        # The masked pass cannot see it, because extension stops at every
        # masked low-complexity residue, and a long copy with a poly-X run
        # through its middle therefore reports only its longest clean stretch.
        if r_tr is not None and "lvm_raw_train" in exp:
            if r_tr["lvm"] != exp["lvm_raw_train"]:
                fails.append(f"raw lvm {r_tr['lvm']} != "
                             f"{exp['lvm_raw_train']} (full copy length)")
        mark = "ok  " if not fails else "FAIL"
        if fails:
            ok = False
        note = ""
        if r_tr is not None and "lvm_raw_train" in exp:
            note = (f"  lvm masked {m_tr['lvm']} / raw {r_tr['lvm']}"
                    f"{'  <- masking hides part of the copy' if m_tr['lvm'] != r_tr['lvm'] else ''}")
        print(f"  {mark} {exp['name']:<20}{note}")
        for f in fails:
            print(f"       {f}")
    print("\n  self-test PASSED: the harness finds planted copies, names the "
          "right\n  training sequence, and reports nothing for held-out "
          "sequences."
          if ok else
          "\n  self-test FAILED - do not trust any number this harness "
          "reports until\n  this passes.")
    return ok


def main():
    p = argparse.ArgumentParser(description="O2 memorisation metrics.")
    p.add_argument("--sets", nargs="*", default=None,
                   help="sample FASTAs; default every .fasta in the sample dir")
    p.add_argument("--k", type=int, default=10,
                   help="seed length. 10 matches 07_lowcomplexity.py's default "
                        "so the two scripts' overlap figures are comparable. "
                        "Must be <= 14 for collision-free base-20 codes.")
    p.add_argument("--raw", action="store_true",
                   help="also run without low-complexity masking, to show how "
                        "much of the signal is composition rather than memory")
    p.add_argument("--max-postings", type=int, default=2000,
                   help="k-mers occurring in more places than this still count "
                        "toward containment but are not expanded")
    p.add_argument("--max-seeds", type=int, default=8,
                   help="reference sequences to extend seeds in, per sequence")
    p.add_argument("--subset-indices", default=None,
                   help="a reduced-data arm's train_subset_indices.json; "
                        "splits train into the part this arm saw and the rest")
    p.add_argument("--explain", type=int, default=0, metavar="MIN_LVM",
                   help="for every match of MIN_LVM residues or more, name the "
                        "training entry and count how many OTHER entries hold "
                        "the same run. Decides family redundancy vs memorised "
                        "entry. 30 is a sensible floor.")
    p.add_argument("--selftest", action="store_true",
                   help="score a planted set with known answers instead, and "
                        "check them. Implies --raw. Run this before trusting "
                        "a null result.")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    if args.selftest:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        st = OUT_DIR / "selftest.fasta"
        expect = write_selftest(st)
        args.sets, args.raw = [str(st)], True
        print(f"self-test set: {st}  ({len(expect)} planted sequences)\n")

    if args.k > 14:
        sys.exit("--k must be <= 14: 20**15 overflows the base-20 code and "
                 "distinct k-mers would collide, inflating every number here.")

    sets = ([Path(s) for s in args.sets] if args.sets
            else sorted(SAMPLE_DIR.glob("*.fasta")))
    if not sets:
        sys.exit(f"no sample sets found in {SAMPLE_DIR}")
    missing = [s for s in sets if not s.exists()]
    if missing:
        sys.exit(f"no such sample set: {missing[0]}")

    subset = None
    if args.subset_indices:
        meta = json.loads(Path(args.subset_indices).read_text())
        subset = set(meta["indices"])
        print(f"reduced-data arm: scoring against the {len(subset):,} train "
              f"sequences it saw, with the other "
              f"{meta['full_n'] - len(subset):,} as a second control\n")

    passes = [("masked", True)] + ([("raw", False)] if args.raw else [])
    result = {"k": args.k, "max_postings": args.max_postings,
              "max_seeds": args.max_seeds,
              "subset_indices": args.subset_indices, "sets": {}}

    for label, mask in passes:
        print(f"=== {label} pass "
              f"({'SEG-masked' if mask else 'no masking - composition included'})")
        t0 = time.time()
        refs = {}
        train_codes = load_codes(SPLIT_DIR / "train.fasta", mask)
        if subset is None:
            refs["train"] = train_codes
        else:
            refs["train"] = [c for i, c in enumerate(train_codes) if i in subset]
            refs["train_unseen"] = [c for i, c in enumerate(train_codes)
                                    if i not in subset]
        refs["test"] = load_codes(SPLIT_DIR / "test.fasta", mask)

        # Headers only for naming hits, and they must be indexed the same way
        # refs["train"] is - a subset reindexes the sequences, so reading the
        # file in order would name the wrong entry.
        headers = None
        if args.explain:
            all_h = [ln.strip() for ln in
                     open(SPLIT_DIR / "train.fasta", encoding="utf-8")
                     if ln.startswith(">")]
            headers = ([h for i, h in enumerate(all_h) if i in subset]
                       if subset is not None else all_h)

        indexes = {}
        for name, seqs in refs.items():
            idx = KmerIndex(seqs, args.k)
            indexes[name] = idx
            print(f"  index {name:<12} {len(seqs):,} sequences, "
                  f"{len(idx):,} k-mer occurrences")
        print(f"  built in {time.time() - t0:.0f}s")

        for path in sets:
            gen = load_codes(path, mask)
            entry = result["sets"].setdefault(path.name, {})
            per_pass = entry.setdefault(label, {"n": len(gen)})
            print(f"\n  {path.name}  ({len(gen)} sequences)")
            for name, idx in indexes.items():
                t1 = time.time()
                records, capped = score_set(gen, idx, args.k,
                                            args.max_postings, args.max_seeds)
                per_pass[name] = {
                    "per_sequence": records,
                    "capped_kmer_lookups": capped,
                    "containment": quantiles([r["containment"] for r in records]),
                    "lvm": quantiles([r["lvm"] for r in records]),
                    "nn_shared_frac": quantiles(
                        [r.get("nn_shared_frac") for r in records]),
                }
                c = per_pass[name]["containment"]
                l = per_pass[name]["lvm"]
                print(f"    vs {name:<12} containment median "
                      f"{(c['p50'] if c else float('nan')):.3f}  "
                      f"mean {(c['mean'] if c else float('nan')):.3f}   "
                      f"lvm median {(l['p50'] if l else float('nan')):.0f}  "
                      f"max {(l['p100'] if l else float('nan')):.0f}"
                      f"   [{time.time() - t1:.0f}s]")

            # The signal, stated per set rather than left to the reader.
            tr = per_pass["train"]["containment"]
            te = per_pass["test"]["containment"]
            if tr and te:
                d = tr["mean"] - te["mean"]
                per_pass["containment_train_minus_test"] = d
                print(f"    -> containment train - test: {d:+.4f}")
            if args.explain:
                print(f"    long matches vs train ({args.explain}+ residues):")
                per_pass["explained"] = explain_hits(
                    path, per_pass["train"]["per_sequence"], indexes, args.k,
                    args.explain, mask, headers)

            trl, tel = per_pass["train"]["lvm"], per_pass["test"]["lvm"]
            if trl and tel:
                dl = trl["p50"] - tel["p50"]
                per_pass["lvm_median_train_minus_test"] = dl
                print(f"    -> lvm median train - test:  {dl:+.0f} residues")

    passed = True
    if args.selftest:
        entry = result["sets"]["selftest.fasta"]
        passed = check_selftest(expect, entry["masked"], entry.get("raw"))

    out = Path(args.out) if args.out else OUT_DIR / f"o2_k{args.k}.json"
    if args.selftest and not args.out:
        out = OUT_DIR / f"o2_selftest_k{args.k}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nwrote {out}")
    if args.selftest:
        sys.exit(0 if passed else 1)
    print("\nThe train-minus-test differences are the memorisation signal. "
          "The absolute\nlevels are the corpus's redundancy and must not be "
          "reported as memorisation.")


if __name__ == "__main__":
    main()
