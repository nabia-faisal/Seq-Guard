"""
SeqGuard - Step 2: cluster the corpus and build train/val/test splits.

Why cluster first. Protein databases are full of homologs - near-identical
sequences from related organisms. A random split puts close relatives of
training sequences into the test set. The memorisation signal Person 2 then
measures would be partly just homology leaking across the split, which makes
the O2 result uninterpretable. So: cluster at sequence identity, then assign
WHOLE CLUSTERS to a split. No cluster is ever divided.

Requires MMseqs2 on PATH (no Windows build - run this in Colab or WSL).

Run from the project root:
    python src/02_cluster_split.py
"""

import json
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

# --- settings --------------------------------------------------------------

IN_FASTA = Path("data/processed/corpus.fasta")
OUT_DIR = Path("data/processed/splits")
WORK_DIR = Path("data/processed/mmseqs_tmp")

# Sequence identity for clustering. 0.5 matches how UniRef50 is built.
# Person 2 can rerun at 0.9 to test how the threshold moves measured
# memorisation - that comparison is a result in its own right.
IDENTITY = 0.5

# Minimum alignment coverage, applied to both sequences.
COVERAGE = 0.8

# Split proportions, by cluster count - not by sequence count, because
# clusters vary in size. Actual sequence proportions will be close but
# not exact, and the real numbers are reported at the end.
RATIOS = {"train": 0.80, "val": 0.10, "test": 0.10}

SEED = 42

# --- helpers ---------------------------------------------------------------

def read_fasta(path):
    header, chunks = None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header, chunks = line, []
            else:
                chunks.append(line)
    if header is not None:
        yield header, "".join(chunks)


def candidate_ids(header):
    """Ids MMseqs2 might have used for this record, best guess first.

    MMseqs2 recognises common database header formats. For a UniProt header
    '>sp|Q60888|10D1B_MOUSE ...' it stores the bare accession 'Q60888', not
    the whole pipe-delimited token. Unrecognised formats keep the first
    whitespace-delimited token instead. Rather than hard-code either
    convention, offer both and let the cluster file decide.
    """
    first = header[1:].split()[0]
    cands = [first]
    parts = first.split("|")
    if len(parts) >= 2 and parts[1]:
        cands.append(parts[1])
    return cands


def run_mmseqs():
    if shutil.which("mmseqs") is None:
        sys.exit(
            "mmseqs not found on PATH.\n"
            "MMseqs2 has no native Windows build - run this in Colab\n"
            "(!apt-get install -y mmseqs2) or under WSL."
        )

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    prefix = WORK_DIR / "clu"

    cmd = [
        "mmseqs", "easy-cluster",
        str(IN_FASTA),
        str(prefix),
        str(WORK_DIR / "tmp"),
        "--min-seq-id", str(IDENTITY),
        "-c", str(COVERAGE),
        "--cov-mode", "0",
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    # easy-cluster writes <prefix>_cluster.tsv: two columns, representative
    # id and member id, one line per member.
    return Path(str(prefix) + "_cluster.tsv")


def load_clusters(tsv_path):
    """Return {representative_id: [member_id, ...]}."""
    clusters = defaultdict(list)
    with open(tsv_path) as fh:
        for line in fh:
            rep, member = line.rstrip("\n").split("\t")
            clusters[rep].append(member)
    return clusters


# --- main ------------------------------------------------------------------

def main():
    if not IN_FASTA.exists():
        sys.exit(f"{IN_FASTA} not found - run src/01_filter.py first.")

    tsv = run_mmseqs()
    clusters = load_clusters(tsv)
    print(f"\n{len(clusters)} clusters from {sum(len(v) for v in clusters.values())} sequences")

    # Shuffle cluster representatives, then slice. Whole clusters only.
    reps = sorted(clusters)             # sort first so the shuffle is reproducible
    random.Random(SEED).shuffle(reps)

    n = len(reps)
    n_train = int(n * RATIOS["train"])
    n_val = int(n * RATIOS["val"])

    assignment = {}
    for rep in reps[:n_train]:
        assignment[rep] = "train"
    for rep in reps[n_train:n_train + n_val]:
        assignment[rep] = "val"
    for rep in reps[n_train + n_val:]:
        assignment[rep] = "test"

    # Map every member sequence to its cluster's split.
    seq_split = {}
    for rep, members in clusters.items():
        split = assignment[rep]
        for m in members:
            seq_split[m] = split

    # Check the ids line up BEFORE writing anything. Getting this wrong
    # silently produces three empty files, which is worse than crashing.
    headers = [h for h, _ in read_fasta(IN_FASTA)]
    matched = sum(1 for h in headers if any(c in seq_split for c in candidate_ids(h)))
    if matched == 0:
        sample_tsv = list(seq_split)[:3]
        sample_fa = [candidate_ids(h) for h in headers[:3]]
        sys.exit(
            "No sequence id from the corpus matches the cluster file.\n"
            f"  cluster file ids: {sample_tsv}\n"
            f"  corpus candidates: {sample_fa}\n"
            "MMseqs2 used an id convention this script does not recognise - "
            "add it to candidate_ids()."
        )
    if matched < len(headers):
        print(f"  note: {len(headers) - matched} of {len(headers)} sequences "
              "are absent from the cluster file")

    # Write the three FASTA files.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    handles = {s: open(OUT_DIR / f"{s}.fasta", "w", newline="\n") for s in RATIOS}
    counts = {s: 0 for s in RATIOS}
    missing = 0

    for header, seq in read_fasta(IN_FASTA):
        split = next((seq_split[c] for c in candidate_ids(header) if c in seq_split), None)
        if split is None:
            missing += 1
            continue
        handles[split].write(header + "\n")
        handles[split].write(seq + "\n")
        counts[split] += 1

    for fh in handles.values():
        fh.close()

    total = sum(counts.values())
    cluster_counts = {s: sum(1 for v in assignment.values() if v == s) for s in RATIOS}

    report = {
        "settings": {
            "identity": IDENTITY,
            "coverage": COVERAGE,
            "ratios": RATIOS,
            "seed": SEED,
        },
        "clusters_total": len(clusters),
        "clusters_per_split": cluster_counts,
        "sequences_per_split": counts,
        "sequences_total": total,
        "sequences_unassigned": missing,
    }
    with open(OUT_DIR / "split_report.json", "w", newline="\n") as fh:
        json.dump(report, fh, indent=2)

    print()
    for s in ("train", "val", "test"):
        pct = 100 * counts[s] / total if total else 0
        print(f"  {s:<6} {cluster_counts[s]:>7} clusters   {counts[s]:>7} sequences  ({pct:4.1f}%)")
    print(f"\n  unassigned {missing}")
    if missing:
        print("  WARNING: sequences missing from the cluster file - investigate before continuing.")
    print(f"\nwrote {OUT_DIR}/train.fasta, val.fasta, test.fasta, split_report.json")


if __name__ == "__main__":
    main()
