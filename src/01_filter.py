"""
SeqGuard - Step 1: build the working corpus from Swiss-Prot.

Reads the raw Swiss-Prot FASTA, keeps only sequences that pass four tests,
and writes the survivors plus a count of what each test removed.

Run from the project root:
    python src/01_filter.py
"""

import json
from pathlib import Path

# --- settings (change these here, not in the code below) -------------------

IN_FASTA = Path("data/raw/uniprot_sprot.fasta")
OUT_FASTA = Path("data/processed/corpus.fasta")
OUT_COUNTS = Path("data/processed/filter_counts.json")

MIN_LEN = 50
MAX_LEN = 500

DROP_DUPLICATES = True

# The 20 standard amino acids. Anything else (X B Z U O) means the sequence
# has ambiguous or non-standard residues, so we drop it.
STANDARD = set("ACDEFGHIKLMNPQRSTVWY")

# Allowlist of model organisms, by NCBI taxonomy ID.
# An allowlist is used rather than a pathogen blocklist because an allowlist
# can be verified: every sequence in the corpus came from one of these.
ALLOWED = {
    9606:   "Homo sapiens",
    10090:  "Mus musculus",
    10116:  "Rattus norvegicus",
    559292: "Saccharomyces cerevisiae S288C",
    83333:  "Escherichia coli K-12",
    3702:   "Arabidopsis thaliana",
    7227:   "Drosophila melanogaster",
    6239:   "Caenorhabditis elegans",
    7955:   "Danio rerio",
    224308: "Bacillus subtilis 168",
}

# --- helpers ---------------------------------------------------------------

def parse_taxid(header):
    """Pull the OX= field out of a Swiss-Prot FASTA header.

    Header looks like:
    >sp|P12345|AATM_RABIT Aspartate ... OS=Oryctolagus cuniculus OX=9986 GN=GOT2 PE=1 SV=2

    Returns the taxid as an int, or None if the header has no OX= field.
    """
    marker = " OX="
    start = header.find(marker)
    if start == -1:
        return None
    start += len(marker)
    end = start
    while end < len(header) and header[end].isdigit():
        end += 1
    if end == start:
        return None
    return int(header[start:end])


def read_fasta(path):
    """Yield (header, sequence) pairs.

    Sequences in FASTA are wrapped over several lines, so lines are
    accumulated until the next '>' is seen.
    """
    header = None
    chunks = []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header = line
                chunks = []
            else:
                chunks.append(line)
    if header is not None:
        yield header, "".join(chunks)


# --- main ------------------------------------------------------------------

def main():
    OUT_FASTA.parent.mkdir(parents=True, exist_ok=True)

    counts = {
        "total_read": 0,
        "dropped_no_taxid": 0,
        "dropped_not_allowed": 0,
        "dropped_length": 0,
        "dropped_nonstandard": 0,
        "dropped_duplicate": 0,
        "kept": 0,
    }
    per_organism = {name: 0 for name in ALLOWED.values()}
    seen = set()

    with open(OUT_FASTA, "w", newline="\n") as out:
        for header, seq in read_fasta(IN_FASTA):
            counts["total_read"] += 1

            taxid = parse_taxid(header)
            if taxid is None:
                counts["dropped_no_taxid"] += 1
                continue
            if taxid not in ALLOWED:
                counts["dropped_not_allowed"] += 1
                continue

            if not (MIN_LEN <= len(seq) <= MAX_LEN):
                counts["dropped_length"] += 1
                continue

            if not set(seq) <= STANDARD:
                counts["dropped_nonstandard"] += 1
                continue

            if DROP_DUPLICATES:
                if seq in seen:
                    counts["dropped_duplicate"] += 1
                    continue
                seen.add(seq)

            out.write(header + "\n")
            out.write(seq + "\n")
            counts["kept"] += 1
            per_organism[ALLOWED[taxid]] += 1

    report = {
        "settings": {
            "min_len": MIN_LEN,
            "max_len": MAX_LEN,
            "drop_duplicates": DROP_DUPLICATES,
            "allowed_taxids": {str(k): v for k, v in ALLOWED.items()},
        },
        "counts": counts,
        "per_organism": per_organism,
    }

    with open(OUT_COUNTS, "w", newline="\n") as fh:
        json.dump(report, fh, indent=2)

    print(f"read    {counts['total_read']:>8}")
    print(f"kept    {counts['kept']:>8}")
    print()
    for name, n in sorted(per_organism.items(), key=lambda kv: -kv[1]):
        flag = "   <-- CHECK: taxid may be wrong" if n == 0 else ""
        print(f"  {name:<32} {n:>7}{flag}")
    print()
    print(f"wrote {OUT_FASTA}")
    print(f"wrote {OUT_COUNTS}")


if __name__ == "__main__":
    main()
