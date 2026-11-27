# SeqGuard data card

## Source

| | |
|---|---|
| Database | UniProtKB/Swiss-Prot (manually reviewed section) |
| Release | **2026_04**, dated 04-Nov-2026 |
| Downloaded | 2026-11-27 |
| Mirror | ftp.expasy.org |
| Licence | CC BY 4.0 |

Raw file: `uniprot_sprot.fasta.gz`, 93,867,502 bytes
sha256 `ee99d69f61547d4730fb5e3f71fa574447fbf51f7e841704a3b0f18b98321ac5`

Swiss-Prot updates on a rolling cycle. Always cite the release — "Swiss-Prot"
alone is not reproducible.

## Filters

Applied in order by `src/01_filter.py`.

| Step | Removed | Remaining |
|---|---:|---:|
| Starting point | — | 576,073 |
| Organism not on allowlist | 486,454 | 89,619 |
| Length outside 50–500 residues | 31,946 | 57,673 |
| Non-standard residues (X B Z U O) | 100 | 57,573 |
| Exact duplicate sequence | 1,038 | 56,535 |
| **Final corpus** | | **56,535** |

Zero records lacked an `OX=` taxid field.

## Organism allowlist

An allowlist, not a pathogen blocklist. A blocklist cannot be shown to be
complete; an allowlist can be checked by anyone against the corpus.

| Organism | Taxid | Sequences |
|---|---:|---:|
| Homo sapiens | 9606 | 12,182 |
| Arabidopsis thaliana | 3702 | 10,912 |
| Mus musculus | 10090 | 9,862 |
| Rattus norvegicus | 10116 | 4,758 |
| Saccharomyces cerevisiae S288C | 559292 | 4,293 |
| Escherichia coli K-12 | 83333 | 3,711 |
| Bacillus subtilis 168 | 224308 | 3,679 |
| Caenorhabditis elegans | 6239 | 2,854 |
| Danio rerio | 7955 | 2,220 |
| Drosophila melanogaster | 7227 | 2,064 |

## Output

`data/processed/corpus.fasta` — 56,535 sequences, 22,335,014 bytes (LF line endings)
sha256 `f06ea3cae66342e0edf13362d237cb4857bb0d7def540d8209d5763e6888403c`

`data/processed/filter_counts.json` — machine-readable version of the counts above.

Line endings are LF, enforced by `.gitattributes`. A CRLF copy has the
same sequences but a different hash.

**Check this hash before using the corpus.** If it does not match, you are not
working on the frozen dataset and your numbers are not comparable.

## Still to come

Splits are not yet made. They will be produced by clustering at sequence
identity and assigning whole clusters to train/validation/test — never a
random shuffle, which would leak homologs across the split and contaminate
the memorisation measurements.
