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

## Splits

Produced by `src/02_cluster_split.py`, run on Colab (MMseqs2 has no Windows
build).

Clustered with MMseqs2 `easy-cluster` at **50% sequence identity**, 80%
coverage, then **whole clusters** assigned to a split — never a random
shuffle of sequences, which would leak homologs across the boundary and
make measured memorisation partly just homology.

**56,535 sequences collapse to 30,891 clusters**, so roughly 45% of the
corpus is homologous to something else in it. That number is the reason the
clustered split was necessary rather than merely tidy.

| Split | Clusters | Sequences | Share |
|---|---:|---:|---:|
| train | 24,712 | 45,461 | 80.4% |
| val | 3,089 | 5,447 | 9.6% |
| test | 3,090 | 5,627 | 10.0% |
| **total** | **30,891** | **56,535** | |

Proportions are set by cluster count, not sequence count, so the sequence
shares land near 80/10/10 rather than exactly on it. Seed 42.

Verified: no accession appears in more than one split, and every corpus
sequence is assigned to exactly one.

sha256:

```
e93bc754737381777855a8e4421174a3250ae4379e1b95d95c44ec9ca260a1de  train.fasta
2f5d309bfe9b907d604469f1cfb80d467a13f09e9e20cfc6993b3a5b53acd829  val.fasta
12ad7e0b6d5353611f2dc9ff3c273830382dcd2a0ba8d6b9280bf49fdbf091fe  test.fasta
```

**These splits are frozen.** Every result in the project is tied to them.
The test set is used only for final evaluation — never for architecture
choices, hyperparameter tuning, or repeated trial and error.
