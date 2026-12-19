# 01. Dataset and Baseline
*Owner: Person 1.* The frozen SeqGuard protein corpus — source, filtering, clustered splits and tokeniser — and the n-gram reference perplexity every generator is judged against.

## Summary

- Corpus: **56,535 sequences** from UniProtKB/Swiss-Prot release **2026_04**, restricted to a 10-organism allowlist, 50–500 residues, standard residues only, exact duplicates removed.
- Splits are **cluster-based, not random**: MMseqs2 at 50% sequence identity, whole clusters assigned to one split, so homologs cannot leak across the boundary and inflate measured memorisation.
- 56,535 sequences collapse to **30,891 clusters** — roughly 45% of the corpus is homologous to something else in it, which is why the clustered split was necessary rather than merely tidy.
- Frozen sizes: train 45,461 / val 5,447 / test 5,627 sequences, each released with a sha256.
- n-gram reference baseline (order 4, add-1): **test perplexity 18.04**, val 18.00, train 17.55, against 21.00 for uniform random.
- Generator A and B are judged against **18.00**, not against 21: natural protein sequence sits near 4.19 bits/residue (perplexity ≈ 18.2), so a residue-level n-gram recovering ~18 is the expected result. On test the reference is 18.04; the generators' test figures are in chapters 02 and 03.

## Method

**Source.** UniProtKB/Swiss-Prot (manually reviewed section), release 2026_04 dated 04-Nov-2026, mirror ftp.expasy.org, licence CC BY 4.0. Raw file `uniprot_sprot.fasta.gz`, 93,867,502 bytes, sha256 `ee99d69f61547d4730fb5e3f71fa574447fbf51f7e841704a3b0f18b98321ac5`. Swiss-Prot updates on a rolling cycle, so the release must always be cited — "Swiss-Prot" alone is not reproducible.

**Safety scope.** Organism selection is an **allowlist, not a pathogen blocklist**: a blocklist cannot be shown to be complete, an allowlist can be checked by anyone against the corpus. Only benign, public model organisms are included.

**Filtering** (`../src/01_filter.py`, applied in order): organism allowlist, length 50–500 residues, rejection of non-standard residues (X B Z U O), exact duplicate removal. Zero records lacked an `OX=` taxid field.

**Clustering and splits** (`../src/02_cluster_split.py`, run on Colab because MMseqs2 has no Windows build): MMseqs2 `easy-cluster` at 50% sequence identity and 80% coverage, then whole clusters assigned to train/val/test at ratios 0.8/0.1/0.1 by **cluster count**, seed 42 — hence sequence shares near 80/10/10 rather than exactly on it. Verified: no accession appears in more than one split, and every corpus sequence is assigned to exactly one.

**Tokeniser** (`../src/tokenizer.py`, a shared library imported by both generators, the detector and the baseline; frozen once the vocabularies were committed). Two modes:

- `residue` — one amino acid per token; 24-token vocabulary (20 residues plus `<pad> <bos> <eos> <unk>`, ids 0–3, PAD fixed at 0). The default, and what every reported result uses.
- `kmer` — non-overlapping 3-residue tokens, 8,424-token vocabulary. Not an alternative default but the second arm of a tokenisation-granularity experiment, since memorisation tracks token rarity. Non-overlapping rather than sliding, because overlapping k-mers cannot be decoded back into a single sequence.

**Baseline** (`../src/04_ngram_baseline.py`): residue-level n-gram with add-k smoothing. Orders 2–5 and k in {0.01, 0.1, 1.0} swept on validation only; test scored once, after the choice was locked.

## Results

Filtering:

| Step | Removed | Remaining |
|---|---:|---:|
| Starting point | — | 576,073 |
| Organism not on allowlist | 486,454 | 89,619 |
| Length outside 50–500 residues | 31,946 | 57,673 |
| Non-standard residues (X B Z U O) | 100 | 57,573 |
| Exact duplicate sequence | 1,038 | 56,535 |
| **Final corpus** | | **56,535** |

Organism allowlist:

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

Frozen splits (50% identity, 80% coverage, seed 42):

| Split | Clusters | Sequences | Share |
|---|---:|---:|---:|
| train | 24,712 | 45,461 | 80.4% |
| val | 3,089 | 5,447 | 9.6% |
| test | 3,090 | 5,627 | 10.0% |
| **total** | **30,891** | **56,535** | |

sha256 of the frozen artefacts (LF line endings, enforced by `.gitattributes`; a CRLF copy has the same sequences but a different hash):

```
f06ea3cae66342e0edf13362d237cb4857bb0d7def540d8209d5763e6888403c  corpus.fasta  (22,335,014 bytes)
e93bc754737381777855a8e4421174a3250ae4379e1b95d95c44ec9ca260a1de  splits/train.fasta
2f5d309bfe9b907d604469f1cfb80d467a13f09e9e20cfc6993b3a5b53acd829  splits/val.fasta
12ad7e0b6d5353611f2dc9ff3c273830382dcd2a0ba8d6b9280bf49fdbf091fe  splits/test.fasta
```

**Check these hashes before using the corpus.** If they do not match, you are not working on the frozen dataset and your numbers are not comparable.

n-gram reference baseline (order 4, k = 1.0, selected on validation):

| | perplexity |
|---|---:|
| uniform random | 21.00 |
| train | 17.55 |
| validation | 18.00 |
| test | **18.04** |

Test is 2.8% harder than train (+0.483 perplexity) — the expected direction on a clustered split, and the check that the split holds. Order 5 overfits sharply (train 14.05, val 25.72 at k = 0.01), hence order 4.

## Limitations

- Ten model organisms only; nothing here generalises to the full protein universe. The allowlist is a safety decision, not a sampling decision.
- Duplicate removal is byte-level. Near-duplicates survive by design and are handled by the clustered split, not the filter.
- Homology leakage is removed at 50% identity; homologs below that threshold can still span splits.
- Sequence shares are approximately, not exactly, 80/10/10, because clusters rather than sequences are allocated.
- The splits are **frozen**: every result in the project is tied to them, and the test set is used only for final evaluation — never for architecture choices or hyperparameter tuning.
- Reproducing the exact corpus needs the archived 2026_04 release; `current_release` now points past it.

## Reproduce

```bash
mkdir -p data/raw && cd data/raw
curl -O https://ftp.expasy.org/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz
curl -O https://ftp.expasy.org/databases/uniprot/current_release/knowledgebase/complete/reldate.txt
gunzip uniprot_sprot.fasta.gz
cd ../..

python src/01_filter.py          # corpus.fasta + filter_counts.json
python src/02_cluster_split.py   # Colab: MMseqs2 has no Windows build
python src/tokenizer.py          # build and self-test both vocabularies
python src/04_ngram_baseline.py  # baseline sweep + split sanity check
```

`data/processed/corpus.fasta` and the splits are committed, so rebuilding is only needed to verify.

## Files

| File | Description |
|---|---|
| `../src/01_filter.py` | Swiss-Prot FASTA to filtered corpus plus machine-readable counts |
| `../src/02_cluster_split.py` | MMseqs2 clustering at 50% identity and the frozen cluster-level split |
| `../src/02_cluster_split_colab.ipynb` | Thin Colab driver for the step above |
| `../src/tokenizer.py` | Shared residue and k-mer tokeniser; frozen, imported by every model |
| `../src/04_ngram_baseline.py` | n-gram reference baseline and clustered-split check |
| `../data/processed/corpus.fasta` | The frozen 56,535-sequence corpus |
| `../data/processed/filter_counts.json` | Per-step filter counts and per-organism totals |
| `../data/processed/splits/` | Frozen `train/val/test.fasta`, `clusters.tsv`, `split_report.json` |
| `../data/processed/vocab/` | Committed `vocab_residue.json` (24 tokens) and `vocab_kmer3.json` (8,424 tokens) |
| `../data/processed/ngram_baseline.json` | Full order/smoothing sweep and the single locked test score |

Next: [02_generator_a.md](02_generator_a.md), [03_generator_b.md](03_generator_b.md), [04_memorisation_audit.md](04_memorisation_audit.md), [05_provenance_detector.md](05_provenance_detector.md).
