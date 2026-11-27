# SeqGuard

Auditing generative biological-sequence models for memorisation and provenance.
CS320 term project.

Two questions:

1. Does a sequence generator invent new sequences, or reproduce ones it
   memorised during training?
2. Given a sequence, can we tell whether a model generated it?

Only benign, public data is used. See `notes/data_card.md`.

## Setup

Python 3.10 or 3.12 (not 3.14 — PyTorch wheels lag new releases).

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproducing the corpus

The raw Swiss-Prot download is not in git. Fetch it, then run the filter.
All scripts use paths relative to the project root, so run from here.

```bash
mkdir -p data/raw && cd data/raw
curl -O https://ftp.expasy.org/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz
curl -O https://ftp.expasy.org/databases/uniprot/current_release/knowledgebase/complete/reldate.txt
gunzip uniprot_sprot.fasta.gz
cd ../..

python src/01_filter.py
```

`data/processed/corpus.fasta` is committed, so you do not need to rebuild it —
rebuild only to verify. Check the sha256 in the data card matches.

Note: `current_release` now points past 2026_04. To reproduce our exact corpus
you need the archived 2026_04 release.

## Pipeline

| Script | Does | Where |
|---|---|---|
| `src/01_filter.py` | Swiss-Prot → filtered corpus + counts | local |
| `src/02_cluster_split.py` | cluster at 50% identity → frozen train/val/test | Colab |
| `src/tokenizer.py` | shared tokeniser (library, not a step) | local |
| `src/04_ngram_baseline.py` | n-gram reference baseline + split check | local |

`src/02_cluster_split_colab.ipynb` is a thin driver for step 2 — MMseqs2 has
no native Windows build.

### Baseline result

Residue-level n-gram, order and smoothing chosen on validation only, test
scored once. Full sweep in `data/processed/ngram_baseline.json`.

| | perplexity |
|---|---:|
| uniform random | 21.00 |
| train (n=4, k=1.0) | 17.55 |
| validation | 18.00 |
| test | **18.04** |

Test is 2.8% harder than train — the clustered split holds.

Natural protein sequence has an entropy near 4.19 bits/residue, i.e. a
perplexity around 18.2, so a residue-level n-gram recovering ~18 is the
expected result rather than a weak one. Local statistics carry little
information about protein sequence; the structure is long-range. Generator A
should be judged against 18.00, not against 21.

## Ground rules

- The splits, once frozen, do not change. Every result is tied to them.
- The test set is used for nothing except final evaluation.
- Headline numbers are reported over at least three seeds, with uncertainty.
