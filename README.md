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

| Script | Does |
|---|---|
| `src/01_filter.py` | Swiss-Prot → filtered corpus + counts |

## Who does what

See the work-division document. In short: Person 1 builds the corpus,
tokeniser, n-gram baseline and generator A, then integrates at the end;
Person 2 owns the diffusion generator and the memorisation auditor;
Person 3 owns the provenance detector and the evaluation harness.

## Ground rules

- The splits, once frozen, do not change. Every result is tied to them.
- The test set is used for nothing except final evaluation.
- Headline numbers are reported over at least three seeds, with uncertainty.
