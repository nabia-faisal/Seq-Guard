"""
SeqGuard - Step 3: the shared tokeniser.

Every model in this project - both generators, the detector, the n-gram
baseline - encodes sequences through this module. If two of us tokenise
differently, our numbers stop being comparable, so this file is frozen once
the vocabularies are committed.

Two modes:

  residue   One amino acid per token. 20 symbols plus specials. This is what
            ESM and ProtT5 do, which keeps our memorisation numbers
            comparable to the published probe.

  kmer      Non-overlapping k-residue tokens. Shorter sequences, much larger
            and rarer vocabulary. This is NOT an alternative default - it is
            the second arm of an experiment: does tokenisation granularity
            change how much a model memorises? Memorisation is known to
            track token rarity, so there is a mechanism to predict, not just
            a difference to observe.

Non-overlapping, not sliding. Overlapping k-mers cannot be decoded back into
a single sequence, and a generator has to be able to emit text.

This is a library, not a pipeline step - every model imports it. Run it
directly to build, save and self-test both vocabularies:
    python src/tokenizer.py
"""

import json
from itertools import product
from pathlib import Path

VOCAB_DIR = Path("data/processed/vocab")

# The 20 standard amino acids, sorted so the vocabulary is byte-identical
# on every machine. Do not reorder - the integer ids are baked into every
# trained checkpoint.
AMINO_ACIDS = sorted("ACDEFGHIKLMNPQRSTVWY")

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]   # ids 0,1,2,3 - PAD must stay 0


class Tokenizer:
    """Maps between amino-acid strings and integer ids."""

    def __init__(self, mode="residue", k=3):
        if mode not in ("residue", "kmer"):
            raise ValueError(f"mode must be 'residue' or 'kmer', got {mode!r}")
        if mode == "kmer" and k < 2:
            raise ValueError("k must be at least 2 in kmer mode")

        self.mode = mode
        self.k = 1 if mode == "residue" else k
        self.tokens = SPECIALS + self._build_tokens()
        self.stoi = {t: i for i, t in enumerate(self.tokens)}
        self.itos = {i: t for t, i in self.stoi.items()}

    def _build_tokens(self):
        """All tokens of length 1..k.

        Lengths below k are needed because a sequence whose length is not a
        multiple of k leaves a short tail. Including them means every
        sequence tiles exactly and decode is lossless.
        """
        out = []
        for length in range(1, self.k + 1):
            out.extend("".join(p) for p in product(AMINO_ACIDS, repeat=length))
        return out

    # --- core ------------------------------------------------------------

    def split(self, seq):
        """Sequence -> list of token strings. Non-overlapping."""
        if self.k == 1:
            return list(seq)
        return [seq[i:i + self.k] for i in range(0, len(seq), self.k)]

    def encode(self, seq, add_special=True):
        """Sequence -> list of ids.

        BOS and EOS are not decoration. A generator needs EOS to learn where
        to stop; without it every sample runs to the length cap and the
        detector can separate real from generated on length alone, which
        looks like a result and is not one.
        """
        ids = [self.stoi.get(tok, self.stoi[UNK]) for tok in self.split(seq)]
        if add_special:
            ids = [self.stoi[BOS]] + ids + [self.stoi[EOS]]
        return ids

    def decode(self, ids, strip_special=True):
        """Ids -> sequence. Lossless inverse of encode."""
        toks = [self.itos[i] for i in ids]
        if strip_special:
            toks = [t for t in toks if t not in SPECIALS]
        return "".join(toks)

    # --- persistence ------------------------------------------------------

    @property
    def name(self):
        return "residue" if self.mode == "residue" else f"kmer{self.k}"

    def save(self, directory=VOCAB_DIR):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"vocab_{self.name}.json"
        with open(path, "w", newline="\n") as fh:
            json.dump({"mode": self.mode, "k": self.k, "tokens": self.tokens}, fh)
        return path

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        tok = cls(mode=d["mode"], k=d["k"])
        if tok.tokens != d["tokens"]:
            raise ValueError(
                f"{path} does not match a freshly built vocabulary. "
                "Someone changed the token order - every trained checkpoint "
                "is now invalid."
            )
        return tok

    def __len__(self):
        return len(self.tokens)

    def __repr__(self):
        return f"Tokenizer(mode={self.mode!r}, k={self.k}, vocab={len(self)})"


# --- self-test -------------------------------------------------------------

def _selftest(tok):
    """Round-trip every corpus sequence we can reach, or a few by hand."""
    samples = [
        "MKVLAT",                      # multiple of 2 and 3
        "MKVLATT",                     # leaves a tail in kmer mode
        "M",                           # shortest possible
        "ACDEFGHIKLMNPQRSTVWY" * 3,    # every residue
    ]
    corpus = Path("data/processed/corpus.fasta")
    if corpus.exists():
        seqs, cur = [], []
        with open(corpus) as fh:
            for line in fh:
                if line.startswith(">"):
                    if cur:
                        seqs.append("".join(cur))
                        cur = []
                    if len(seqs) >= 200:
                        break
                else:
                    cur.append(line.strip())
        samples.extend(seqs)

    for s in samples:
        if tok.decode(tok.encode(s)) != s:
            raise AssertionError(f"round-trip failed in {tok.name} on {s[:40]}...")

    ids = tok.encode("MKVLAT")
    assert ids[0] == tok.stoi[BOS] and ids[-1] == tok.stoi[EOS], "specials missing"
    assert tok.stoi[PAD] == 0, "PAD must be id 0"
    print(f"  {tok.name:<8} vocab {len(tok):>5}   round-trip ok on {len(samples)} sequences")


def main():
    print("building vocabularies\n")
    for tok in (Tokenizer("residue"), Tokenizer("kmer", k=3)):
        _selftest(tok)
        path = tok.save()
        print(f"           wrote {path}\n")

    # Confirm the saved files reload to exactly the same thing.
    for name in ("residue", "kmer3"):
        Tokenizer.load(VOCAB_DIR / f"vocab_{name}.json")
    print("reload check ok - vocabularies are frozen, commit them")


if __name__ == "__main__":
    main()
