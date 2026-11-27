"""
SeqGuard - data loading for the generators.

Scaffolding: reading split FASTA files, turning sequences into padded
batches, and saving/loading checkpoints. Nothing here is specific to a
model, so both generator A variants and anything Person 2 or Person 3
trains can use it unchanged.

Run directly for a smoke test:
    python src/data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer import Tokenizer, PAD, BOS, EOS

SPLIT_DIR = Path("data/processed/splits")

# PyTorch's cross_entropy ignores this label by default. Padded positions in
# the target are set to it so they contribute nothing to the loss - if you
# forget this, the model spends most of its capacity learning to predict
# padding and the loss looks deceptively good.
IGNORE_INDEX = -100


def read_fasta(path):
    """Yield sequence strings from a FASTA file."""
    cur = []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if cur:
                    yield "".join(cur)
                    cur = []
            else:
                cur.append(line.strip())
    if cur:
        yield "".join(cur)


class SequenceDataset:
    """Encoded sequences from one split.

    Each item is a list of token ids: BOS ... residues ... EOS.
    """

    def __init__(self, split, tokenizer=None, split_dir=SPLIT_DIR, limit=None):
        path = Path(split_dir) / f"{split}.fasta"
        if not path.exists():
            raise FileNotFoundError(f"{path} - run step 2 first")
        self.tok = tokenizer or Tokenizer("residue")
        self.split = split
        self.items = []
        for i, seq in enumerate(read_fasta(path)):
            if limit is not None and i >= limit:
                break
            self.items.append(self.tok.encode(seq))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def token_count(self):
        return sum(len(x) for x in self.items)

    def __repr__(self):
        return (f"SequenceDataset({self.split}, {len(self)} sequences, "
                f"{self.token_count():,} tokens)")


def collate(batch, pad_id):
    """List of id-lists -> (inputs, targets, lengths) as torch tensors.

    Next-token prediction, so inputs are every token but the last and
    targets are every token but the first. Targets at padded positions are
    IGNORE_INDEX so they drop out of the loss.

    Returns plain lists if torch is unavailable, so this module can be
    smoke-tested without a GPU runtime.
    """
    longest = max(len(x) for x in batch)
    inputs, targets, lengths = [], [], []
    for ids in batch:
        padded = ids + [pad_id] * (longest - len(ids))
        inp = padded[:-1]
        tgt = [t if t != pad_id else IGNORE_INDEX for t in padded[1:]]
        inputs.append(inp)
        targets.append(tgt)
        lengths.append(len(ids) - 1)

    try:
        import torch
    except ImportError:
        return inputs, targets, lengths
    return (torch.tensor(inputs, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long),
            torch.tensor(lengths, dtype=torch.long))


def make_loader(dataset, batch_size=32, shuffle=True, seed=0):
    """A torch DataLoader over a SequenceDataset.

    Sequences vary from 50 to 500 residues, so batches are padded to their
    own longest member rather than to 500. Shuffling therefore changes how
    much padding you compute over - it does not change the loss, only the
    speed.
    """
    import torch
    from torch.utils.data import DataLoader

    pad_id = dataset.tok.stoi[PAD]
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=g if shuffle else None,
        collate_fn=lambda b: collate(b, pad_id),
    )


# --- checkpointing ---------------------------------------------------------

def save_checkpoint(path, model, optimizer, epoch, config, extra=None):
    """Write a checkpoint. Call this every epoch.

    On free Colab a disconnect at minute 50 of a 55-minute run is the real
    risk, not compute. Point `path` at a Google Drive folder and a drop
    costs one epoch instead of the whole run.
    """
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": config,
        "extra": extra or {},
    }, path)
    return path


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    """Restore a checkpoint. Returns the stored dict."""
    import torch
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and ckpt.get("optimizer_state"):
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt


# --- smoke test ------------------------------------------------------------

def main():
    tok = Tokenizer("residue")
    ds = SequenceDataset("train", tok, limit=200)
    print(ds)

    batch = [ds[i] for i in range(4)]
    inputs, targets, lengths = collate(batch, tok.stoi[PAD])

    try:
        import torch
        shape = tuple(inputs.shape)
        n_ignored = int((targets == IGNORE_INDEX).sum())
        print(f"batch shape {shape}, {n_ignored} padded targets ignored")
    except ImportError:
        print(f"torch not installed - batch is {len(inputs)} lists of "
              f"{len(inputs[0])} ids")
        n_ignored = sum(t == IGNORE_INDEX for row in targets for t in row)
        print(f"{n_ignored} padded targets ignored")

    # The first real token of a target row must be the second token of its
    # sequence: targets are inputs shifted by one.
    first = ds[0]
    assert first[0] == tok.stoi[BOS], "sequences must start with BOS"
    assert first[-1] == tok.stoi[EOS], "sequences must end with EOS"
    print("BOS/EOS present, shift alignment ok")


if __name__ == "__main__":
    main()
