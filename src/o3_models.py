"""
SeqGuard - Option A Multi-Scale 1D-CNN Provenance Detector.

Maps amino-acid sequences through a shared vocabulary embedding (vocab=24,
d_model=64, padding_idx=0) into 4 parallel 1D-convolutional motif scanners
(kernel widths 3, 5, 9, 15), a width-3 channel mixer, masked global avg + max
pooling (completely invariant to batch <pad> tokens), and a binary classifier
head returning a single raw logit (Real=0, AI=1).

Run directly on a PyTorch environment (e.g., Google Colab) before training to
verify parameter count, shapes, gradient flow, and exact padding invariance:
    python src/o3_models.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer import PAD, Tokenizer


class ChannelLayerNorm1d(nn.Module):
    """Per-position LayerNorm over channel dim of (B, C, L) tensors.

    Unlike BatchNorm1d, normalizing across channels at each position never mixes
    statistics across sequences or depends on batch padding length.
    """

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class MultiScale1DCNN(nn.Module):
    """Inception-style multi-scale 1D-CNN with strict padding masking."""

    def __init__(
        self,
        vocab_size: int = 24,
        pad_id: int = 0,
        d_model: int = 64,
        branch_channels: int = 48,
        kernels: tuple[int, ...] = (3, 5, 9, 15),
        mix_channels: int = 128,
        head_hidden: int = 64,
        emb_dropout: float = 0.1,
        conv_dropout: float = 0.2,
        head_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        for k in kernels:
            if k % 2 == 0:
                raise ValueError(f"kernel sizes must be odd for symmetric padding, got {k}")

        self.pad_id = int(pad_id)
        self.config = {
            "vocab_size": int(vocab_size),
            "pad_id": int(pad_id),
            "d_model": int(d_model),
            "branch_channels": int(branch_channels),
            "kernels": tuple(int(k) for k in kernels),
            "mix_channels": int(mix_channels),
            "head_hidden": int(head_hidden),
            "emb_dropout": float(emb_dropout),
            "conv_dropout": float(conv_dropout),
            "head_dropout": float(head_dropout),
        }

        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=self.pad_id)
        self.emb_drop = nn.Dropout(emb_dropout)

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(d_model, branch_channels, kernel_size=k, padding=k // 2),
                ChannelLayerNorm1d(branch_channels),
                nn.GELU(),
            )
            for k in self.config["kernels"]
        ])

        total_branch_ch = branch_channels * len(self.config["kernels"])
        self.mixer = nn.Sequential(
            nn.Conv1d(total_branch_ch, mix_channels, kernel_size=3, padding=1),
            ChannelLayerNorm1d(mix_channels),
            nn.GELU(),
            nn.Dropout(conv_dropout),
        )

        self.head = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(mix_channels * 2, head_hidden),
            nn.GELU(),
            nn.Dropout(conv_dropout),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass: (B, L) token ids -> (B,) raw logits."""
        mask_bool = input_ids != self.pad_id              # (B, L)
        mask_f = mask_bool.unsqueeze(1)                   # (B, 1, L)

        x = self.emb_drop(self.emb(input_ids)).transpose(1, 2)  # (B, d_model, L)
        mask_f = mask_f.to(dtype=x.dtype)
        x = x * mask_f

        # Mask each branch output before mixer so <pad> positions stay strictly 0
        branch_outs = [branch(x) * mask_f for branch in self.branches]
        h = torch.cat(branch_outs, dim=1)                 # (B, 192, L)
        z = self.mixer(h) * mask_f                        # (B, 128, L)

        # Masked global average pool (divides by true length, not padded width)
        lengths = mask_f.sum(dim=2).clamp(min=1.0)        # (B, 1)
        avg_pool = z.sum(dim=2) / lengths                 # (B, 128)

        # Masked global max pool (ignores <pad> slots completely)
        z_masked = z.masked_fill(~mask_bool.unsqueeze(1), float("-inf"))
        max_pool = z_masked.max(dim=2).values             # (B, 128)
        max_pool = torch.where(
            torch.isfinite(max_pool), max_pool, torch.zeros_like(max_pool)
        )

        feats = torch.cat([avg_pool, max_pool], dim=1)    # (B, 256)
        return self.head(feats).squeeze(-1)               # (B,)


def count_parameters(model: nn.Module) -> int:
    """Total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def encode_sequences_batch(sequences: list[str], tokenizer: Tokenizer) -> torch.Tensor:
    """Encode amino-acid strings (without BOS/EOS) and right-pad with PAD=0."""
    if not sequences:
        raise ValueError("sequences must be non-empty")
    pad_id = tokenizer.stoi[PAD]
    encoded = [tokenizer.encode(s, add_special=False) for s in sequences]
    max_len = max(len(ids) for ids in encoded)
    batch = torch.full((len(encoded), max_len), pad_id, dtype=torch.long)
    for i, ids in enumerate(encoded):
        if ids:
            batch[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return batch


def save_detector(path: str | Path, model: MultiScale1DCNN, extra: dict | None = None) -> Path:
    """Save MultiScale1DCNN weights, architecture config, and metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "multiscale_1d_cnn",
            "config": model.config,
            "model_state": model.state_dict(),
            "extra": extra or {},
        },
        path,
    )
    return path


def load_detector(path: str | Path, map_location: str = "cpu"):
    """Load a saved MultiScale1DCNN checkpoint in eval mode."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    config = dict(ckpt["config"])
    model = MultiScale1DCNN(**config)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tok = Tokenizer("residue")
    if len(tok) != config["vocab_size"]:
        raise ValueError(
            f"checkpoint vocab_size={config['vocab_size']} != tokenizer len={len(tok)}"
        )
    return model, tok, ckpt


# --- self-tests ------------------------------------------------------------

def run_self_tests() -> None:
    """Verify param budget, mixed shapes, exact padding invariance, gradients & I/O."""
    print("running o3_models self-tests...\n", flush=True)
    tok = Tokenizer("residue")
    torch.manual_seed(0)
    model = MultiScale1DCNN(vocab_size=len(tok), pad_id=tok.stoi[PAD])

    # 1. Parameter budget
    n_params = count_parameters(model)
    assert 100_000 <= n_params <= 300_000, f"unexpected param count {n_params}"
    print(f"  [ok] parameter count = {n_params:,}")

    # 2. Mixed-length shape check (very short 3-aa seq + 300-aa seq)
    seqs = ["MKV", "MKVLATGSPL" * 30]
    batch = encode_sequences_batch(seqs, tok)
    assert batch.shape == (2, 300)
    model.eval()
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (2,) and torch.isfinite(logits).all()
    print(f"  [ok] mixed-length batch shape {tuple(batch.shape)} -> logits {tuple(logits.shape)}")

    # 3. Exact padding invariance test (must hold in eval mode!)
    probe_seq = "MKVLATGSPLACDEFGHIKLMNPQRSTVWY"
    base_ids = encode_sequences_batch([probe_seq], tok)
    with torch.no_grad():
        base_logit = model(base_ids)[0]
        for extra_pad in (1, 50, 200):
            padded = torch.cat(
                [base_ids, torch.full((1, extra_pad), tok.stoi[PAD], dtype=torch.long)],
                dim=1,
            )
            pad_logit = model(padded)[0]
            assert torch.allclose(base_logit, pad_logit, atol=1e-5), (
                f"padding invariance failed at +{extra_pad} pads: "
                f"{base_logit.item()} vs {pad_logit.item()}"
            )
        # Also verify inside a mixed batch alongside a much longer sequence
        mixed = encode_sequences_batch([probe_seq, "ACDEFGHIKLMNPQRSTVWY" * 12], tok)
        mixed_logit = model(mixed)[0]
        assert torch.allclose(base_logit, mixed_logit, atol=1e-5), (
            f"batch padding invariance failed: {base_logit.item()} vs {mixed_logit.item()}"
        )
    print("  [ok] test_padding_invariance passed (+1, +50, +200 pads & mixed batch)")

    # 4. Gradient flow across embedding, branches, mixer, and head
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt.zero_grad()
    out = model(encode_sequences_batch(["MKVLATGSPL", "ACDEFGHIKL" * 5], tok))
    loss = nn.functional.binary_cross_entropy_with_logits(
        out, torch.tensor([0.0, 1.0])
    )
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), (
            f"missing or non-finite gradient on {name}"
        )
    assert model.emb.weight.grad.abs().sum().item() > 0
    assert model.branches[0][0].weight.grad.abs().sum().item() > 0
    assert model.mixer[0].weight.grad.abs().sum().item() > 0
    assert model.head[-1].weight.grad.abs().sum().item() > 0
    print("  [ok] finite non-zero gradients across embedding, branches, mixer, and head")

    # 5. Save / load round-trip
    model.eval()
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = save_detector(
            Path(tmpdir) / "best.pt",
            model,
            extra={"temperature": 1.25, "best_epoch": 5},
        )
        reloaded, _, ckpt = load_detector(ckpt_path)
        with torch.no_grad():
            orig = model(batch)
            restored = reloaded(batch)
        assert torch.allclose(orig, restored, atol=1e-6)
        assert ckpt["extra"]["temperature"] == 1.25
    print("  [ok] checkpoint save/load round-trip verified")
    print("\nall o3_models self-tests passed\n", flush=True)


if __name__ == "__main__":
    run_self_tests()
