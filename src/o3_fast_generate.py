"""
SeqGuard - fast, mathematically exact batched Generator A sampler for 1:1 scaling.

Computes the exact maximum per-generator sample count `N` such that a 70/15/15
AI split allows a strict 1:1 Real:AI ratio across BOTH `filtered` and `crop128`
modes in `train`, `val`, and `test` without exceeding any frozen Real split pool
(`N = 16,000` per generator -> `32,000` pooled -> `22,400 / 4,800 / 4,800`).

Sampling is accelerated cleanly without changing the mathematical distribution:
  - SeqGuardLSTM        : carries hidden state `(h, c)` across steps (1 token/step).
  - SeqGuardTransformer : caches per-layer K/V tensors in float32 across steps
                          and attends single-query against cached keys `0..step_i`.

Before generating any samples, `verify_exact_equivalence` asserts on a test
batch that the fast cached forward path matches `model(full_prefix)[:, -1, :]`
within `< 1e-4` max absolute logit difference.

Pure-Python capacity planning & manifest verification (runs locally without torch):
    python src/o3_fast_generate.py --plan-only

Full Colab GPU generation (requires Git LFS checkpoints pulled):
    python src/o3_fast_generate.py --arch both --out-dir /content/drive/MyDrive/SeqGuard_O3/samples_16k
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from o3_data import (
    VALID_SPLITS,
    apply_length_mode,
    build_or_load_split_manifest,
    get_ai_split_indices,
    load_real_sequences,
    read_fasta_records,
    read_fasta_sequences,
)
from tokenizer import BOS, EOS, PAD, SPECIALS, Tokenizer

DEFAULT_CHECKPOINTS = {
    "transformer": Path("models/transformer_seed0/best.pt"),
    "lstm": Path("models/lstm_seed0/best.pt"),
}
HEADLINE_1K_PATHS = {
    "transformer": Path("data/processed/samples/transformer_t1.0_seed0.fasta"),
    "lstm": Path("data/processed/samples/lstm_t1.0_seed0.fasta"),
}
DEFAULT_OUT_DIR = Path("data/processed/samples_16k")
MIN_VALID_CKPT_BYTES = 100_000


def stream_seed(seed: int, arch: str, temperature: float, top_k: int | None, which: str = "") -> int:
    """Reproducible CRC32 stream seed matching `src/generate.py`."""
    key = (
        f"{seed}|{arch}|{temperature!r}|{top_k!r}"
        + (f"|{which}" if which else "")
    ).encode("utf-8")
    return (zlib.crc32(key) ^ (int(seed) * 2654435761)) % (2 ** 31 - 1)


def compute_max_balanced_n(
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    n_generators: int = 2,
    round_to: int = 1000,
) -> dict:
    """Compute maximum per-generator N so pooled 70/15/15 fits 1:1 in filtered & crop128.

    Reads only sequence counts from frozen Real splits (passing allow_test=True
    solely for capacity arithmetic on split lengths, never inspecting sequences).
    """
    test_frac = round(1.0 - train_frac - val_frac, 6)
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and 0 < test_frac < 1):
        raise ValueError("split fractions must be strictly positive and sum to 1.0")

    split_fracs = {"train": train_frac, "val": val_frac, "test": test_frac}
    real_counts: dict[str, dict[str, int]] = {}
    constraints: list[dict] = []

    for split in VALID_SPLITS:
        real_counts[split] = {}
        frac = split_fracs[split]
        for mode in ("filtered", "crop128"):
            # Capacity check only: count Real split sizes without touching content
            cnt = len(load_real_sequences(split, length_mode=mode, allow_test=True))
            real_counts[split][mode] = cnt
            max_n = int(math.floor(cnt / (n_generators * frac)))
            constraints.append({
                "split": split,
                "mode": mode,
                "real_pool": cnt,
                "frac": frac,
                "max_n_per_gen": max_n,
            })

    binding = min(constraints, key=lambda c: c["max_n_per_gen"])
    exact_max_n = int(binding["max_n_per_gen"])
    if round_to > 1:
        recommended_n = max(round_to, (exact_max_n // round_to) * round_to)
    else:
        recommended_n = exact_max_n

    n_train = int(round(recommended_n * train_frac))
    n_val = int(round(recommended_n * val_frac))
    n_test = recommended_n - n_train - n_val
    per_gen_splits = {"train": n_train, "val": n_val, "test": n_test}
    pooled_splits = {k: v * n_generators for k, v in per_gen_splits.items()}

    for split in VALID_SPLITS:
        for mode in ("filtered", "crop128"):
            if pooled_splits[split] > real_counts[split][mode]:
                raise RuntimeError(
                    f"Capacity check failed: pooled {split}={pooled_splits[split]} "
                    f"> real {mode}={real_counts[split][mode]}"
                )

    return {
        "train_frac": train_frac,
        "val_frac": val_frac,
        "test_frac": test_frac,
        "n_generators": n_generators,
        "round_to": round_to,
        "real_counts": real_counts,
        "constraints": constraints,
        "binding_constraint": binding,
        "exact_max_n_per_gen": exact_max_n,
        "recommended_n_per_gen": recommended_n,
        "recommended_n_pooled": recommended_n * n_generators,
        "per_gen_splits": per_gen_splits,
        "pooled_splits": pooled_splits,
    }


def print_capacity_plan(plan: dict) -> None:
    """Print a clean capacity summary table verifying 1:1 balance feasibility."""
    print("O3 Scaling Capacity Plan (70/15/15 split, strict 1:1 Real:AI balance):\n")
    print(f"  Exact mathematical ceiling : {plan['exact_max_n_per_gen']:,} / generator "
          f"(binding: {plan['binding_constraint']['split']} {plan['binding_constraint']['mode']} "
          f"= {plan['binding_constraint']['real_pool']:,} Real)")
    print(f"  Recommended clean N        : {plan['recommended_n_per_gen']:,} / generator "
          f"({plan['recommended_n_pooled']:,} pooled)\n")

    header = f"  {'split':<7} {'per_gen_ai':>11} {'pooled_ai':>10} {'real_filt':>10} {'real_crop128':>13} {'1:1_fit':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for split in VALID_SPLITS:
        pg = plan["per_gen_splits"][split]
        pl = plan["pooled_splits"][split]
        rf = plan["real_counts"][split]["filtered"]
        rc = plan["real_counts"][split]["crop128"]
        ok = "OK" if (pl <= rf and pl <= rc) else "FAIL"
        print(f"  {split:<7} {pg:>11,} {pl:>10,} {rf:>10,} {rc:>13,} {ok:>8}")
    print()


def _assert_valid_checkpoint(ckpt_path: Path) -> None:
    """Fail loudly if a model checkpoint is missing or is still an unpulled Git LFS pointer."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    size = ckpt_path.stat().st_size
    if size < MIN_VALID_CKPT_BYTES:
        head = ""
        try:
            head = ckpt_path.read_text(encoding="utf-8", errors="ignore")[:120].strip()
        except OSError:
            pass
        raise RuntimeError(
            f"Checkpoint {ckpt_path} is only {size} bytes (looks like a Git LFS pointer: {head!r}). "
            f'Run `git lfs pull --include="{ckpt_path.as_posix()}"` before sampling.'
        )


def _step_logits_cached(model, arch: str, token_ids, step_i: int, state, cap: int):
    """Single-step cached forward pass for LSTM or Transformer. Returns (logits_b_nout, new_state)."""
    import torch.nn.functional as F

    if arch == "lstm":
        h = model.drop(model.tok_emb(token_ids))
        out, new_state = model.lstm(h, state)
        logits = model.head(model.ln_f(model.drop(out)))[:, -1, :]
        return logits, new_state

    if arch == "transformer":
        import torch

        b = token_ids.size(0)
        if state is None:
            n_layers = len(model.blocks)
            n_heads = model.blocks[0].attn.n_heads
            head_dim = model.blocks[0].attn.head_dim
            k_cache = [
                torch.empty((b, n_heads, cap, head_dim), dtype=torch.float32, device=token_ids.device)
                for _ in range(n_layers)
            ]
            v_cache = [
                torch.empty((b, n_heads, cap, head_dim), dtype=torch.float32, device=token_ids.device)
                for _ in range(n_layers)
            ]
            state = (k_cache, v_cache)

        k_cache, v_cache = state
        pos = torch.tensor([step_i], dtype=torch.long, device=token_ids.device)
        h = model.drop(model.tok_emb(token_ids) + model.pos_emb(pos)[None, :, :])

        for layer_idx, block in enumerate(model.blocks):
            attn = block.attn
            ln1_h = block.ln1(h)
            c = ln1_h.size(-1)
            q, k, v = attn.qkv(ln1_h).split(c, dim=2)
            q = q.view(b, 1, attn.n_heads, attn.head_dim).transpose(1, 2)
            k = k.view(b, 1, attn.n_heads, attn.head_dim).transpose(1, 2)
            v = v.view(b, 1, attn.n_heads, attn.head_dim).transpose(1, 2)

            k_cache[layer_idx][:, :, step_i : step_i + 1, :] = k
            v_cache[layer_idx][:, :, step_i : step_i + 1, :] = v
            k_so_far = k_cache[layer_idx][:, :, : step_i + 1, :]
            v_so_far = v_cache[layer_idx][:, :, : step_i + 1, :]

            # Single query at step_i attends over all cached keys 0..step_i -> is_causal=False
            attn_out = F.scaled_dot_product_attention(
                q, k_so_far, v_so_far, is_causal=False, dropout_p=0.0
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(b, 1, c)
            h = h + attn.resid_dropout(attn.proj(attn_out))
            h = h + block.ff(block.ln2(h))

        logits = model.head(model.ln_f(h))[:, -1, :]
        return logits, state

    raise ValueError(f"Unsupported architecture for fast sampling: {arch!r}")


def _run_equivalence_loop(model, arch: str, tokens, steps: int) -> float:
    """Compare full-prefix `model(x)[:, -1, :]` against single-step cached forward pass."""
    import torch

    max_diff = 0.0
    state = None
    with torch.no_grad():
        for i in range(steps):
            ref_logits = model(tokens[:, : i + 1])[:, -1, :]
            fast_logits, state = _step_logits_cached(
                model, arch, tokens[:, i : i + 1], step_i=i, state=state, cap=steps
            )
            diff = float((ref_logits - fast_logits).abs().max().item())
            if diff > max_diff:
                max_diff = diff
    return max_diff


def verify_exact_equivalence(model, tokenizer: Tokenizer, device, steps: int = 25) -> float:
    """Assert fast cached logits match full-prefix `model(x)[:, -1, :]` in strict fp32 and live GPU mode."""
    import torch

    model.eval()
    model.to(device)
    arch = getattr(model, "arch", "unknown")
    bos_id = tokenizer.stoi[BOS]

    torch.manual_seed(0)
    residues = torch.randint(4, len(tokenizer), (4, steps - 1), device=device)
    bos_col = torch.full((4, 1), bos_id, dtype=torch.long, device=device)
    tokens = torch.cat([bos_col, residues], dim=1)  # (4, steps)

    # 1. Strict IEEE fp32 check (disable TF32 & cuDNN fused RNN kernels that drift ~1e-3 by sequence length)
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_cudnn_enabled = torch.backends.cudnn.enabled
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if arch == "lstm":
            torch.backends.cudnn.enabled = False
        strict_diff = _run_equivalence_loop(model, arch, tokens, steps)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cudnn.enabled = prev_cudnn_enabled

    if strict_diff >= 1e-4:
        raise AssertionError(
            f"{arch} fast cached sampler diverged in strict fp32 check: max_abs_diff={strict_diff:.2e}"
        )

    # 2. Live runtime check (allows ~1e-3 cuDNN/TF32 GEMM rounding while catching real bugs)
    live_diff = _run_equivalence_loop(model, arch, tokens, steps)
    if live_diff >= 5e-3:
        raise AssertionError(
            f"{arch} fast cached sampler diverged in live runtime check: max_abs_diff={live_diff:.2e}"
        )

    print(
        f"  [ok] {arch} exact equivalence verified "
        f"(steps={steps}, strict_fp32_diff={strict_diff:.2e}, live_diff={live_diff:.2e})",
        flush=True,
    )
    return strict_diff


def sample_fast(
    model,
    tokenizer: Tokenizer,
    n: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    max_new: int = 500,
    batch_size: int = 512,
    device: str = "cpu",
    seed: int | None = 100,
    which: str = "_scale16k",
) -> list[dict]:
    """Draw `n` ancestral samples using exact cached state with clean batch progress."""
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(Path(__file__).parent))
    from output_space import build_index_maps

    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    model.eval()
    model.to(device)
    arch = getattr(model, "arch", "unknown")

    gen = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(stream_seed(seed, arch, temperature, top_k, which))

    _, out_to_vocab = build_index_maps(tokenizer)
    out_to_vocab = out_to_vocab.to(device)
    bos_id = tokenizer.stoi[BOS]
    eos_id = tokenizer.stoi[EOS]
    pad_id = tokenizer.stoi[PAD]
    cap = min(max_new, getattr(model, "max_len", max_new + 1) - 1)

    results: list[dict] = []
    n_batches = (n + batch_size - 1) // batch_size
    t0 = time.perf_counter()

    with torch.no_grad():
        for batch_idx in range(n_batches):
            b = min(batch_size, n - len(results))
            tb = time.perf_counter()
            cur_tok = torch.full((b, 1), bos_id, dtype=torch.long, device=device)
            done = torch.zeros(b, dtype=torch.bool, device=device)
            emitted = torch.full((b, cap), pad_id, dtype=torch.long, device=device)
            state = None
            steps_run = 0

            for step_i in range(cap):
                logits, state = _step_logits_cached(
                    model, arch, cur_tok, step_i=step_i, state=state, cap=cap
                )
                logits = logits / temperature
                if top_k is not None:
                    kth = logits.topk(min(top_k, logits.size(-1)), dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                probs = F.softmax(logits, dim=-1)
                out_ids = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)

                next_ids = out_to_vocab[out_ids]
                next_ids = torch.where(done, torch.full_like(next_ids, pad_id), next_ids)
                emitted[:, step_i] = next_ids
                cur_tok = next_ids[:, None]
                done = done | next_ids.eq(eos_id)
                steps_run = step_i + 1

                if step_i % 10 == 0 or step_i == cap - 1:
                    if int(done.sum()) == b:
                        break

            for row in emitted[:, :steps_run].tolist():
                terminated = eos_id in row
                ids = row[: row.index(eos_id)] if terminated else [i for i in row if i != pad_id]
                seq = tokenizer.decode(ids)
                results.append({
                    "seq": seq,
                    "length": len(seq),
                    "terminated": terminated,
                    "temperature": temperature,
                    "top_k": top_k,
                    "seed": seed,
                })

            done_total = len(results)
            el = time.perf_counter() - t0
            eta = (el / done_total) * (n - done_total) if done_total else 0.0
            print(
                f"  batch {batch_idx + 1}/{n_batches} done  {done_total:,}/{n:,} sequences  "
                f"({time.perf_counter() - tb:.1f}s batch, {el:.1f}s total"
                + (f", ~{eta:.0f}s left)" if done_total < n else ")"),
                flush=True,
            )

    return results[:n]


def check_samples(samples: list[dict], tokenizer: Tokenizer) -> dict:
    """Validate legal residues and compute length/termination/uniqueness summary."""
    allowed = {t for t in tokenizer.tokens if t not in SPECIALS}
    illegal: set[str] = set()
    specials: list[str] = []
    for s in samples:
        illegal |= set(s["seq"]) - allowed
        if any(sp in s["seq"] for sp in SPECIALS):
            specials.append(s["seq"][:40])

    lengths = sorted(s["length"] for s in samples)
    n = len(lengths)
    n_term = sum(1 for s in samples if s["terminated"])
    stats = {
        "n": n,
        "terminated": n_term,
        "terminated_frac": n_term / max(n, 1),
        "length_min": lengths[0] if n else 0,
        "length_median": lengths[n // 2] if n else 0,
        "length_mean": sum(lengths) / max(n, 1),
        "length_max": lengths[-1] if n else 0,
        "illegal_chars": sorted(illegal),
        "special_token_text": specials[:3],
        "n_unique": len({s["seq"] for s in samples}),
    }
    assert not illegal, f"illegal characters in generated sequences: {sorted(illegal)}"
    assert not specials, f"special-token text leaked into sequences: {specials[:3]}"
    return stats


def write_samples(samples: list[dict], stats: dict, path: Path, meta: dict) -> tuple[Path, Path]:
    """Write FASTA + sidecar JSON in `src/generate.py`'s exact format (UTF-8, LF)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tag = meta["tag"]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for i, s in enumerate(samples, 1):
            fh.write(
                f">{tag}_{i:05d} temperature={s['temperature']} "
                f"seed={s['seed']} top_k={s['top_k']} "
                f"length={s['length']} terminated={int(s['terminated'])}\n"
            )
            for j in range(0, len(s["seq"]), 60):
                fh.write(s["seq"][j : j + 60] + "\n")

    side = path.with_suffix(".json")
    with open(side, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({**meta, "stats": stats}, fh, indent=2)
        fh.write("\n")
    return path, side


def _sample_filename(arch: str, which: str, temperature: float, seed: int, top_k: int | None) -> str:
    tag = f"{arch}{which}_t{temperature}_seed{seed}"
    if top_k is not None:
        tag += f"_topk{top_k}"
    return f"{tag}.fasta"


def _post_generation_audit(
    fasta_path: Path,
    arch: str,
    manifest: dict,
    plan: dict,
) -> None:
    """Verify 1:1 capacity and check exact overlap against Stage 1's 1k sample file."""
    seqs = read_fasta_sequences(fasta_path)
    ref_1k = HEADLINE_1K_PATHS.get(arch)
    overlap_1k = 0
    if ref_1k is not None and ref_1k.exists():
        overlap_1k = len(set(seqs) & set(read_fasta_sequences(ref_1k)))

    print(f"  overlap with Stage 1 1k set ({ref_1k.name if ref_1k else 'n/a'}): {overlap_1k}")
    print(f"  per-split surviving AI vs. Real capacity ({arch}):")
    for split in VALID_SPLITS:
        idx = get_ai_split_indices(len(seqs), split=split, manifest=manifest)
        raw_split = [seqs[i] for i in idx]
        filt_ai = len(apply_length_mode(raw_split, "filtered"))
        crop_ai = len(apply_length_mode(raw_split, "crop128"))
        # Pooled upper bound check assumes equal or smaller partner; check per-gen <= real/2 as well
        rf = plan["real_counts"][split]["filtered"]
        rc = plan["real_counts"][split]["crop128"]
        assert filt_ai * 2 <= rf + max(0, rf // 20) and filt_ai <= rf, f"{arch} {split} filtered overflow"
        assert crop_ai * 2 <= rc + max(0, rc // 20) and crop_ai <= rc, f"{arch} {split} crop128 overflow"
        print(
            f"    {split:<6}: raw={len(raw_split):,} | "
            f"filtered={filt_ai:,} (Real pool={rf:,}) | "
            f"crop128={crop_ai:,} (Real pool={rc:,})"
        )


def _run_generation_for_arch(
    arch: str,
    n: int,
    temperature: float,
    top_k: int | None,
    max_new: int,
    batch_size: int,
    seed: int,
    which: str,
    device_arg: str,
    out_dir: Path,
    force: bool,
    manifest: dict,
    plan: dict,
) -> Path:
    import torch

    sys.path.insert(0, str(Path(__file__).parent))
    from generators import load_generator

    ckpt_path = DEFAULT_CHECKPOINTS[arch]
    fname = _sample_filename(arch, which, temperature, seed, top_k)
    out_path = out_dir / fname
    side_path = out_path.with_suffix(".json")

    if out_path.exists() and side_path.exists() and not force:
        existing = read_fasta_records(out_path)
        if len(existing) == n:
            print(f"[{arch}] found existing complete {out_path} ({n:,} seqs) — skipping (pass --force to overwrite)")
            _post_generation_audit(out_path, arch, manifest, plan)
            return out_path

    _assert_valid_checkpoint(ckpt_path)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_arg == "auto"
        else torch.device(device_arg)
    )

    model, tok, ckpt = load_generator(str(ckpt_path), map_location=device)
    print(
        f"\n[{arch}] loaded {ckpt_path} (epoch {ckpt['epoch']}, {model.n_params():,} params) on {device}",
        flush=True,
    )
    max_diff = verify_exact_equivalence(model, tok, device=device, steps=25)

    print(
        f"[{arch}] sampling {n:,} sequences (temp={temperature}, top_k={top_k}, "
        f"seed={seed}, which={which!r}, batch_size={batch_size})...",
        flush=True,
    )
    samples = sample_fast(
        model=model,
        tokenizer=tok,
        n=n,
        temperature=temperature,
        top_k=top_k,
        max_new=max_new,
        batch_size=batch_size,
        device=device,
        seed=seed,
        which=which,
    )
    stats = check_samples(samples, tok)
    tag = out_path.stem
    meta = {
        "tag": tag,
        "arch": arch,
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": ckpt["epoch"],
        "tokenizer": tok.name,
        "temperature": temperature,
        "top_k": top_k,
        "seed": seed,
        "which": which,
        "stream_seed": stream_seed(seed, arch, temperature, top_k, which),
        "max_new": max_new,
        "n_requested": n,
        "equivalence_max_abs_diff": max_diff,
        "model_config": ckpt["config"],
    }
    fasta, side = write_samples(samples, stats, out_path, meta)

    print(
        f"[{arch}] done -> {fasta.name} | terminated={stats['terminated']}/{stats['n']} "
        f"({stats['terminated_frac']:.1%}) | len min/med/mean/max="
        f"{stats['length_min']}/{stats['length_median']}/{stats['length_mean']:.1f}/{stats['length_max']} | "
        f"unique={stats['n_unique']:,}/{stats['n']:,}",
        flush=True,
    )
    _post_generation_audit(fasta, arch, manifest, plan)
    return fasta


def main() -> None:
    p = argparse.ArgumentParser(
        description="Compute max 1:1 70/15/15 sample capacity and generate fast cached Generator A samples."
    )
    p.add_argument("--arch", choices=("both", "transformer", "lstm"), default="both")
    p.add_argument("--n", type=int, default=None, help="samples per generator (default: auto max clean 1,000-multiple)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--max-new", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--which", default="_scale16k")
    p.add_argument("--device", default="auto")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--force", action="store_true", help="regenerate even if FASTA already exists with N records")
    p.add_argument(
        "--plan-only",
        action="store_true",
        help="run capacity check and validate 70/15/15 manifest only (no PyTorch import)",
    )
    args = p.parse_args()

    plan = compute_max_balanced_n(train_frac=0.70, val_frac=0.15, n_generators=2, round_to=1000)
    print_capacity_plan(plan)

    n = int(args.n) if args.n is not None else int(plan["recommended_n_per_gen"])
    if args.n is None and n != 16000:
        raise RuntimeError(f"Expected recommended_n=16000 from frozen splits, got {n}")

    # Verify/create exact 70/15/15 split manifest matching N
    if args.plan_only:
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_manifest = Path(tmpdir) / f"o3_splits_{n // 1000}k.json"
            manifest = build_or_load_split_manifest(
                path=tmp_manifest, n_samples=n, train_frac=0.70, val_frac=0.15, seed=42
            )
            counts = {k: len(manifest["splits"][k]) for k in VALID_SPLITS}
            print(f"[plan-only] dry-checked 70/15/15 manifest for n={n:,}: {counts}")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / f"o3_splits_{n // 1000}k.json"
    manifest = build_or_load_split_manifest(
        path=manifest_path, n_samples=n, train_frac=0.70, val_frac=0.15, seed=42
    )
    print(f"Split manifest ready: {manifest_path} ({ {k: len(manifest['splits'][k]) for k in VALID_SPLITS} })")

    arches = ("transformer", "lstm") if args.arch == "both" else (args.arch,)
    generated_paths: list[Path] = []
    for arch in arches:
        fasta_path = _run_generation_for_arch(
            arch=arch,
            n=n,
            temperature=args.temperature,
            top_k=args.top_k,
            max_new=args.max_new,
            batch_size=args.batch_size,
            seed=args.seed,
            which=args.which,
            device_arg=args.device,
            out_dir=args.out_dir,
            force=args.force,
            manifest=manifest,
            plan=plan,
        )
        generated_paths.append(fasta_path)

    # Pooled final strict 1:1 verification when both generators were produced
    if len(generated_paths) == 2:
        print("\nPooled 1:1 Final Check (Transformer + LSTM):")
        for split in VALID_SPLITS:
            pooled_raw = []
            for p_fasta in generated_paths:
                seqs = read_fasta_sequences(p_fasta)
                idx = get_ai_split_indices(len(seqs), split=split, manifest=manifest)
                pooled_raw.extend(seqs[i] for i in idx)
            filt_ai = len(apply_length_mode(pooled_raw, "filtered"))
            crop_ai = len(apply_length_mode(pooled_raw, "crop128"))
            rf = plan["real_counts"][split]["filtered"]
            rc = plan["real_counts"][split]["crop128"]
            assert filt_ai <= rf, f"Pooled {split} filtered AI ({filt_ai}) > Real ({rf})"
            assert crop_ai <= rc, f"Pooled {split} crop128 AI ({crop_ai}) > Real ({rc})"
            print(
                f"  {split:<6}: pooled_raw={len(pooled_raw):,} | "
                f"filtered {filt_ai:,}/{rf:,} (1:1 OK) | "
                f"crop128 {crop_ai:,}/{rc:,} (1:1 OK)"
            )


if __name__ == "__main__":
    main()
