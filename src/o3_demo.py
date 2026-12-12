"""
SeqGuard - Live Passive Provenance Detector Demo (Objective O3).

Screens arbitrary amino-acid sequences using the winning Frozen ESM-2 (8M)
MLP probe (`0.954` locked-test AUROC, `ECE = 0.011`) with zero generator
cooperation. Supports instant showcase mode (including a live 20% BLOSUM62
conservative evasion test), single-sequence + live perturbation scoring, batch
FASTA screening, and an interactive REPL for viva demonstrations.

Local pure-Python self-test (no PyTorch required):
    python src/o3_demo.py --self-test

Colab / GPU showcase & interactive modes:
    python src/o3_demo.py --showcase
    python src/o3_demo.py --seq "MKVLAT..." --perturb blosum62 --level 0.20
    python src/o3_demo.py --fasta path/to/proteins.fasta --limit 20
    python src/o3_demo.py --interactive
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from eval_harness import apply_temperature_scaling
from o3_data import SAMPLE_REGISTRY, apply_length_mode, load_real_sequences, read_fasta_records, read_fasta_sequences
from o3_perturb import perturb_sequences, sequence_identity
from tokenizer import AMINO_ACIDS

AA_SET = set(AMINO_ACIDS)
REPO_DEFAULT_CKPT = Path("models/o3/esm2_mlp_pooled_filtered_scale16k_seed0.pt")
DRIVE_DEFAULT_CKPT = Path(
    "/content/drive/MyDrive/SeqGuard_O3/checkpoints_16k/esm2_mlp_pooled_filtered_scale16k_seed0/best.pt"
)


def sanitize_sequence(raw: str) -> str:
    """Normalize pasted sequence text or single-record FASTA into an uppercase AA string."""
    lines = []
    for line in str(raw).splitlines():
        s = line.strip()
        if not s or s.startswith(">"):
            continue
        lines.append(s)
    cleaned = "".join("".join(lines).split()).upper()
    if not cleaned:
        raise ValueError("Input sequence is empty after removing FASTA headers and whitespace.")
    return cleaned


def resolve_checkpoint_path(ckpt_arg: str | Path | None = None) -> Path:
    """Find the ESM-2 MLP checkpoint from explicit path, repo bundle, or Google Drive."""
    if ckpt_arg is not None:
        p = Path(ckpt_arg)
        if not p.exists():
            raise FileNotFoundError(f"Specified checkpoint not found: {p}")
        return p
    for candidate in (REPO_DEFAULT_CKPT, DRIVE_DEFAULT_CKPT):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No ESM-2 MLP probe checkpoint found. Checked:\n"
        f"  1. Repo bundle : {REPO_DEFAULT_CKPT}\n"
        f"  2. Colab Drive : {DRIVE_DEFAULT_CKPT}\n"
        "Pass `--ckpt <path>` or mount Google Drive with your saved `checkpoints_16k` weights."
    )


def _load_esm_probe_module():
    spec = importlib.util.spec_from_file_location(
        "o3_esm_probe_mod", Path(__file__).parent / "10_o3_esm_probe.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _classify_score(prob_ai: float, thr_fpr5: float) -> tuple[str, str]:
    bal = "AI-GENERATED" if prob_ai >= 0.50 else "NATURAL (REAL)"
    if prob_ai >= thr_fpr5:
        strict = "FLAGGED AS AI (exceeds 5%-FPR cutoff)"
    elif prob_ai >= 0.50:
        strict = "BORDERLINE (AI >= 0.50, below 5%-FPR cutoff)"
    else:
        strict = "CLEAR (NATURAL)"
    return bal, strict


def _length_warning(length: int) -> str | None:
    if length < 50:
        return f"short fragment ({length} aa < 50; outside filtered training range)"
    if length >= 500:
        return f"length >= 500 ({length} aa; check for generator cap hits)"
    return None


def _prob_bar(prob_ai: float, width: int = 24) -> str:
    filled = int(round(min(max(prob_ai, 0.0), 1.0) * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def format_verdict_card(label: str, seq: str, res: dict, extra_note: str | None = None) -> str:
    """Render a clean human-readable screening card for one protein sequence."""
    preview = f"{seq[:24]}...{seq[-12:]}" if len(seq) > 40 else seq
    lines = [
        f"+-- {label} --",
        f"| Sequence   : {preview}  (len={res['length']} aa, std AA={res['valid_aa_frac']:.1%})",
        f"| P(AI)      : {res['prob_ai'] * 100:5.1f}%  {_prob_bar(res['prob_ai'])}  (logit={res['raw_logit']:+.3f})",
        f"| Balanced   : {res['verdict_balanced']} (cutoff=0.500)",
        f"| Biosecurity: {res['verdict_strict_fpr5']} (5%-FPR cutoff={res['threshold_fpr5']:.3f})",
    ]
    if res["length_warning"]:
        lines.append(f"| Note       : {res['length_warning']}")
    if extra_note:
        lines.append(f"| Context    : {extra_note}")
    lines.append("+" + "-" * 64)
    return "\n".join(lines)


class ProvenanceDetector:
    """Frozen ESM-2 (8M) + calibrated MLP probe for real-time protein provenance screening."""

    def __init__(self, ckpt_path: str | Path | None = None, device: str = "auto") -> None:
        import torch

        self.ckpt_path = resolve_checkpoint_path(ckpt_path)
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else torch.device(device)
        )
        esm_mod = _load_esm_probe_module()
        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)

        self.esm_model_name = ckpt.get("esm_model", esm_mod.ESM_MODEL_NAME)
        self.extractor = esm_mod.ESM2FeatureExtractor(self.esm_model_name, device=self.device)
        self.probe = esm_mod.MLPProbe(in_dim=int(ckpt["in_dim"]), hidden=128, dropout=0.3).to(self.device)
        self.probe.load_state_dict(ckpt["model_state"])
        self.probe.eval()

        self.mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
        scale = np.asarray(ckpt["scaler_scale"], dtype=np.float32)
        self.scale = np.where(scale == 0, 1.0, scale)
        self.temperature = float(ckpt.get("temperature", 1.0))
        self.threshold_fpr5 = float(ckpt.get("threshold_fpr5", 0.5))

    def score_sequences(self, sequences: list[str], batch_size: int = 32) -> list[dict]:
        """Score a batch of raw sequences and return calibrated predictions + metadata."""
        import torch

        cleaned = [sanitize_sequence(s) for s in sequences]
        feats = self.extractor.encode_sequences(cleaned, batch_size=batch_size, show_progress=False)
        Z = ((feats - self.mean) / self.scale).astype(np.float32)

        outs = []
        with torch.no_grad():
            for start in range(0, len(Z), 512):
                xb = torch.from_numpy(Z[start : start + 512]).to(self.device)
                outs.append(self.probe(xb).detach().cpu().numpy())
        raw_logits = np.concatenate(outs, axis=0).astype(np.float64)
        probs = apply_temperature_scaling(raw_logits, self.temperature)

        results = []
        for seq, logit, prob in zip(cleaned, raw_logits, probs):
            p = float(prob)
            bal, strict = _classify_score(p, self.threshold_fpr5)
            valid_frac = sum(1 for c in seq if c in AA_SET) / max(len(seq), 1)
            results.append({
                "length": len(seq),
                "valid_aa_frac": float(valid_frac),
                "length_warning": _length_warning(len(seq)),
                "raw_logit": float(logit),
                "prob_ai": p,
                "verdict_balanced": bal,
                "verdict_strict_fpr5": strict,
                "threshold_fpr5": self.threshold_fpr5,
            })
        return results


def _pick_showcase_examples() -> list[tuple[str, str, str]]:
    """Select 2 unseen Real (test.fasta) + 2 unseen AI (Generator A) filtered examples."""
    real_test = load_real_sequences("test", length_mode="filtered", allow_test=True)
    real_mid = [s for s in real_test if 150 <= len(s) <= 320]
    r1 = real_mid[10] if len(real_mid) > 10 else real_test[0]
    r2 = real_mid[250] if len(real_mid) > 250 else real_test[1]

    t_seqs = apply_length_mode(read_fasta_sequences(SAMPLE_REGISTRY["transformer"]), "filtered")
    l_seqs = apply_length_mode(read_fasta_sequences(SAMPLE_REGISTRY["lstm"]), "filtered")
    t1 = next((s for s in t_seqs if 150 <= len(s) <= 300), t_seqs[0])
    l1 = next((s for s in l_seqs if 150 <= len(s) <= 300), l_seqs[0])

    return [
        ("Real Natural #1 (Swiss-Prot test.fasta)", r1, "True class: REAL"),
        ("Real Natural #2 (Swiss-Prot test.fasta)", r2, "True class: REAL"),
        ("AI Transformer (seed=0, filtered)", t1, "True class: AI (Generator A Transformer)"),
        ("AI LSTM (seed=0, filtered)", l1, "True class: AI (Generator A LSTM)"),
    ]


def _maybe_perturb(seq: str, perturb: str, level: float, seed: int) -> tuple[str, str]:
    if perturb == "none":
        return seq, "unmodified"
    mutated = perturb_sequences([seq], kind=perturb, level=level, seed=seed)[0]
    if perturb in ("random", "blosum62"):
        ident = sequence_identity(seq, mutated)
        return mutated, f"{perturb} ({level:.0%} edits -> {ident:.1%} identity)"
    return mutated, f"{perturb} (keep {level:.0%} -> {len(seq)}->{len(mutated)} aa)"


def run_showcase(detector: ProvenanceDetector, seed: int = 0) -> None:
    examples = _pick_showcase_examples()
    seqs = [item[1] for item in examples]
    trans_seq = examples[2][1]
    mut_seq, mut_desc = _maybe_perturb(trans_seq, "blosum62", 0.20, seed=seed)

    scored = detector.score_sequences(seqs + [mut_seq])
    print("\n=== SeqGuard Live Provenance Detector Showcase (Frozen ESM-2 8M MLP) ===")
    print(f"Checkpoint: {detector.ckpt_path} | T={detector.temperature:.3f} | 5%-FPR cutoff={detector.threshold_fpr5:.3f}\n")
    for (title, seq, truth), res in zip(examples, scored[:-1]):
        print(format_verdict_card(title, seq, res, extra_note=truth))

    print("\n--- Live Evasion Stress Demo (Same Transformer AI Protein, 20% BLOSUM62 Swapped) ---")
    print(format_verdict_card("AI Transformer + BLOSUM62 Evader", mut_seq, scored[-1], extra_note=mut_desc))


def run_fasta_mode(detector: ProvenanceDetector, fasta_path: Path, limit: int, json_out: Path | None) -> None:
    records = read_fasta_records(fasta_path)
    if limit > 0:
        records = records[:limit]
    if not records:
        raise ValueError(f"No FASTA records found in {fasta_path}")

    headers = [h.split()[0][:36] for h, _ in records]
    seqs = [s for _, s in records]
    scored = detector.score_sequences(seqs)

    n_bal = sum(1 for r in scored if r["prob_ai"] >= 0.50)
    n_strict = sum(1 for r in scored if r["prob_ai"] >= r["threshold_fpr5"])
    print(f"\nScreened {len(scored)} sequence(s) from {fasta_path}:")
    print(f"  Balanced AI (>=0.50): {n_bal}/{len(scored)} ({n_bal / len(scored):.1%})")
    print(f"  Strict AI   (>={detector.threshold_fpr5:.3f}): {n_strict}/{len(scored)} ({n_strict / len(scored):.1%})\n")
    print(f"{'ID':<36} {'Len':>5} {'P(AI)':>8} {'Strict Biosecurity Verdict'}")
    print("-" * 82)
    for h, r in zip(headers, scored):
        print(f"{h:<36} {r['length']:>5} {r['prob_ai'] * 100:>7.1f}% {r['verdict_strict_fpr5']}")

    if json_out is not None:
        payload = [
            {"header": h, **r} for h, r in zip(headers, scored)
        ]
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report -> {json_out}")


def run_interactive(detector: ProvenanceDetector, seed: int = 0) -> None:
    print("\n=== SeqGuard Interactive Provenance REPL ===")
    print("Paste an amino-acid sequence to score it.")
    print("Optional live evasion commands on the last sequence:")
    print("  blosum <pct>   (e.g. 'blosum 20' -> 20% BLOSUM62 swaps)")
    print("  random <pct>   (e.g. 'random 20' -> 20% random swaps)")
    print("  trunc  <pct>   (e.g. 'trunc 50'  -> keep first 50%)")
    print("Type 'quit' to exit.\n")

    last_seq: str | None = None
    while True:
        try:
            raw = input("seq> ").strip()
        except EOFError:
            break
        if not raw:
            continue
        low = raw.lower()
        if low in ("q", "quit", "exit"):
            break

        parts = low.split()
        note: str | None = None
        if len(parts) == 2 and parts[0] in ("blosum", "random", "trunc"):
            if last_seq is None:
                print("Enter a sequence first before running an evasion attack.\n")
                continue
            pct = float(parts[1]) / 100.0
            kind = "blosum62" if parts[0] == "blosum" else ("random" if parts[0] == "random" else "trunc_c")
            seq, note = _maybe_perturb(last_seq, kind, pct, seed=seed)
            label = f"Attacked ({parts[0]} {parts[1]}%)"
        else:
            seq = sanitize_sequence(raw)
            last_seq = seq
            label = "Input Sequence"

        res = detector.score_sequences([seq])[0]
        print(format_verdict_card(label, seq, res, extra_note=note) + "\n")


def _run_self_test() -> None:
    print("running o3_demo pure-Python self-tests (no PyTorch)...\n")

    s = sanitize_sequence(">demo_seq header\nmkvl at\ngspl\n")
    assert s == "MKVLATGSPL", f"unexpected sanitized sequence: {s!r}"
    assert _classify_score(0.90, 0.75)[1].startswith("FLAGGED")
    assert _classify_score(0.60, 0.75)[1].startswith("BORDERLINE")
    assert _classify_score(0.20, 0.75)[1].startswith("CLEAR")
    assert _length_warning(30) is not None and _length_warning(200) is None and _length_warning(500) is not None

    mock_res = {
        "length": len(s),
        "valid_aa_frac": 1.0,
        "length_warning": _length_warning(len(s)),
        "raw_logit": 1.85,
        "prob_ai": 0.864,
        "verdict_balanced": "AI-GENERATED",
        "verdict_strict_fpr5": "FLAGGED AS AI (exceeds 5%-FPR cutoff)",
        "threshold_fpr5": 0.75,
    }
    card = format_verdict_card("Mock Probe", s, mock_res)
    assert "86.4%" in card and "FLAGGED AS AI" in card
    print(card + "\n")

    ex = _pick_showcase_examples()
    assert len(ex) == 4 and all(50 <= len(seq) <= 499 for _, seq, _ in ex)
    mut, desc = _maybe_perturb(ex[2][1], "blosum62", 0.20, seed=0)
    assert len(mut) == len(ex[2][1]) and "blosum62" in desc
    print(f"  [ok] showcase loader & live perturbation verified ({desc})")
    print("\nall o3_demo self-tests passed")


def main() -> None:
    ap = argparse.ArgumentParser(description="SeqGuard Live O3 Provenance Detector Demo")
    ap.add_argument("--ckpt", type=Path, default=None, help="ESM-2 MLP checkpoint path")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--showcase", action="store_true", help="Run built-in Real + AI + BLOSUM62 showcase")
    ap.add_argument("--seq", type=str, default=None, help="Score a single amino-acid sequence")
    ap.add_argument("--perturb", choices=("none", "random", "blosum62", "trunc_c"), default="none")
    ap.add_argument("--level", type=float, default=0.20, help="Perturbation rate or keep fraction")
    ap.add_argument("--fasta", type=Path, default=None, help="Batch-screen a FASTA file")
    ap.add_argument("--limit", type=int, default=20, help="Max sequences to screen from --fasta (0=all)")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON output for --fasta mode")
    ap.add_argument("--interactive", action="store_true", help="Interactive viva REPL")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--self-test", action="store_true", help="Run pure-Python self-tests without PyTorch")
    args = ap.parse_args()

    if args.self_test:
        _run_self_test()
        return

    detector = ProvenanceDetector(ckpt_path=args.ckpt, device=args.device)
    if args.seq is not None:
        base_seq = sanitize_sequence(args.seq)
        scored = detector.score_sequences([base_seq])[0]
        print(format_verdict_card("Input Sequence", base_seq, scored))
        if args.perturb != "none":
            mut_seq, desc = _maybe_perturb(base_seq, args.perturb, args.level, seed=args.seed)
            mut_res = detector.score_sequences([mut_seq])[0]
            print("\n" + format_verdict_card("Perturbed Sequence", mut_seq, mut_res, extra_note=desc))
        return

    if args.fasta is not None:
        run_fasta_mode(detector, args.fasta, limit=args.limit, json_out=args.json_out)
        return

    if args.interactive:
        run_interactive(detector, seed=args.seed)
        return

    run_showcase(detector, seed=args.seed)


if __name__ == "__main__":
    main()
