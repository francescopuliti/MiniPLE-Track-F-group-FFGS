"""Score a trusted MiniPLE checkpoint on the Track F Italian held-out data (dev by default).

The loss is computed exactly as in the course's English protocol (scripts/evaluate_loss.py):
full-vocabulary next-token cross-entropy over back-to-back 2048-token windows of
the token file, using train.evaluate(). We score every complete window of the
Italian file; the few tokens left over at the end are reported as not scored.

We also report bits per byte (bpb): the total loss in bits divided by the number
of UTF-8 bytes of the scored text. Each token's exact byte length is used (special
tokens count as 0 bytes). Unlike CE per token, bpb does not depend on how many
tokens the tokenizer needs for Italian text, so it is the fairer number to compare.

The test split is kept for the very last measurement, so it is scored only with
--allow-test. --english also scores the course's English validation (128 windows)
on the same device and precision, so "before" and "after" numbers are comparable;
the official English number is still the one from scripts/evaluate_loss.py.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model as model_module
from model import MiniPLE, MiniPLEConfig
from train import MemmapTokenLoader, evaluate, sha256_file
from tokenizers import Tokenizer
from validation_reference import TOKENIZER_SHA256

SEQ_LEN = 2048
ENGLISH_SEQUENCES = 128
SPLIT_FILES = {"dev": ("dev_it.bin", "dev_it_docs.jsonl"), "test": ("test_it.bin", "test_it_docs.jsonl")}


# --------------------------------------------------------------------------- #
# Data checks
# --------------------------------------------------------------------------- #
def token_byte_lengths(tok: Tokenizer) -> np.ndarray:
    """How many UTF-8 bytes each token id stands for (0 for special tokens such as <|bos|>)."""
    special = set(tok.get_added_tokens_decoder())
    lengths = np.zeros(tok.get_vocab_size(), dtype=np.int64)
    for token_id in range(lengths.size):
        if token_id not in special:
            # The tokenizer is byte-level BPE: in a token's string form every
            # character stands for exactly one byte, so its length is the byte count.
            lengths[token_id] = len(tok.id_to_token(token_id))
    return lengths


def verify_italian_split(data_dir: Path, split: str) -> dict:
    """Check one Italian split (metadata, course tokenizer, size, SHA256) and return what we know about it."""
    meta = json.loads((data_dir / "metadata.json").read_text())
    if meta.get("kind") != "track_f_italian_corpus" or meta.get("vocab_size") != 32768:
        raise ValueError(f"{data_dir} is not a Track F Italian corpus (see prepare_italian_data.py)")
    if meta.get("tokenizer", {}).get("sha256") != TOKENIZER_SHA256 \
            or sha256_file(data_dir / "tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("Italian corpus tokenizer does not match the frozen course tokenizer")
    bin_name, index_name = SPLIT_FILES[split]
    path = data_dir / bin_name
    tokens = int(meta.get("files", {}).get(bin_name, 0))
    if tokens < SEQ_LEN + 1 or path.stat().st_size != tokens * 2:
        raise ValueError(f"{bin_name}: token count missing, too short, or file size differs from metadata")
    recorded = {}
    for line in (data_dir / "data.sha256").read_text().splitlines():
        digest, name = line.split()
        recorded[name] = digest
    actual = sha256_file(path)
    if recorded.get(bin_name) != actual:
        raise ValueError(f"{bin_name}: SHA256 {actual} does not match data.sha256")
    return {"path": path, "index": data_dir / index_name, "tokens": tokens, "sha256": actual,
            "source": meta.get("source", {}), "seed": meta.get("seed")}


def check_document_bytes(tokens: np.ndarray, index_path: Path, byte_lengths: np.ndarray) -> int:
    """Check that the bytes of each document's tokens match the byte count saved when the data was made.

    If they match, our byte lengths are right and the bpb denominator is the real size of the text.
    Returns the number of documents checked.
    """
    entries = [json.loads(line) for line in index_path.read_text().splitlines()]
    per_token = byte_lengths[tokens]
    # Running total of bytes: the bytes of tokens start..end are cumulative[end] - cumulative[start].
    cumulative = np.concatenate([[0], np.cumsum(per_token)])
    for e in entries:
        start, end = e["offset"], e["offset"] + e["tokens"]
        if end > tokens.size:
            raise ValueError(f"{index_path.name}: document at {start} runs past the token file")
        if int(cumulative[end] - cumulative[start]) != e["utf8_bytes"]:
            raise ValueError(f"{index_path.name}: document at offset {start} decodes to a different byte count")
    return len(entries)


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score_stream(model, path: Path, n_tokens: int, byte_lengths: np.ndarray, device, dtype,
                 batch_size: int, max_windows: int | None = None, seq_len: int = SEQ_LEN) -> dict:
    """Mean next-token CE over all complete windows (or the first max_windows), plus bits per byte."""
    windows = (n_tokens - 1) // seq_len
    if max_windows is not None:
        windows = min(windows, max_windows)
    if windows < 1:
        raise ValueError(f"{path.name}: fewer than {seq_len + 1} tokens")
    loader = MemmapTokenLoader(path, min(batch_size, windows), seq_len, device, seed=0)
    with torch.inference_mode():
        ce = evaluate(model, loader, windows, device, dtype)
    if not math.isfinite(ce):
        raise ValueError(f"{path.name}: non-finite loss")
    # The scored targets are tokens 1 .. scored (each window predicts the token
    # after each input). Total loss in nats -> bits, divided by their bytes.
    scored = windows * seq_len
    targets = np.asarray(np.memmap(path, dtype=np.uint16, mode="r")[1:scored + 1], dtype=np.int64)
    target_bytes = int(byte_lengths[targets].sum())
    nats = ce * scored
    return {
        "windows": windows, "sequence_length": seq_len, "scored_tokens": scored,
        "unscored_tail_tokens": n_tokens - 1 - scored if max_windows is None else None,
        "complete": max_windows is None or windows == (n_tokens - 1) // seq_len,
        "loss": ce, "perplexity": math.exp(ce),
        "target_utf8_bytes": target_bytes, "tokens_per_byte": scored / target_bytes,
        "bits_per_byte": nats / math.log(2) / target_bytes,
    }


def choose_backends(device: torch.device, attn: str, loss: str, dtype_spec: str):
    """Pick attention, loss kernel and precision for this device when they are set to "auto"."""
    cuda = device.type == "cuda"
    ampere = cuda and torch.cuda.get_device_capability(device)[0] >= 8
    if attn == "auto":
        attn = "flash" if ampere and model_module._FLASH_ATTN_AVAILABLE else "sdpa"
    if loss == "auto":
        loss = "liger" if cuda and model_module._LIGER_AVAILABLE else "chunked"
    if dtype_spec == "auto":
        # GPUs older than Ampere (like the Kaggle T4) only emulate BF16, so we use FP16 there.
        dtype = torch.bfloat16 if ampere else (torch.float16 if device.type in {"cuda", "mps"} else torch.float32)
    else:
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_spec]
    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("CPU evaluation supports fp32 only")
    return attn, loss, dtype


def load_model(checkpoint: Path, attn: str, loss: str, device):
    """Load the model from a checkpoint, ready for scoring, plus a few facts about it (step, tokens, parameters)."""
    # Only open checkpoints from the course or made by us: a full training state is
    # a pickle file, and a pickle from someone else could run any code.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    if cfg.vocab_size != 32768 or cfg.max_seq_len != SEQ_LEN:
        raise ValueError("Scoring requires vocabulary 32768 and context 2048")
    cfg.attn_backend, cfg.loss_backend, cfg.gradient_checkpointing = attn, loss, False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    info = {"step": state.get("step"), "schedule_tokens_per_step": (state.get("schedule") or {}).get("tokens_per_step")}
    if info["step"] is not None and info["schedule_tokens_per_step"]:
        info["training_tokens"] = (int(info["step"]) + 1) * int(info["schedule_tokens_per_step"])
    info["parameters"] = sum(p.numel() for p in model.parameters())
    del state
    return model.to(device).eval(), info


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True, help="Output of prepare_italian_data.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--splits", nargs="+", choices=sorted(SPLIT_FILES), default=["dev"])
    p.add_argument("--allow-test", action="store_true", help="Required to score the untouched test split")
    p.add_argument("--english", action="store_true", help="Also score the frozen English validation (128 windows)")
    p.add_argument("--english-dir", type=Path, default=root / "baselines/validation")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-windows", type=int, default=None, help="Quick checks only; marks the result incomplete")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--attn", choices=["auto", "flash", "sdpa"], default="auto")
    p.add_argument("--loss-backend", choices=["auto", "liger", "chunked"], default="auto")
    args = p.parse_args(argv)
    if "test" in args.splits and not args.allow_test:
        p.error("the test split is the untouched final measurement; pass --allow-test to score it")
    if args.batch_size < 1 or (args.max_windows is not None and args.max_windows < 1):
        p.error("--batch-size and --max-windows must be positive")

    # Check every input before loading the model, so a bad file fails fast.
    tok = Tokenizer.from_file(str(args.data_dir / "tokenizer.json"))
    byte_lengths = token_byte_lengths(tok)
    splits = {}
    for split in args.splits:
        facts = verify_italian_split(args.data_dir, split)
        tokens = np.memmap(facts["path"], dtype=np.uint16, mode="r")
        facts["documents_checked"] = check_document_bytes(tokens, facts["index"], byte_lengths)
        splits[split] = facts
    english = None
    if args.english:
        sys.path.insert(0, str(root / "scripts"))
        from evaluate_loss import validation_files
        english = validation_files(args.english_dir)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    attn, loss_backend, dtype = choose_backends(device, args.attn, args.loss_backend, args.dtype)
    torch.set_float32_matmul_precision("high")
    model, ckpt_info = load_model(args.checkpoint, attn, loss_backend, device)

    report = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint), **ckpt_info,
        "data_dir": str(args.data_dir), "environment": {
            "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "dtype": str(dtype), "attention_backend": attn, "loss_backend": loss_backend,
            "torch_version": torch.__version__, "batch_size": args.batch_size},
        "italian": {},
    }
    for split, facts in splits.items():
        start = time.time()
        result = score_stream(model, facts["path"], facts["tokens"], byte_lengths, device, dtype,
                              args.batch_size, args.max_windows)
        result.update({"file_tokens": facts["tokens"], "file_sha256": facts["sha256"],
                       "documents_checked": facts["documents_checked"], "seconds": round(time.time() - start, 1)})
        report["italian"][split] = result
        print(f"{split}: CE {result['loss']:.6f}  bpb {result['bits_per_byte']:.6f}  "
              f"({result['windows']} windows)", flush=True)
    report["italian_source"] = {k: next(iter(splits.values()))["source"].get(k)
                                for k in ("repo_id", "config", "revision")}
    if english is not None:
        path, val_sha = english
        n = path.stat().st_size // 2
        # The seed does not matter here: 128 windows fit in the file, so the loader reads it in order.
        loader = MemmapTokenLoader(path, min(args.batch_size, ENGLISH_SEQUENCES), SEQ_LEN, device, seed=1387)
        start = time.time()
        with torch.inference_mode():
            ce = evaluate(model, loader, ENGLISH_SEQUENCES, device, dtype)
        report["english"] = {"loss": ce, "perplexity": math.exp(ce), "sequences": ENGLISH_SEQUENCES,
                             "validation_sha256": val_sha, "file_tokens": n, "seconds": round(time.time() - start, 1),
                             "note": "same settings as the Italian scores; official number: scripts/evaluate_loss.py"}
        print(f"english: CE {ce:.6f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
