"""Track F: keep training the 50B MiniPLE on Italian, mixed with a share of English ("replay").

This is our training script. The main choices, explained in templates/PROPOSAL.md:
- We start from the 50B weights only. The optimizer (MuonAdamW) starts fresh, with the same
  settings the 50B used.
- Every update reads 80 sequences of --seq-len tokens (163,840 tokens at 2,048). Which source
  each of the 80 sequences comes from is fixed in advance, so the English share is exact
  (at 20%: 64 Italian, 8 L2, 4 QA, 4 style). Because of this, an update sees the same data
  however it is split into micro-batches, so the RTX 3090 and the Kaggle T4 read the same thing.
- Each data file is read once, in order, from the start. If a run would need more tokens than
  a file has, we stop before training begins (train.py would instead jump to a random place).
  The Italian dev and test files and the English validation file are never used for training.
- Learning rate: a short linear warmup, then constant at the peak, then a linear decay to 0
  over the last --decay-fraction of the run ("warmup-stable-decay"). The peak is --lr-scale
  times the 50B peak (Muon 8e-4, AdamW 6e-4).
- The loss is always the full-vocabulary softmax (no sampled softmax).

Three ways to start:
  --init-checkpoint  a new run from the 50B. It also saves the checkpoints where the shorter
                     --branch-tokens runs would start their decay;
  --resume CKPT      continue the same run (for example after a crash); the micro-batch may change;
  --branch-from CKPT take one of those saved checkpoints and decay to a shorter --end-tokens.

What it writes in --out-dir: metrics.jsonl (training log and quick evaluations), run_info.json,
and the checkpoints (stable_NNNNNN.pt, latest.pt, final.pt). The full evaluation of a finished
model is done separately, as for the 50B, with scripts/evaluate_loss_it.py,
scripts/evaluate_loss.py and scripts/evaluate.py.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from train import (  # noqa: E402
    MemmapTokenLoader, autocast_context, compile_training_model, evaluate, log_metrics,
    make_optimizer, save_checkpoint, sha256_file, wsd_lr,
)
from evaluate_loss_it import choose_backends, score_stream, token_byte_lengths  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from validation_reference import TOKENIZER_SHA256  # noqa: E402

SEQUENCES_PER_UPDATE = 80
PEAK_MUON_LR, PEAK_ADAMW_LR = 8e-4, 6e-4  # the 50B peak learning rates (baselines/50b/launch_plan.json)
# Same values as the 50B (the train.py defaults).
OPTIMIZER = {"weight_decay": 0.1, "beta1": 0.9, "beta2": 0.95, "grad_clip": 1.0,
             "muon_momentum": 0.95, "muon_ns_steps": 5}
# How the English share is split between the English sources.
REPLAY_MIXES = {"l2_qa_style": {"l2": 2, "qa": 1, "style": 1},  # 50/25/25, the mix the 50B ended with
                "l2": {"l2": 1}}                               # web text only (planned ablation D)
SOURCE_ORDER = ("it", "l2", "qa", "style")  # used to break ties, so the pattern never depends on chance
ITALIAN_TRAIN, ITALIAN_DEV = "train_it.bin", "dev_it.bin"
ENGLISH_FILES = {"l2": "decay_l2.bin", "qa": "decay_l3_qa.bin", "style": "decay_l3_style.bin"}
ENGLISH_VAL = "val_l2.bin"
HELD_OUT = ("dev_it.bin", "test_it.bin", ENGLISH_VAL)  # files that must never be trained on
# In fp16, GradScaler skips an update when the gradients overflow and then lowers
# its scale. A few skips are normal; this many in a row means something is wrong.
MAX_SKIPPED_UPDATES_IN_A_ROW = 25


class TrainingStopped(RuntimeError):
    """One of the stop rules written in the proposal was hit (for example English CE too high)."""


# --------------------------------------------------------------------------- #
# Data mixture
# --------------------------------------------------------------------------- #
def rows_per_source(share: float, mix: str) -> dict[str, int]:
    """How many of the 80 sequences of an update come from each source.

    The share must give a whole number of English sequences, split exactly in the chosen
    proportions (e.g. 0.2 -> 16 English -> 8 L2, 4 QA, 4 style); otherwise we stop with an error.
    """
    english = share * SEQUENCES_PER_UPDATE
    if not 0 <= share < 1 or abs(english - round(english)) > 1e-9:
        raise ValueError(f"replay share {share} must be k/{SEQUENCES_PER_UPDATE} with 0 <= share < 1")
    english = round(english)
    weights = REPLAY_MIXES[mix]
    if english % sum(weights.values()):
        raise ValueError(f"{english} English sequences cannot follow the {mix} proportions exactly")
    rows = {"it": SEQUENCES_PER_UPDATE - english}
    rows.update({source: english // sum(weights.values()) * w for source, w in weights.items()})
    return {source: n for source, n in rows.items() if n}


def update_pattern(rows: dict[str, int]) -> tuple[str, ...]:
    """The source of each of the 80 sequences of an update, spread out as evenly as possible.

    This is "smooth weighted round-robin": at each slot every source gains its weight, the
    source with the most credit is picked and pays back the total. With 64 Italian and 16
    English, English then shows up about every fifth slot instead of all at the end, so
    each micro-batch gets (almost) the same share of every source.
    """
    total = sum(rows.values())
    current = dict.fromkeys(rows, 0)
    pattern = []
    for _ in range(total):
        for source in rows:
            current[source] += rows[source]
        pick = max(rows, key=lambda s: (current[s], -SOURCE_ORDER.index(s)))
        current[pick] -= total
        pattern.append(pick)
    return tuple(pattern)


class StrictLoader(MemmapTokenLoader):
    """train.py's loader, which reads a file in order, but running out of data is an error.

    train.py would wrap around and continue from a random place, so some text would be seen
    twice. We want every token seen at most once, so we stop instead.
    """

    def _wrap_if_needed(self) -> None:
        raise RuntimeError(f"{self.path.name}: training data exhausted at token {self.pos:,}")


class ReplayMixture:
    """Builds the micro-batches of an update by following the fixed pattern of sources."""

    def __init__(self, loaders: dict[str, StrictLoader], pattern: tuple[str, ...], micro_batch: int):
        if len(pattern) % micro_batch:
            raise ValueError("micro-batch must divide the sequences per update")
        self.loaders = loaders
        # Cut the pattern into micro-batches and remember how many rows each one
        # takes from each source, e.g. [("it", 16), ("l2", 2), ("qa", 1), ("style", 1)].
        self.plan = []
        for start in range(0, len(pattern), micro_batch):
            part = pattern[start:start + micro_batch]
            self.plan.append([(s, part.count(s)) for s in SOURCE_ORDER if s in part])

    def micro_batches(self):
        """Yield the (inputs, targets) of each micro-batch of one update."""
        for composition in self.plan:
            pieces = [self.loaders[s].next_batch(batch_size=n) for s, n in composition]
            yield torch.cat([x for x, _ in pieces]), torch.cat([y for _, y in pieces])

    def tokens_read(self) -> dict[str, int]:
        """Tokens read so far from each source (the position of each loader in its file)."""
        return {s: loader.pos for s, loader in self.loaders.items()}

    def state_dict(self):
        return {s: loader.state_dict() for s, loader in self.loaders.items()}

    def load_state_dict(self, state):
        if set(state) != set(self.loaders):
            raise ValueError("checkpoint data sources differ from this run")
        for s, loader_state in state.items():
            self.loaders[s].load_state_dict(loader_state)


# --------------------------------------------------------------------------- #
# Data checks
# --------------------------------------------------------------------------- #
def verify_italian(data_dir: Path) -> dict[str, dict]:
    """Check the Italian train and dev files before using them.

    They must come from prepare_italian_data.py, use the course tokenizer, and have the size
    and SHA256 written in metadata.json and data.sha256.
    """
    meta = json.loads((data_dir / "metadata.json").read_text())
    if meta.get("kind") != "track_f_italian_corpus" or meta.get("vocab_size") != 32768:
        raise ValueError(f"{data_dir} is not a Track F Italian corpus (see prepare_italian_data.py)")
    if meta.get("tokenizer", {}).get("sha256") != TOKENIZER_SHA256 \
            or sha256_file(data_dir / "tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("Italian corpus tokenizer does not match the frozen course tokenizer")
    # data.sha256 has lines like "<sha256>  <file name>"; turn them into {file name: sha256}.
    recorded = dict(reversed(line.split()) for line in (data_dir / "data.sha256").read_text().splitlines())
    facts = {}
    for name in (ITALIAN_TRAIN, ITALIAN_DEV):
        path = data_dir / name
        tokens = int(meta.get("files", {}).get(name, 0))
        if not tokens or path.stat().st_size != tokens * 2:
            raise ValueError(f"{name}: token count missing or file size differs from metadata")
        digest = sha256_file(path)
        if recorded.get(name) != digest:
            raise ValueError(f"{name}: SHA256 {digest} does not match data.sha256")
        facts[name] = {"path": path, "tokens": tokens, "sha256": digest}
    return facts


def verify_english(english_dir: Path, manifest_path: Path, names: list[str]) -> dict[str, dict]:
    """Check the English files (and their tokenizer) against the size and SHA256 in the course manifest."""
    manifest = json.loads(manifest_path.read_text())
    if sha256_file(english_dir / "tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("English data tokenizer does not match the frozen course tokenizer")
    facts = {}
    for name in names:
        path, record = english_dir / name, manifest.get(name)
        if record is None:
            raise ValueError(f"{name} is not in {manifest_path}")
        if path.stat().st_size != record["bytes"] or sha256_file(path) != record["sha256"]:
            raise ValueError(f"{name}: size or SHA256 differs from {manifest_path.name}")
        facts[name] = {"path": path, "tokens": record["bytes"] // 2, "sha256": record["sha256"]}
    return facts


# --------------------------------------------------------------------------- #
# Schedule
# --------------------------------------------------------------------------- #
def decay_start(end_steps: int, decay_fraction: float, warmup_steps: int) -> int:
    """The update where the learning rate starts to decay, for a run of end_steps updates.

    It fails if warmup and decay would overlap, since then the run has no constant phase.
    """
    start = end_steps - round(decay_fraction * end_steps)
    if start >= end_steps or start <= warmup_steps:
        raise ValueError(f"an endpoint of {end_steps} updates leaves no room for warmup "
                         f"({warmup_steps}) and decay ({decay_fraction:.0%})")
    return start


def lr_factor(step: int, end_steps: int, start_decay: int, warmup_steps: int) -> float:
    """The learning rate at this update, as a fraction of the peak (between 0 and 1); uses train.py's wsd_lr."""
    return wsd_lr(step, end_steps, start_decay, 1.0, warmup_steps)


def parse_tokens(text: str) -> int:
    """Read a token count such as "30M", "1B", "1_000_000" or "2,000"."""
    t = text.strip().upper().replace("_", "").replace(",", "")
    scale = {"K": 10**3, "M": 10**6, "B": 10**9}.get(t[-1:], 1)
    try:
        tokens = int(round(float(t[:-1] if scale != 1 else t) * scale))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a token count: {text!r}") from None
    if tokens <= 0:
        raise argparse.ArgumentTypeError("token counts must be positive")
    return tokens


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--italian-dir", type=Path, required=True, help="output of prepare_italian_data.py")
    p.add_argument("--english-dir", type=Path, required=True,
                   help="course 3B corpus (replay files + val_l2.bin); baselines/validation is enough at 0%%")
    p.add_argument("--english-manifest", type=Path, default=ROOT / "baselines/3b/data_manifest.json")
    p.add_argument("--out-dir", type=Path, required=True)
    start = p.add_mutually_exclusive_group(required=True)
    start.add_argument("--init-checkpoint", type=Path, help="fresh run: the 50B checkpoint (weights only)")
    start.add_argument("--resume", type=Path, help="continue the same run from its checkpoint")
    start.add_argument("--branch-from", type=Path, help="stable-phase checkpoint to decay from")
    p.add_argument("--init-sha256", help="expected SHA256 of --init-checkpoint")
    p.add_argument("--replay-share", type=float, default=0.2)
    p.add_argument("--replay-mix", choices=sorted(REPLAY_MIXES), default="l2_qa_style")
    p.add_argument("--lr-scale", type=float, default=1.0, help="peak LR = this x the 50B peak")
    p.add_argument("--end-tokens", type=parse_tokens, required=True, help="e.g. 30M, 1B, 3B")
    p.add_argument("--warmup-tokens", type=parse_tokens, default=10_000_000)
    p.add_argument("--decay-fraction", type=float, default=0.2)
    p.add_argument("--branch-tokens", type=parse_tokens, nargs="*", default=[],
                   help="shorter endpoints: save the stable checkpoint where their decay starts")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--micro-batch", type=int, default=20, help="sequences per forward pass; divides 80")
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-it-sequences", type=int, default=256)
    p.add_argument("--eval-en-sequences", type=int, default=128)
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--max-english-loss", type=float, default=None,
                   help="stop when the English validation CE exceeds this (pilot: 3.5)")
    p.add_argument("--save-interval", type=int, default=1000)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--attn", choices=["auto", "flash", "sdpa"], default="auto")
    p.add_argument("--loss-backend", choices=["auto", "torch", "liger", "chunked"], default="auto")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-mode", default="max-autotune-no-cudagraphs")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args(argv)
    for name in ("seq_len", "micro_batch", "eval_interval", "eval_it_sequences", "eval_en_sequences",
                 "eval_batch", "save_interval", "log_interval"):
        if getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if SEQUENCES_PER_UPDATE % args.micro_batch:
        p.error(f"--micro-batch must divide {SEQUENCES_PER_UPDATE}")
    if not 0 < args.lr_scale <= 1 or not 0 < args.decay_fraction < 1:
        p.error("--lr-scale must be in (0, 1] and --decay-fraction in (0, 1)")
    if args.init_sha256 and not args.init_checkpoint:
        p.error("--init-sha256 goes with --init-checkpoint")
    return args


def peak_memory(device) -> dict:
    """The highest GPU memory use since the last call, in GiB; then the counters are reset.

    docs/PROTOCOL.md asks for both numbers. peak_memory_gib is the memory used by tensors.
    peak_reserved_gib is what PyTorch keeps for itself, which is always at least as much: the GPU
    runs out of memory when this number cannot grow any more. Returns {} when not on CUDA.
    """
    if device.type != "cuda":
        return {}
    stats = {"peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
             "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    torch.cuda.reset_peak_memory_stats()
    return stats


def quick_eval(model, data, byte_lengths, args, device, dtype) -> dict:
    """A quick check during training: CE and bits per byte on the first part of Italian dev,
    and CE on the English validation. The same subsets are used every time, so values can be compared.
    """
    dev = data[ITALIAN_DEV]
    italian = score_stream(model, dev["path"], dev["tokens"], byte_lengths, device, dtype,
                           args.eval_batch, max_windows=args.eval_it_sequences, seq_len=args.seq_len)
    val = data[ENGLISH_VAL]
    loader = MemmapTokenLoader(val["path"], min(args.eval_batch, args.eval_en_sequences), args.seq_len,
                               device, seed=0)
    english = evaluate(model, loader, args.eval_en_sequences, device, dtype)
    return {"italian_loss": italian["loss"], "italian_bpb": italian["bits_per_byte"],
            "italian_sequences": italian["windows"], "english_loss": english,
            "english_sequences": args.eval_en_sequences}


def run(args) -> dict:
    """Check everything, train, and return the final evaluation. Every check comes before the first update."""
    rows = rows_per_source(args.replay_share, args.replay_mix)
    pattern = update_pattern(rows)
    replay_mix = args.replay_mix if args.replay_share > 0 else None
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto"
                          else args.device)
    attn, _, dtype = choose_backends(device, args.attn, "chunked", args.dtype)

    # 1) Data: check the hashes, make sure no held-out file is used for training,
    #    and make sure every file has enough tokens for the whole run.
    data = verify_italian(args.italian_dir)
    data.update(verify_english(args.english_dir, args.english_manifest,
                               [ENGLISH_FILES[s] for s in rows if s != "it"] + [ENGLISH_VAL]))
    train_files = {"it": ITALIAN_TRAIN, **{s: ENGLISH_FILES[s] for s in rows if s != "it"}}
    held_out_sha = {data[n]["sha256"] for n in (ITALIAN_DEV, ENGLISH_VAL)}
    for source, name in train_files.items():
        if name in HELD_OUT or data[name]["sha256"] in held_out_sha:
            raise ValueError(f"{name} is (or equals) a held-out file and cannot be used for training")
    tokens_per_update = SEQUENCES_PER_UPDATE * args.seq_len
    end_steps = args.end_tokens // tokens_per_update
    warmup_steps = max(1, math.ceil(args.warmup_tokens / tokens_per_update))
    start_decay = decay_start(end_steps, args.decay_fraction, warmup_steps)
    # The updates where we save a "stable" checkpoint: the start of our own decay,
    # and the start of the decay of each shorter --branch-tokens run.
    stable_points = sorted({decay_start(b // tokens_per_update, args.decay_fraction, warmup_steps)
                            for b in args.branch_tokens} | {start_decay})
    if stable_points[0] <= warmup_steps or stable_points[-1] > start_decay:
        raise ValueError("--branch-tokens must be shorter than --end-tokens")
    # +1: the last input token of a file also needs the next token as its label.
    needed = {s: rows[s] * end_steps * args.seq_len + 1 for s in rows}
    for source, name in train_files.items():
        if needed[source] > data[name]["tokens"]:
            raise ValueError(f"{name}: the run needs {needed[source]:,} tokens but the file has "
                             f"{data[name]['tokens']:,}; shorten --end-tokens or lower the share")
    if args.eval_it_sequences * args.seq_len + 1 > data[ITALIAN_DEV]["tokens"] \
            or args.eval_en_sequences * args.seq_len + 1 > data[ENGLISH_VAL]["tokens"]:
        raise ValueError("evaluation subsets are longer than the held-out files")

    # Everything that defines the experiment. It is saved in each checkpoint, and
    # --resume / --branch-from refuse to start if any of it has changed.
    run_config = {
        "data_sha256": {name: data[name]["sha256"] for name in sorted(data)},
        "replay_share": args.replay_share, "replay_mix": replay_mix, "rows_per_update": rows,
        "lr_scale": args.lr_scale, "muon_peak_lr": PEAK_MUON_LR * args.lr_scale,
        "adamw_peak_lr": PEAK_ADAMW_LR * args.lr_scale, "optimizer": OPTIMIZER,
        "warmup_steps": warmup_steps, "decay_fraction": args.decay_fraction, "seq_len": args.seq_len,
        "sequences_per_update": SEQUENCES_PER_UPDATE, "tokens_per_update": tokens_per_update,
        "seed": args.seed, "dtype": str(dtype), "softmax": "full",
    }

    # 2) Starting point: the 50B for a new run, or one of our own checkpoints.
    mode = "fresh" if args.init_checkpoint else ("resume" if args.resume else "branch")
    source_ckpt = args.init_checkpoint or args.resume or args.branch_from
    if mode != "resume" and (args.out_dir / "metrics.jsonl").exists():
        raise ValueError(f"{args.out_dir} already holds a run; use a new --out-dir or --resume")
    state = torch.load(source_ckpt, map_location="cpu", weights_only=False)
    if mode == "fresh":
        init_sha = sha256_file(args.init_checkpoint)
        if args.init_sha256 and init_sha != args.init_sha256:
            raise ValueError(f"--init-checkpoint SHA256 {init_sha} != expected {args.init_sha256}")
        start_step = 0
    else:
        saved = state.get("schedule", {})
        if saved.get("kind") != "track_f_adaptation":
            raise ValueError(f"{source_ckpt} is not a checkpoint of this script")
        init_sha = saved["init_checkpoint_sha256"]
        for key, value in run_config.items():
            if saved["run"].get(key) != value:
                raise ValueError(f"setting {key!r} differs from the checkpoint: "
                                 f"{saved['run'].get(key)!r} vs {value!r}")
        start_step = int(state["step"]) + 1
        if mode == "resume" and saved["end_steps"] != end_steps:
            raise ValueError("--resume continues the same run: keep --end-tokens (use --branch-from)")
        if mode == "branch":
            if start_step > saved["decay_start"]:
                raise ValueError("--branch-from needs a checkpoint from the constant-LR phase")
            if start_step != start_decay:
                raise ValueError(f"checkpoint is at update {start_step}, but an endpoint of {end_steps} "
                                 f"updates starts its decay at update {start_decay}")
    run_config["init_checkpoint_sha256"] = init_sha

    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    if cfg.max_seq_len != args.seq_len:
        raise ValueError(f"checkpoint context {cfg.max_seq_len} != --seq-len {args.seq_len}")
    cfg.attn_backend, cfg.loss_backend = attn, args.loss_backend
    cfg.gradient_checkpointing = args.grad_checkpointing
    raw_model = MiniPLE(cfg)
    raw_model.load_state_dict(state["model"], strict=True)
    raw_model.to(device)

    # 3) Seeds, optimizer, data loaders. Each loader gets its own seed, but
    #    StrictLoader reads in order, so the seed does not change which data is read.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    optimizer = make_optimizer(raw_model, SimpleNamespace(
        lr=run_config["adamw_peak_lr"], muon_lr=run_config["muon_peak_lr"], compile=args.compile,
        weight_decay=OPTIMIZER["weight_decay"], beta1=OPTIMIZER["beta1"], beta2=OPTIMIZER["beta2"],
        muon_momentum=OPTIMIZER["muon_momentum"], muon_ns_steps=OPTIMIZER["muon_ns_steps"]), device)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type in {"cuda", "mps"} and dtype == torch.float16)
    loaders = {s: StrictLoader(data[name]["path"], SEQUENCES_PER_UPDATE, args.seq_len, device,
                               args.seed + 10 * (i + 1)) for i, (s, name) in enumerate(train_files.items())}
    mixture = ReplayMixture(loaders, pattern, args.micro_batch)
    # Only our own checkpoints bring back the optimizer, data positions and random
    # states. The 50B's optimizer state is never loaded: a new run starts it fresh.
    if mode != "fresh":
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        mixture.load_state_dict(state["loader_states"])
        torch.set_rng_state(state["torch_rng"].cpu())
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        if device.type == "cuda" and "cuda_rng" in state:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        # Safety check: after start_step updates, each loader must be exactly where
        # the fixed pattern says it should be.
        expected = {s: rows[s] * start_step * args.seq_len for s in rows}
        if mixture.tokens_read() != expected:
            raise ValueError(f"checkpoint data positions {mixture.tokens_read()} != expected {expected}")
    del state
    model = compile_training_model(raw_model, args.compile_mode) if args.compile else raw_model

    schedule = {"kind": "track_f_adaptation", "run": run_config, "init_checkpoint_sha256": init_sha,
                "end_steps": end_steps, "decay_start": start_decay, "stable_checkpoints": stable_points,
                "tokens_per_step": tokens_per_update, "mode": mode, "started_from": str(source_ckpt)}
    environment = {"device": str(device), "dtype": str(dtype), "attention": attn,
                   "loss_backend": args.loss_backend, "micro_batch": args.micro_batch,
                   "grad_accum": SEQUENCES_PER_UPDATE // args.micro_batch, "compile": args.compile,
                   "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                   "torch_version": torch.__version__}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if mode != "resume":
        (args.out_dir / "run_info.json").write_text(json.dumps(
            {"schedule": schedule, "environment": environment, "tokens_needed": needed,
             "model_config": asdict(cfg), "args": {k: str(v) for k, v in vars(args).items()}},
            indent=2) + "\n")
    log_metrics(args.out_dir, "start", step=start_step, mode=mode, schedule=schedule,
                environment=environment)
    print(f"{mode} run: updates {start_step}->{end_steps} ({end_steps * tokens_per_update:,} tokens), "
          f"warmup {warmup_steps}, decay from {start_decay}, rows/update {rows}, "
          f"peak LR Muon {run_config['muon_peak_lr']:.2e} AdamW {run_config['adamw_peak_lr']:.2e}, "
          f"{environment}", flush=True)

    byte_lengths = token_byte_lengths(Tokenizer.from_file(str(args.italian_dir / "tokenizer.json")))

    # Quick evaluation, logged and printed. It also applies the English stop rule.
    def evaluate_now(step_done: int) -> dict:
        result = quick_eval(raw_model, data, byte_lengths, args, device, dtype)
        log_metrics(args.out_dir, "evaluation", step=step_done, tokens=step_done * tokens_per_update,
                    tokens_by_source=mixture.tokens_read(), **result)
        print(f"  eval @ {step_done}: IT CE {result['italian_loss']:.4f} bpb {result['italian_bpb']:.4f} "
              f"| EN CE {result['english_loss']:.4f}", flush=True)
        if args.max_english_loss is not None and result["english_loss"] > args.max_english_loss:
            log_metrics(args.out_dir, "stopped", step=step_done, reason="english_loss", **result)
            raise TrainingStopped(f"English CE {result['english_loss']:.4f} > {args.max_english_loss}")
        return result

    def checkpoint(name: str, step_index: int) -> Path:
        path = args.out_dir / name
        # We save paths as plain text, as train.py does in its log. A saved pathlib
        # object remembers a module name that depends on the Python version: 3.13
        # writes pathlib._local, which 3.12 does not have, so a checkpoint saved on
        # Kaggle would not open on the RTX 3090 (see kaggle/runs/env_3090_mac_check_v1).
        # This is safe: resume and branch check the saved schedule, not these settings.
        saved_args = argparse.Namespace(**{key: str(value) if isinstance(value, Path) else value
                                           for key, value in vars(args).items()})
        save_checkpoint(path, raw_model, optimizer, step_index, mixture.state_dict(), saved_args, schedule, scaler)
        log_metrics(args.out_dir, "checkpoint", step=step_index + 1, path=str(path),
                    tokens=(step_index + 1) * tokens_per_update)
        return path

    if mode == "fresh":
        evaluate_now(0)  # the 50B before any training, on the same subsets and precision, as a starting point

    raw_model.train()
    optimizer.zero_grad(set_to_none=True)
    grad_accum = SEQUENCES_PER_UPDATE // args.micro_batch
    skipped_in_row = skipped_total = 0
    window_loss, window_steps, window_start = 0.0, 0, time.perf_counter()
    result = None
    # The training loop: one iteration = one update of 80 sequences.
    for step in range(start_step, end_steps):
        factor = lr_factor(step, end_steps, start_decay, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * factor
        optimizer.record_diagnostics = (step + 1) % args.log_interval == 0
        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        # Gradient accumulation: each micro-batch adds its part of the gradient, divided
        # by the number of micro-batches, so the sum equals one big batch of 80.
        for x, y in mixture.micro_batches():
            with autocast_context(device, dtype):
                loss = model(x, y) / grad_accum
            loss_sum += loss.detach().float()
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            raw_model.parameters(), OPTIMIZER["grad_clip"], foreach=device.type == "cuda"))
        loss_value = float(loss_sum)
        if not math.isfinite(loss_value):
            log_metrics(args.out_dir, "stopped", step=step + 1, reason="non-finite training loss")
            raise TrainingStopped(f"non-finite training loss at update {step + 1}")
        # A non-finite loss always stops the run. Non-finite gradients are expected
        # now and then in fp16 (GradScaler then skips the update), but not without
        # fp16 and not many times in a row.
        if not math.isfinite(grad_norm):
            skipped_in_row += 1
            skipped_total += 1
            if not scaler.is_enabled() or skipped_in_row > MAX_SKIPPED_UPDATES_IN_A_ROW:
                log_metrics(args.out_dir, "stopped", step=step + 1, reason="non-finite gradients")
                raise TrainingStopped(f"non-finite gradients at update {step + 1}")
        else:
            skipped_in_row = 0
        scaler.step(optimizer)  # GradScaler skips this when the fp16 gradients overflowed
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        window_loss += loss_value
        window_steps += 1
        done = step + 1

        if done % args.log_interval == 0 or done == end_steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - window_start
            extra = peak_memory(device)
            tok_s = window_steps * tokens_per_update / max(elapsed, 1e-9)
            log_metrics(args.out_dir, "train", step=done, tokens=done * tokens_per_update,
                        tokens_by_source=mixture.tokens_read(), loss=window_loss / window_steps,
                        lr_factor=factor, muon_lr=optimizer.param_groups[0]["lr"],
                        adamw_lr=optimizer.param_groups[1]["lr"],
                        grad_norm=grad_norm if math.isfinite(grad_norm) else None,
                        skipped_updates=skipped_total, tokens_per_second=tok_s,
                        **extra, **optimizer.diagnostics())
            print(f"update {done:6d}/{end_steps} | {done * tokens_per_update / 1e6:8.1f}M tok | "
                  f"loss {window_loss / window_steps:.4f} | lr x{factor:.3f} | grad {grad_norm:.2f} | "
                  f"{tok_s:,.0f} tok/s" + (f" | {extra['peak_memory_gib']:.2f} GiB allocated, "
                                           f"{extra['peak_reserved_gib']:.2f} GiB reserved" if extra else ""),
                  flush=True)
            window_loss, window_steps, window_start = 0.0, 0, time.perf_counter()
        if done % args.eval_interval == 0 or done == end_steps:
            result = evaluate_now(done)
        if done in stable_points and done < end_steps:
            print(f"  saved {checkpoint(f'stable_{done:06d}.pt', step)}", flush=True)
        if done % args.save_interval == 0 and done < end_steps:
            checkpoint("latest.pt", step)

    final = checkpoint("final.pt", end_steps - 1)
    if result is None:  # resumed a run that was already finished, so no evaluation ran above
        result = evaluate_now(end_steps)
    log_metrics(args.out_dir, "complete", step=end_steps, tokens=end_steps * tokens_per_update,
                checkpoint=str(final), checkpoint_sha256=sha256_file(final),
                tokens_by_source=mixture.tokens_read(), **result)
    print(f"saved {final}", flush=True)
    return {"final": final, "end_steps": end_steps, "tokens_by_source": mixture.tokens_read(), **result}


def main(argv=None):
    args = parse_args(argv)
    # A stop rule ends the program with exit code 3, so a launcher can tell it apart from a crash.
    try:
        return run(args)
    except TrainingStopped as stop:
        print(f"STOPPED: {stop}", file=sys.stderr, flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
