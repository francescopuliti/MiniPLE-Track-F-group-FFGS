"""Zero-shot HellaSwag, PIQA, ARC-Easy, and ARC-Challenge evaluation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lm_eval import simple_evaluate
from lm_eval.api.model import TemplateLM
from lm_eval.tasks import TaskManager
from lm_eval.tasks._yaml_loader import load_yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import MiniPLE, MiniPLEConfig
from tokenizer_utils import load_fixed_nanochat_tokenizer


# Match the dataset snapshots used for this project's earlier scores.
DATASETS = {
    "hellaswag": ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76"),
    "piqa": ("baber/piqa", "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1"),
    "arc_easy": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453"),
    "arc_challenge": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453"),
}
# Added for Track F (the --attn/--dtype options). None means plain FP32, with autocast turned off.
AUTOCAST_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


def choose_precision(device: torch.device, attn: str = "auto", dtype: str = "auto"):
    """Return the attention backend and the autocast dtype (None means plain FP32).

    We added this so the script also runs on Kaggle's Tesla T4. With "auto" nothing changes from
    the course settings: FlashAttention + BF16 on CUDA, SDPA + FP32 on CPU. A T4 has no
    FlashAttention and no native BF16, so there we pass --attn sdpa --dtype fp16. Scores made that
    way are only development numbers, not RTX 3090 results.
    """
    cuda = device.type == "cuda"
    attn = ("flash" if cuda else "sdpa") if attn == "auto" else attn
    dtype = ("bf16" if cuda else "fp32") if dtype == "auto" else dtype
    if attn not in {"flash", "sdpa"} or dtype not in AUTOCAST_DTYPES:
        raise ValueError(f"unknown settings: attention {attn!r}, dtype {dtype!r}")
    if not cuda and (attn != "sdpa" or dtype != "fp32"):
        raise ValueError("on CPU use --attn sdpa and --dtype fp32")
    if attn == "flash" and dtype == "fp32":
        raise ValueError("FlashAttention needs --dtype bf16 or fp16")
    return attn, AUTOCAST_DTYPES[dtype]


class MiniPLEHarness(TemplateLM):
    def __init__(self, checkpoint: Path, data_dir: Path, batch_size: int,
                 attn: str = "auto", dtype: str = "auto"):
        super().__init__()
        self._device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.attn_backend, self.autocast_dtype = choose_precision(self._device, attn, dtype)
        self.batch_size = batch_size
        self.tokenizer, _ = load_fixed_nanochat_tokenizer(data_dir)
        self.bos = self.tokenizer.token_to_id("<|bos|>")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
        cfg.attn_backend = self.attn_backend
        cfg.gradient_checkpointing = False
        self.model = MiniPLE(cfg)
        self.model.load_state_dict(state["model"], strict=True)
        self.step = int(state["step"]) + 1
        self.max_length = cfg.max_seq_len
        del state
        self.model.to(self.device).eval()
        self.truncated = 0

    @property
    def eot_token_id(self):
        return self.bos

    def tok_encode(self, string, add_special_tokens=None, **kwargs):
        ids = self.tokenizer.encode(string, add_special_tokens=False).ids
        if add_special_tokens is not False and (not ids or ids[0] != self.bos):
            ids = [self.bos] + ids
        return ids

    @torch.inference_mode()
    def _loglikelihood_tokens(self, requests, disable_tqdm=False, **kwargs):
        encoded = []
        for index, (_, context, continuation) in enumerate(requests):
            if not context or not continuation or len(continuation) > self.max_length:
                raise ValueError(f"Each choice needs context and a continuation within {self.max_length} tokens")
            tokens = context + continuation
            if len(tokens) > self.max_length + 1:
                self.truncated += 1
            tokens = tokens[-(self.max_length + 1):]
            encoded.append((index, tokens[:-1], continuation))
        encoded.sort(key=lambda row: len(row[1]), reverse=True)
        results = [None] * len(encoded)
        for start in tqdm(range(0, len(encoded), self.batch_size),
                          desc="Scoring choices", disable=disable_tqdm):
            batch = encoded[start:start + self.batch_size]
            inputs = torch.full((len(batch), max(len(row[1]) for row in batch)),
                                self.bos, dtype=torch.long, device=self.device)
            for row, (_, ids, _) in enumerate(batch):
                inputs[row, :len(ids)] = torch.tensor(ids, device=self.device)
            # With FP32 autocast is simply turned off (the dtype given is then ignored).
            with torch.autocast(self.device.type, dtype=self.autocast_dtype or torch.bfloat16,
                                enabled=self.autocast_dtype is not None):
                hidden = self.model._decoder(inputs)
                selected = torch.cat([
                    hidden[row, len(ids) - len(cont):len(ids)]
                    for row, (_, ids, cont) in enumerate(batch)
                ])
                targets = torch.tensor([token for _, _, cont in batch for token in cont],
                                       device=self.device)
                logps, matches = [], []
                for offset in range(0, len(targets), 1024):
                    logits = F.linear(selected[offset:offset + 1024],
                                      self.model.token_embedding.weight).float()
                    target = targets[offset:offset + 1024]
                    logps.append(-F.cross_entropy(logits, target, reduction="none"))
                    matches.append(logits.argmax(-1).eq(target))
            logps = torch.cat(logps).cpu()
            matches = torch.cat(matches).cpu()
            offset = 0
            for index, _, continuation in batch:
                end = offset + len(continuation)
                results[index] = (float(logps[offset:end].sum()),
                                  bool(matches[offset:end].all()))
                self.cache_hook.add_partial("loglikelihood", requests[index][0], results[index])
                offset = end
        return results

    def loglikelihood_rolling(self, requests, **kwargs):
        raise NotImplementedError("Only multiple-choice likelihood tasks are supported")

    def generate_until(self, requests, **kwargs):
        raise NotImplementedError("Only multiple-choice likelihood tasks are supported")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/evaluation.json"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="Quick check only; omit for reported scores")
    parser.add_argument("--tasks", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--attn", choices=["auto", "flash", "sdpa"], default="auto",
                        help="auto = reference setting (flash on CUDA, sdpa on CPU)")
    parser.add_argument("--dtype", choices=["auto", *AUTOCAST_DTYPES], default="auto",
                        help="auto = reference setting (bf16 on CUDA, fp32 on CPU); fp16 for GPUs "
                             "without native BF16")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")
    # Check the --attn/--dtype pair now, so a bad choice fails before the checkpoint is loaded.
    try:
        choose_precision(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"), args.attn, args.dtype)
    except ValueError as error:
        parser.error(str(error))
    torch.set_float32_matmul_precision("high")
    model = MiniPLEHarness(args.checkpoint, args.data_dir, args.batch_size, args.attn, args.dtype)
    manager = TaskManager()
    configs = []
    for task in args.tasks:
        config = load_yaml(manager.task_index[task].yaml_path, resolve_func=True)
        config["dataset_kwargs"] = {"revision": DATASETS[task][1]}
        configs.append(config)
    result = simple_evaluate(
        model=model, tasks=configs, task_manager=manager, num_fewshot=0,
        batch_size=args.batch_size, limit=args.limit,
        random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
        fewshot_random_seed=1234,
    )
    report = {
        "checkpoint": str(args.checkpoint),
        "step": model.step,
        "zero_shot": True,
        "limit": args.limit,
        "dataset_revisions": {DATASETS[t][0]: DATASETS[t][1] for t in args.tasks},
        "truncated_requests": model.truncated,
        # Added for Track F: where and how the scores were made, so T4 and RTX 3090 results are never mixed up.
        "environment": {
            "device": str(model.device),
            "gpu_name": torch.cuda.get_device_name(model.device) if model.device.type == "cuda" else None,
            "attention_backend": model.attn_backend,
            "dtype": str(model.autocast_dtype or torch.float32),
            "batch_size": args.batch_size,
            "torch_version": torch.__version__,
        },
        "results": result["results"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
