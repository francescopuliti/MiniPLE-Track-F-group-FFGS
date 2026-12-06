"""MiniPLE Track F -- pilot: choose the peak learning rate (Kaggle T4, development run).

Plan fixed in templates/PROPOSAL.md ("Pilot" and "Changes to the plan", 6 December 2026):
  - three runs of adapt_italian.py from the 50B, 20% English replay (64/8/4/4 sequences per update),
    peak LR 1x, 1/2x and 1/4x the 50B peak, 30M tokens each (183 updates: warmup 62, decay from 146);
    same data in the same order; quick evaluation every 25 updates; stop if English CE > 3.5;
  - after each run: full Italian dev + English validation (scripts/evaluate_loss_it.py) on the
    checkpoint before the decay (update 146) and on the final one; the four English benchmarks
    (scripts/evaluate.py) on the final one; the final weights are kept as output;
  - the pre-declared rule picks the LR: lowest full-dev Italian bits per byte among runs with English
    CE <= 3.5; a difference below 0.01 bpb counts as a tie and the lower LR wins.
Development numbers only (T4, fp16, sdpa): never mixed with the final RTX 3090 results.

Output in /kaggle/working: pilot_report.json, environment files, per-run metrics/evaluations/benchmarks,
models/pilot_lr_<scale>_final_weights.pt. The course English corpus stays in /tmp (L3 notice: no rehosting).
"""
import glob
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

WORK = Path("/kaggle/working")
REPO = Path("/tmp/miniple-challenge")
ENGLISH = Path("/tmp/ultrafineweb_3b")
RUNS = Path("/tmp/pilot")
MODELS = WORK / "models"
REPORT = WORK / "pilot_report.json"
CKPT = "baselines/50b/final_l3_mix.pt"
CKPT_SHA = "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898"
LR_SCALES = (1.0, 0.5, 0.25)
END_TOKENS = "30M"            # 30,000,000 // 163,840 = 183 updates
STABLE_STEP = 146              # decay start of a 183-update run (183 - round(0.2 * 183))
MAX_ENGLISH_LOSS = 3.5
TIE_BPB = 0.01
MICRO_BATCH = 5                # measured in smoke_adapt_v1: 13.5 GiB allocated on the T4
EXPECTED_SHA256 = {            # Kaggle may mount a previous dataset version right after an upload
    "adapt_italian.py": "73a5085c0665fd9fe4e2281bad5ade9f7a4d7a4ccb0447771a4d87a517a72497",
    "tests/test_adapt_italian.py": "4bc07d42e8d74e5c6f7cae3f8aeac0f63c3ab774bb50cf43fcff02ce944e7257",
    "scripts/evaluate_loss_it.py": "9a6442d61792781509d6e48c370bbe1006597126761f5df3a47ccc83243ffea4",
    "tests/test_evaluate_loss_it.py": "a618ddfb04f31d58d9024d644ed85c9cada1ab7289462de57ffaa3622c73cb8b",
    "scripts/evaluate.py": "b7598a137ffd17fa0b368a3b9caed542cfa411dd27d95788eb63b75eb4ffdc4f",
    "tests/test_evaluate.py": "a92ea43a4860a8dac1e2ebdb6a3f2b29f0f32e7ea74988534aa5439c3ad66425",
    "train.py": "803b4d496e3bfe1e4124d0b329b7d3117cab113191c680b256a023c4263c91b8",
}
report = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": [], "runs": {},
          "note": "pilot on Kaggle T4 (fp16, sdpa); development run, selects the peak LR only",
          "plan": {"lr_scales": LR_SCALES, "replay_share": 0.2, "end_tokens": END_TOKENS,
                   "stable_step": STABLE_STEP, "max_english_loss": MAX_ENGLISH_LOSS, "tie_bpb": TIE_BPB,
                   "micro_batch": MICRO_BATCH, "eval_interval": 25, "seed": 1337}}


def save():
    REPORT.write_text(json.dumps(report, indent=2) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd, check=True, log=None):
    print(f"\n[{time.strftime('%H:%M:%S')}] $ {cmd}", flush=True)
    start = time.time()
    result = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], cwd=REPO)
    step = {"cmd": cmd, "returncode": result.returncode, "seconds": round(time.time() - start, 1)}
    report["steps"].append(step)
    if log is not None:
        log.append(step)
    save()
    print(f"[{time.strftime('%H:%M:%S')}] exit {result.returncode} after {time.time() - start:.0f} s", flush=True)
    if check and result.returncode:
        raise SystemExit(f"FAILED ({result.returncode}): {cmd}")
    return result.returncode


def events(out, kind):
    path = out / "metrics.jsonl"
    if not path.exists():
        return []
    return [r for r in map(json.loads, path.read_text().splitlines()) if r["event"] == kind]


def select_lr(runs):
    """The pre-declared rule (templates/PROPOSAL.md): lowest full-dev Italian bpb among complete runs with
    English CE <= 3.5; a difference below 0.01 bpb is a tie and the lower LR wins."""
    eligible = [(n, e) for n, e in runs.items()
                if e.get("status") == "complete" and "full_final" in e
                and e["full_final"]["english_loss"] <= MAX_ENGLISH_LOSS]
    if not eligible:
        return {"chosen_lr_scale": None, "excluded": list(runs),
                "status": "no run passed the rule: rethink before the 3090"}
    best = min(e["full_final"]["italian_bpb"] for _, e in eligible)
    tied = [(n, e) for n, e in eligible if e["full_final"]["italian_bpb"] - best < TIE_BPB]
    chosen = min(tied, key=lambda ne: ne[1]["lr_scale"])
    return {"chosen_lr_scale": chosen[1]["lr_scale"], "best_italian_bpb": best,
            "tied_within_0.01": [n for n, _ in tied], "eligible": [n for n, _ in eligible],
            "excluded": [n for n in runs if n not in dict(eligible)],
            "rule": "lowest full-dev Italian bpb among runs with English CE <= 3.5; "
                    "difference below 0.01 bpb = tie, lower LR wins",
            "status": "outcome of the rule; to be confirmed by the group and recorded in PROPOSAL.md"}


def main():
    # 1) Exact code (sha256 + CODE_VERSION.txt written by kaggle/sync_code.sh) and Italian corpus.
    hits = [Path(h).parent for h in glob.glob("/kaggle/input/**/adapt_italian.py", recursive=True)]
    if not hits:
        raise SystemExit("Code dataset with adapt_italian.py not found")
    code = sorted(hits, key=lambda p: len(str(p)))[0]
    for name, digest in EXPECTED_SHA256.items():
        actual = sha256(code / name)
        if actual != digest:
            raise SystemExit(f"Stale code dataset: {name} sha256 {actual[:12]} != expected {digest[:12]}")
    if not (code / "CODE_VERSION.txt").exists():
        raise SystemExit("CODE_VERSION.txt missing: upload the code with kaggle/sync_code.sh")
    report["code_version"] = (code / "CODE_VERSION.txt").read_text()
    shutil.copy(code / "CODE_VERSION.txt", WORK / "CODE_VERSION.txt")
    shutil.copytree(code, REPO, ignore=shutil.ignore_patterns("__pycache__"))
    corpora = [Path(m).parent for m in glob.glob("/kaggle/input/**/fineweb2_ita_3b/metadata.json", recursive=True)]
    if not corpora:
        raise SystemExit("Italian corpus fineweb2_ita_3b/ not found")
    CORPUS = sorted(corpora, key=lambda p: len(str(p)))[0]
    report["code_source"], report["corpus"] = str(code), str(CORPUS)
    save()

    # 2) Environment (docs/PROTOCOL.md: GPU model/UUID, driver, PyTorch/CUDA, CPU/RAM/storage, packages).
    run(f"nvidia-smi -L | tee {WORK}/gpu_uuid.txt", check=False)
    run(f"nvidia-smi -q > {WORK}/nvidia_smi_q.txt; nvidia-smi", check=False)
    run(f"(lscpu; echo; free -h; echo; df -h /tmp /kaggle/working) > {WORK}/machine.txt; cat {WORK}/machine.txt",
        check=False)
    run("grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt")
    run(f"{sys.executable} -m pip install -q -r /tmp/requirements_no_torch.txt")
    run(f"{sys.executable} -m pip install -q -r requirements-eval.txt")
    run(f"{sys.executable} -m pip freeze > {WORK}/pip_freeze.txt")
    run(f"{sys.executable} -c \"import torch; assert torch.cuda.is_available(), 'no CUDA GPU'; "
        f"print('GPU:', torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)\" "
        f"| tee {WORK}/torch_version.txt")

    # 3) Tests of the code this pilot uses, then the 50B checkpoint and the course English corpus.
    for test in ("test_adapt_italian.py", "test_evaluate_loss_it.py", "test_evaluate.py"):
        run(f"{sys.executable} -m unittest discover -s tests -p {test} -v")
    run(f"{sys.executable} scripts/download_checkpoints.py --checkpoint 50b")
    run(f"{sys.executable} scripts/verify_artifacts.py --checkpoints 50b")
    run(f"{sys.executable} scripts/download_data.py --data-dir {ENGLISH}")
    run(f"ls -la {ENGLISH}; df -h /tmp", check=False)

    # 4) The three runs, each followed by its evaluations. A failed or stopped run does not stop the others.
    COMMON = (f"--italian-dir {CORPUS} --english-dir {ENGLISH} --replay-share 0.2 --end-tokens {END_TOKENS} "
              f"--micro-batch {MICRO_BATCH} --eval-interval 25 --log-interval 1 --save-interval 1000 "
              f"--max-english-loss {MAX_ENGLISH_LOSS} --dtype fp16 --attn sdpa --seed 1337")
    EVAL = f"--data-dir {CORPUS} --english --batch-size 4 --dtype fp16 --attn sdpa"
    MODELS.mkdir(exist_ok=True)
    for scale in LR_SCALES:
        name = f"lr_{scale:g}"
        out = RUNS / name
        entry = {"lr_scale": scale, "out_dir": str(out), "steps": []}
        report["runs"][name] = entry
        started = time.time()
        code_ = run(f"{sys.executable} adapt_italian.py {COMMON} --lr-scale {scale} --out-dir {out} "
                    f"--init-checkpoint {CKPT} --init-sha256 {CKPT_SHA}", check=False, log=entry["steps"])
        entry["train_seconds"] = round(time.time() - started, 1)
        stopped = events(out, "stopped")
        entry["status"] = ("complete" if code_ == 0 and (out / "final.pt").exists()
                           else "stopped" if code_ == 3 else "failed")
        entry["stop_reason"] = stopped[0].get("reason") if stopped else None
        train = events(out, "train")
        if train:
            steady = sorted(e["tokens_per_second"] for e in train[2:]) or [train[-1]["tokens_per_second"]]
            entry["train"] = {
                "updates": len(train),
                "loss_by_update": [round(e["loss"], 4) for e in train],
                "lr_factor_by_update": [round(e["lr_factor"], 4) for e in train],
                "tokens_per_second_median": steady[len(steady) // 2],
                "peak_allocated_gib_max": max(e.get("peak_memory_gib", 0) for e in train),
                "peak_reserved_gib_max": max(e.get("peak_reserved_gib", 0) for e in train),
                "skipped_updates": train[-1]["skipped_updates"],
            }
        entry["quick_evaluations"] = [{k: e[k] for k in ("step", "italian_loss", "italian_bpb", "english_loss")}
                                      for e in events(out, "evaluation")]
        complete = events(out, "complete")
        if complete:
            entry["tokens_by_source"] = complete[0]["tokens_by_source"]
            entry["final_checkpoint_sha256"] = complete[0]["checkpoint_sha256"]
        for f in ("metrics.jsonl", "run_info.json"):
            if (out / f).exists():
                shutil.copy(out / f, WORK / f"{name}_{f}")
        save()

        # Full evaluations: before the decay (update 146) and final.
        for label, ckpt in (("before_decay", out / f"stable_{STABLE_STEP:06d}.pt"), ("final", out / "final.pt")):
            if not ckpt.exists():
                continue
            dest = WORK / f"{name}_full_eval_{label}.json"
            if run(f"{sys.executable} scripts/evaluate_loss_it.py --checkpoint {ckpt} {EVAL} --out {dest} "
                   f"2>&1 | stdbuf -oL tr '\\r' '\\n'", check=False, log=entry["steps"]) == 0:
                r = json.loads(dest.read_text())
                entry[f"full_{label}"] = {"italian_loss": r["italian"]["dev"]["loss"],
                                          "italian_bpb": r["italian"]["dev"]["bits_per_byte"],
                                          "english_loss": r["english"]["loss"], "step": r["step"],
                                          "checkpoint_sha256": r["checkpoint_sha256"]}
            save()

        # English benchmarks and the kept model (final checkpoint only).
        final = out / "final.pt"
        if final.exists():
            dest = WORK / f"{name}_benchmarks.json"
            if run(f"{sys.executable} scripts/evaluate.py --checkpoint {final} --data-dir baselines/validation "
                   f"--batch-size 8 --attn sdpa --dtype fp16 --out {dest} 2>&1 | stdbuf -oL tr '\\r' '\\n'",
                   check=False, log=entry["steps"]) == 0:
                res = json.loads(dest.read_text())["results"]
                # raw and normalized accuracy with their standard errors (docs/PROTOCOL.md)
                entry["benchmarks"] = {t: {k: v for k, v in res[t].items() if k.startswith("acc")} for t in res}
            state = torch.load(final, map_location="cpu", weights_only=False)
            kept = MODELS / f"pilot_{name}_final_weights.pt"
            torch.save({k: state[k] for k in ("model", "model_config", "step", "schedule", "args")}, kept)
            del state
            entry["kept_model"] = {"path": str(kept.relative_to(WORK)), "sha256": sha256(kept),
                                   "bytes": kept.stat().st_size,
                                   "note": "weights only (no optimizer); loadable by evaluate_loss_it.py and evaluate.py"}
        entry["total_seconds"] = round(time.time() - started, 1)
        save()
        shutil.rmtree(out, ignore_errors=True)  # full checkpoints (about 1.4 GB each) are not kept
        run("df -h /tmp /kaggle/working", check=False)

    # 5) The pre-declared selection rule (templates/PROPOSAL.md).
    report["selection"] = select_lr(report["runs"])
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    print(json.dumps({"selection": report["selection"],
                      "runs": {n: {k: e.get(k) for k in ("status", "stop_reason", "full_before_decay", "full_final")}
                               for n, e in report["runs"].items()}}, indent=2))


if __name__ == "__main__":
    main()
