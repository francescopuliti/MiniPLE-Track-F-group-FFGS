"""MiniPLE Track F -- smoke test of adapt_italian.py on the real 50B (Kaggle T4).

Not an experiment: it checks that the adaptation script runs end to end on the real model and data,
and measures what the pilot needs (micro-batch that fits a T4, speed, memory, fp16 behaviour).
  1. unit tests of adapt_italian.py;
  2. 50B checkpoint and course English corpus downloaded and verified (English corpus in /tmp only:
     the L3 notice forbids rehosting, nothing of it is saved as output);
  3. memory probe: largest micro-batch (dividing 80) that fits with margin, fp16 + sdpa;
  4. a 24-update run (20% replay, LR 1/2 x the 50B peak, warmup 8, decay from 19, branch point at 16);
  5. resume from the update-20 checkpoint and compare with the uninterrupted run;
  6. branch from the update-13 stable checkpoint, decayed to 16 updates.
Development numbers only (T4, fp16, sdpa).

Output: /kaggle/working/smoke_report.json, probe_*.json, metrics of the three runs.
"""
import glob
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

WORK = Path("/kaggle/working")
REPO = Path("/tmp/miniple-challenge")
ENGLISH = Path("/tmp/ultrafineweb_3b")
RUNS = Path("/tmp/smoke")
REPORT = WORK / "smoke_report.json"
TPU = 80 * 2048  # tokens per update
CKPT = "baselines/50b/final_l3_mix.pt"
CKPT_SHA = "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898"
EXPECTED_SHA256 = {
    "adapt_italian.py": "095a22d27b111631afff20e4f0a1781c052f755527c0279839008d0e9188a357",
    "tests/test_adapt_italian.py": "8987813eff3610a7deeb3ab3520dcca86a26f2e0b6704858086c58f2b0332d6a",
}
report = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": [],
          "note": "smoke test on Kaggle T4 (fp16, sdpa); development only, not an experiment"}


def save():
    REPORT.write_text(json.dumps(report, indent=2) + "\n")


def run(cmd, check=True):
    print(f"\n[{time.strftime('%H:%M:%S')}] $ {cmd}", flush=True)
    start = time.time()
    result = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], cwd=REPO)
    report["steps"].append({"cmd": cmd, "returncode": result.returncode, "seconds": round(time.time() - start, 1)})
    save()
    print(f"[{time.strftime('%H:%M:%S')}] exit {result.returncode} after {time.time() - start:.0f} s", flush=True)
    if check and result.returncode:
        raise SystemExit(f"FAILED ({result.returncode}): {cmd}")
    return result.returncode


# 1) Code (exact files required: Kaggle can mount the previous dataset version) and Italian corpus.
hits = [Path(h).parent for h in glob.glob("/kaggle/input/**/adapt_italian.py", recursive=True)]
if not hits:
    raise SystemExit("Code dataset with adapt_italian.py not found")
code = sorted(hits, key=lambda p: len(str(p)))[0]
for name, digest in EXPECTED_SHA256.items():
    actual = hashlib.sha256((code / name).read_bytes()).hexdigest()
    if actual != digest:
        raise SystemExit(f"Stale code dataset: {name} sha256 {actual[:12]} != expected {digest[:12]}")
shutil.copytree(code, REPO, ignore=shutil.ignore_patterns("__pycache__"))
corpora = [Path(m).parent for m in glob.glob("/kaggle/input/**/fineweb2_ita_3b/metadata.json", recursive=True)]
if not corpora:
    raise SystemExit("Italian corpus fineweb2_ita_3b/ not found")
CORPUS = sorted(corpora, key=lambda p: len(str(p)))[0]
report["code_source"], report["corpus"] = str(code), str(CORPUS)
save()

# 2) Environment, tests, 50B checkpoint, English corpus.
run("nvidia-smi", check=False)
run("df -h /tmp /kaggle/working", check=False)
run("grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt")
run(f"{sys.executable} -m pip install -q -r /tmp/requirements_no_torch.txt")
run(f"{sys.executable} -c \"import torch; assert torch.cuda.is_available(), 'no CUDA GPU'; "
    f"print('GPU:', torch.cuda.get_device_name(0), torch.__version__)\"")
run(f"{sys.executable} -m unittest discover -s tests -p test_adapt_italian.py -v")
run(f"{sys.executable} scripts/download_checkpoints.py --checkpoint 50b")
run(f"{sys.executable} scripts/verify_artifacts.py --checkpoints 50b")
run(f"{sys.executable} scripts/download_data.py --data-dir {ENGLISH}")
run(f"ls -la {ENGLISH}; df -h /tmp", check=False)

# 3) Memory probe: one process per micro-batch, real weights, random tokens, full update with fp16.
PROBE = Path("/tmp/probe.py")
PROBE.write_text(r'''
import json, sys, time
from types import SimpleNamespace
import torch
sys.path.insert(0, "/tmp/miniple-challenge")
from model import MiniPLE, MiniPLEConfig
from train import make_optimizer
mb = int(sys.argv[1])
state = torch.load("baselines/50b/final_l3_mix.pt", map_location="cpu", weights_only=False)
cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
cfg.attn_backend, cfg.loss_backend = "sdpa", "auto"
model = MiniPLE(cfg)
model.load_state_dict(state["model"])
del state
model.cuda().train()
opt = make_optimizer(model, SimpleNamespace(lr=3e-4, muon_lr=4e-4, weight_decay=0.1, beta1=0.9, beta2=0.95,
                                            muon_momentum=0.95, muon_ns_steps=5, compile=False), torch.device("cuda"))
scaler = torch.amp.GradScaler("cuda")
x = torch.randint(0, 32768, (mb, 2049), device="cuda")
torch.cuda.reset_peak_memory_stats()
times = []
for _ in range(3):
    torch.cuda.synchronize(); t = time.time()
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(x[:, :-1], x[:, 1:])
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); times.append(time.time() - t)
print("PROBE " + json.dumps({"micro_batch": mb, "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                             "seconds_per_micro_batch": min(times[1:]),
                             "tokens_per_second_incl_optimizer": mb * 2048 / min(times[1:])}))
''')
report["probe"] = []
MICRO = None
for mb in (20, 16, 10, 8, 5, 4):
    out = WORK / f"probe_{mb}.txt"
    code_ = run(f"{sys.executable} {PROBE} {mb} 2>&1 | tee {out}", check=False)
    lines = [l for l in out.read_text().splitlines() if l.startswith("PROBE ")]
    entry = json.loads(lines[-1][6:]) if (code_ == 0 and lines) else {"micro_batch": mb, "failed": True}
    report["probe"].append(entry)
    save()
    if not entry.get("failed") and entry["peak_gib"] <= 13.5:  # margin on 15 GiB for evaluation and data
        MICRO = mb
        break
if MICRO is None:
    raise SystemExit("no micro-batch fits on this GPU")
report["chosen_micro_batch"] = MICRO
save()

# 4) The smoke run: 24 updates, 20% replay, LR 1/2 x, warmup 8, branch point at 16 (decay from 13).
COMMON = (f"--italian-dir {CORPUS} --english-dir {ENGLISH} --replay-share 0.2 --lr-scale 0.5 "
          f"--warmup-tokens {8 * TPU} --micro-batch {MICRO} --eval-interval 8 --log-interval 1 "
          f"--max-english-loss 3.5 --dtype fp16 --attn sdpa")
MAIN, RESUMED, BRANCH = RUNS / "main", RUNS / "resumed", RUNS / "branch"
run(f"{sys.executable} adapt_italian.py {COMMON} --out-dir {MAIN} --init-checkpoint {CKPT} "
    f"--init-sha256 {CKPT_SHA} --end-tokens {24 * TPU} --branch-tokens {16 * TPU} --save-interval 10")
# 5) Resume from the checkpoint saved after update 20 (larger micro-batch would change nothing: same data).
RESUMED.mkdir(parents=True)
shutil.copy(MAIN / "latest.pt", RESUMED / "latest.pt")
run(f"{sys.executable} adapt_italian.py {COMMON} --out-dir {RESUMED} --resume {RESUMED / 'latest.pt'} "
    f"--end-tokens {24 * TPU} --save-interval 10")
# 6) Branch: from the stable checkpoint at update 13, decayed to 16 updates.
run(f"{sys.executable} adapt_italian.py {COMMON} --out-dir {BRANCH} --branch-from {MAIN / 'stable_000013.pt'} "
    f"--end-tokens {16 * TPU} --save-interval 10")

# 7) Summary.
import torch  # noqa: E402


def events(out, kind):
    return [r for r in map(json.loads, (out / "metrics.jsonl").read_text().splitlines()) if r["event"] == kind]


main_final = torch.load(MAIN / "final.pt", map_location="cpu", weights_only=False)["model"]
resumed_final = torch.load(RESUMED / "final.pt", map_location="cpu", weights_only=False)["model"]
diff = max(float((main_final[k].float() - resumed_final[k].float()).abs().max()) for k in main_final)
scale = max(float(main_final[k].float().abs().max()) for k in main_final)
train = events(MAIN, "train")
steady = [e["tokens_per_second"] for e in train[2:]]
report["main"] = {
    "updates": len(train), "first_loss": train[0]["loss"], "last_loss": train[-1]["loss"],
    "loss_by_update": [round(e["loss"], 4) for e in train],
    "lr_factor_by_update": [round(e["lr_factor"], 4) for e in train],
    "tokens_per_second_median": sorted(steady)[len(steady) // 2],
    "peak_memory_gib_max": max(e.get("peak_memory_gib", 0) for e in train),
    "skipped_updates": train[-1]["skipped_updates"],
    "evaluations": [{k: e[k] for k in ("step", "italian_loss", "italian_bpb", "english_loss")}
                    for e in events(MAIN, "evaluation")],
    "tokens_by_source": events(MAIN, "complete")[0]["tokens_by_source"],
}
report["resume"] = {"max_abs_weight_difference_vs_uninterrupted": diff, "max_abs_weight": scale,
                    "updates_run": len(events(RESUMED, "train")),
                    "tokens_by_source_equal": events(RESUMED, "complete")[0]["tokens_by_source"]
                    == report["main"]["tokens_by_source"]}
report["branch"] = {"lr_factor_by_update": [e["lr_factor"] for e in events(BRANCH, "train")],
                    "final_evaluation": {k: events(BRANCH, "complete")[0][k]
                                         for k in ("italian_loss", "italian_bpb", "english_loss")}}
tps = report["main"]["tokens_per_second_median"]
report["estimates_at_this_speed"] = {"pilot_run_30M_minutes": round(30e6 / tps / 60, 1),
                                     "full_3B_run_hours": round(3e9 / tps / 3600, 1)}
for name, out in (("main", MAIN), ("resumed", RESUMED), ("branch", BRANCH)):
    shutil.copy(out / "metrics.jsonl", WORK / f"metrics_{name}.jsonl")
    if (out / "run_info.json").exists():
        shutil.copy(out / "run_info.json", WORK / f"run_info_{name}.json")
report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
print(json.dumps({k: report[k] for k in ("chosen_micro_batch", "main", "resume", "branch",
                                         "estimates_at_this_speed")}, indent=2))
