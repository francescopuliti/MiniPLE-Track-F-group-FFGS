"""Fill the course's result metadata (templates/result.json) for our four final models: A, B, C1 and C2.

The course template describes one run. We fill it for B, the treatment the hypothesis is about, in
miniple-challenge/templates/result.json, and write the same structure for A (control), C1 and C2 (ablation)
next to it as result_A.json, result_C1.json and result_C2.json.

Every number is read from the run records in vast/records/ (run_info.json, segments.jsonl, metrics.jsonl.gz,
hashes.json, the evaluation outputs and the session environment), so the files can be rebuilt at any time:

    python analysis/make_result_json.py

The only values written by hand are the descriptions below and the GPU-hours of each arm, which come from the
experiment ledger in templates/PROPOSAL.md (training + branches + evaluations of that arm).
"""

import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "miniple-challenge"
TEMPLATES = REPO / "templates"
DEC = "vast/records/rtx3090_20261211"
ABL = "vast/records/rtx3090_20261221"

BASE_SHA256 = "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898"   # course 50B, final_l3_mix.pt
BASE_TOKENS = 49_999_872_000                                                          # its training tokens

ARMS = {
    "B": {"record": DEC, "out": "result.json", "share": "20%", "gpu_hours": 5.6, "test": True,
          "role": "treatment: 20% English replay",
          "hypothesis": ("With a fixed budget of 1B adaptation tokens, 20% English replay (the 50B's final mixture: "
                         "50% Ultra-FineWeb L2, 25% L3 QA, 25% L3 style) keeps the rise of the English validation CE "
                         "at most half of the rise without replay (control A), at a cost of at most 2% in Italian "
                         "dev bits per byte. Prediction fixed before the runs; result: 22.4% of A's rise, +1.69% "
                         "Italian, both met.")},
    "A": {"record": DEC, "out": "result_A.json", "share": "0%", "gpu_hours": 5.6, "test": True,
          "role": "control: Italian only, no replay",
          "hypothesis": "Control arm of the main comparison: the same adaptation as B with 0% English replay."},
    "C1": {"record": ABL, "out": "result_C1.json", "share": "10%", "gpu_hours": 6.6, "test": False,
           "role": "ablation: 10% English replay",
           "hypothesis": ("Ablation (added 21 December 2026, after the A and B results): B with only the replay "
                          "share changed, to describe the shape of the trade-off. No threshold; single seed.")},
    "C2": {"record": ABL, "out": "result_C2.json", "share": "40%", "gpu_hours": 6.9, "test": False,
           "role": "ablation: 40% English replay",
           "hypothesis": ("Ablation (added 21 December 2026, after the A and B results): B with only the replay "
                          "share changed, to describe the shape of the trade-off. No threshold; single seed.")},
}


def read_json(path):
    return json.loads((ROOT / path).read_text())


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(ROOT / path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def build(arm):
    spec = ARMS[arm]
    rec = spec["record"]
    run = f"{rec}/runs/{arm}"
    info = read_json(f"{run}/run_info.json")
    sched = info["schedule"]["run"]
    segments = read_jsonl(f"{run}/segments.jsonl")
    starts = [s for s in segments if s["event"] == "segment_start"]
    ends = [s for s in segments if s["event"] == "segment_end"]
    metrics = read_jsonl(f"{run}/metrics.jsonl.gz")
    done = next(m for m in metrics if m["event"] == "complete")
    evals = [m["tokens"] for m in metrics if m["event"] == "evaluation"]
    final_sha = read_json(f"{run}/hashes.json")["final.pt"]
    session = starts[0]["session"]
    env = read_json(f"{rec}/sessions/{session}/environment.json")
    gpu, sw = env["gpu"], env["software"]
    ev = f"{rec}/evals/{arm}"
    it_dev = read_json(f"{ev}/it_dev.json")
    en_val = read_json(f"{ev}/en_val.json")
    commit = starts[0]["code_version"].split()[1]
    tag = {"f96351a1aef668112e6f00351631dcc2cd3f2e7e": "vast-code-v1",
           "1a8b4b73ff1f999828b1ed5f863ee0c7a9747535": "vast-code-v2"}[commit]
    tokens = done["tokens_by_source"]
    total = done["tokens"]
    english = total - tokens["it"]
    for path in (f"{ev}/it_dev.json", f"{ev}/en_val.json"):
        if read_json(path)["checkpoint_sha256"] != final_sha:
            raise SystemExit(f"{path} does not score the final checkpoint of {arm}")

    test = None
    if spec["test"]:
        t = read_json(f"{DEC}/evals/final_test/{arm}.json")
        if t["checkpoint_sha256"] != final_sha:
            raise SystemExit(f"final test of {arm} does not score its final checkpoint")
        test = {"file": f"{DEC}/evals/final_test/{arm}.json",
                "italian_test_bits_per_byte": t["italian"]["test"]["bits_per_byte"],
                "italian_test_loss": t["italian"]["test"]["loss"]}

    return {
        "schema_version": 1,
        "status": "completed",
        "track": "F (Italian model), starting condition 1: continued pretraining of the supplied 50B English model",
        "run_name": f"{arm} ({spec['role']}); record {rec}/RUN.md",
        "hypothesis": spec["hypothesis"],
        "code_revision_or_patch": (f"commit {commit} (tag {tag}) of this repository; per-file SHA256 of the code "
                                   f"that ran in {run}/code_sha256.json"),
        "command": " ".join(starts[0]["command"]),
        "seed": sched["seed"],
        "starting_condition": ("weights of the supplied 50B checkpoint (miniple-50b.pt / final_l3_mix.pt, course "
                               "release v1.1.0) only; a fresh MuonAdamW optimizer of the same type; re-warmed "
                               "warmup-stable-decay schedule"),
        "base_checkpoint_sha256": sched["init_checkpoint_sha256"],
        "inherited_training_tokens": BASE_TOKENS,
        "parameters": {"unique_total_during_training": it_dev["parameters"], "trainable": it_dev["parameters"],
                       "active_per_token": it_dev["parameters"], "auxiliary": 0, "deployed": it_dev["parameters"]},
        "data": {
            "manifest": ("Italian corpus data_it_v3: kaggle/runs/data_it_v3/ (metadata.json, data.sha256, excluded "
                         "benchmark documents); English: the course's prepared 3B corpus, "
                         "miniple-challenge/baselines/3b/data.sha256"),
            "tokenizer_sha256": en_val["tokenizer_sha256"],
            "validation_sha256": en_val["validation_sha256"],
            "sources_and_revisions": [
                {"source": "HuggingFaceFW/fineweb-2, config ita_Latn", "revision": it_dev["italian_source"]["revision"],
                 "licence": "ODC-By 1.0", "files_sha256": {k: sched["data_sha256"][k] for k in ("train_it.bin", "dev_it.bin")}},
                # English replay sources only for the arms that read them (A reads none)
                *([{"source": "openbmb/Ultra-FineWeb (L2), course prepared stream decay_l2.bin",
                    "revision": "02c85641e3d19a854be2e09139c25adaa9518063", "sha256": sched["data_sha256"]["decay_l2.bin"]},
                   {"source": "openbmb/Ultra-FineWeb-L3 (QA and Multi-Style), course prepared streams",
                    "revision": "bc3b1ba986fcaef6871b9790a413b16267c2de0f",
                    "sha256": {k: sched["data_sha256"][k] for k in ("decay_l3_qa.bin", "decay_l3_style.bin")}}]
                  if "decay_l2.bin" in sched["data_sha256"] else []),
            ],
            "mixture_by_token_count": {
                "italian": tokens["it"], "english_l2": tokens.get("l2", 0), "english_l3_qa": tokens.get("qa", 0),
                "english_l3_style": tokens.get("style", 0), "english_share": english / total,
                "sequences_per_update": sched["rows_per_update"]},
            "nonpadding_token_exposures": total,
            "replayed_tokens": sum(s.get("replayed_updates") or 0 for s in starts) * sched["tokens_per_update"],
            "auxiliary_prediction_events": 0,
            "sft_unmasked_response_tokens": None,
            "note": ("'replayed_tokens' counts work repeated after an interruption (none: one uninterrupted "
                     "segment). The English replay of the experiment is the English part of the mixture above. "
                     "Each source is read once, in order, from its start: no repeated exposure within the run."),
        },
        "training": {
            "effective_batch_tokens": sched["tokens_per_update"],
            "context_length": sched["seq_len"],
            "optimizer_and_schedule": (f"Muon (hidden matrices, peak LR {sched['muon_peak_lr']}) + AdamW (other "
                                       f"parameters, peak LR {sched['adamw_peak_lr']}), the 50B's values (LR scale "
                                       f"{sched['lr_scale']}, chosen in the Kaggle pilot); weight decay "
                                       f"{sched['optimizer']['weight_decay']}, betas {sched['optimizer']['beta1']}/"
                                       f"{sched['optimizer']['beta2']}, grad clip {sched['optimizer']['grad_clip']}; "
                                       f"linear warmup {sched['warmup_steps']} updates, constant, linear decay to 0 "
                                       f"from update {info['schedule']['decay_start']} of {info['schedule']['end_steps']} "
                                       f"(last {sched['decay_fraction']:.0%}); full-vocabulary softmax"),
            "precision": "bf16 autocast (torch.bfloat16), FlashAttention 2, Liger fused cross-entropy",
            "eval_grid_tokens": 250 * sched["tokens_per_update"],
            "all_attempts_gpu_hours": spec["gpu_hours"],
            "gpu_hours_note": ("this arm only (training, branches, evaluations) from the PROPOSAL ledger; all RTX 3090 "
                               "work of the project: two sessions, about 34.9 instance-hours, 8.59 US dollars; Kaggle "
                               "T4 development about 8.5 GPU-hours"),
        },
        "evaluation": {
            "final_ce": en_val["loss"],
            "target_ce": 3.0082439556717873,
            "target_reached": None,
            "target_note": ("not applicable: the CE target belongs to the scratch-training tracks (A-D). Track F measures Italian quality "
                            "and English retention; final_ce is the English validation CE on the frozen 128x2048 "
                            f"protocol (50B start: 2.7996)."),
            "preceding_evaluation": None,
            "qualifying_evaluation": None,
            "italian_dev": {"file": f"{ev}/it_dev.json", "bits_per_byte": it_dev["italian"]["dev"]["bits_per_byte"],
                            "loss": it_dev["italian"]["dev"]["loss"], "windows": it_dev["italian"]["dev"]["windows"]},
            "actual_evaluation_token_positions": evals,
            "checkpoint_sha256": final_sha,
            "benchmark_outputs": [f"{ev}/en_bench.json", f"{ev}/it_bench/summary.json",
                                  f"{ev}/it_bench/records.jsonl.gz"],
            "task_specific_outputs": [f"{ev}/it_dev.json", f"{ev}/en_val.json", "analysis/stats/"],
            "test_set_status": ({"status": "scored once, at the end of the main runs (12 December 2026)", **test}
                                if test else "not scored: the ablation uses the dev split only (decided 21 December)"),
        },
        "timing": {
            "definition": ("process seconds of the training segment (adapt_italian.py from start to exit, "
                           "compilation included, evaluations of the endpoint excluded)"),
            "process_to_target_seconds": None,
            "training_start_to_target_seconds": None,
            "training_process_seconds": sum(e["seconds_process"] for e in ends),
            "compile_cache_policy": (f"fresh Inductor/Triton caches per segment ({starts[0]['env']['TORCHINDUCTOR_CACHE_DIR'].split('/caches/')[1]}), "
                                     "torch.compile mode max-autotune-no-cudagraphs"),
            "segments_and_interruptions": [
                {"segment": s["segment"], "started_utc": s["started_utc"], "finished_utc": e["finished_utc"],
                 "from_update": s["from_update"], "outcome": e["outcome"], "seconds_process": e["seconds_process"],
                 "downtime_seconds": s["downtime_seconds"]} for s, e in zip(starts, ends)],
            "preprocessing_seconds": {"italian_corpus_preparation_kaggle_cpu": 10578.9,
                                      "note": "shared by all arms; record kaggle/runs/data_it_v3/"},
            "peak_allocated_gib": max(e["peak_memory_gib"] for e in ends),
            "peak_reserved_gib": max(e["peak_reserved_gib"] for e in ends),
        },
        "environment": {
            "gpu_model_and_uuid": f"{gpu['name']} {gpu['uuid']}",
            "gpu_power_clock_policy": (f"power limit {gpu['power.limit']} set by the host and not changed by us; max SM "
                                       f"clock {gpu['clocks.max.sm']}; full report in {rec}/sessions/{session}/nvidia_smi_q.txt"),
            "driver_cuda_pytorch": (f"driver {gpu['driver_version']} (CUDA {gpu['driver_cuda_version']}), PyTorch "
                                    f"{sw['torch']}, CUDA runtime {sw['torch_cuda']}, flash-attn {sw['flash_attn']}, "
                                    f"Liger {sw['liger_kernel']}, Triton {sw['triton']}, Python {sw['python']}"),
            "package_versions_file": f"vast/constraints_3090.txt; pip freeze in {rec}/sessions/{session}/environment.txt",
            "cpu_ram_storage": (f"{env['machine']['cpu_model']}, {env['machine']['cpus']} CPUs, "
                                f"{env['machine']['meminfo'][0].split()[1]} kB RAM, {env['machine']['disk_gib']['total']} GiB disk"),
            "compile_and_thread_settings": (f"torch.compile on (max-autotune-no-cudagraphs); OMP_NUM_THREADS "
                                            f"{starts[0]['env']['OMP_NUM_THREADS']}, TORCHINDUCTOR_COMPILE_THREADS "
                                            f"{starts[0]['env']['TORCHINDUCTOR_COMPILE_THREADS']}; micro-batch "
                                            f"{info['environment']['micro_batch']} x {info['environment']['grad_accum']} accumulation"),
        },
        "correctness_checks": [
            "course preflight on the instance (docs/SETUP.md order): starter check, CPU tests, artifact and data hashes",
            "adapt_italian.py tests: exact mixture shares, schedule, weights-only start, data order and isolation from "
            "dev/test/validation, resume equivalence, branch equivalence (tests/test_adapt_italian.py)",
            "smoke run on the RTX 3090 with an interruption and resume (loss 3.0414 before, 3.0413 after)",
            "the 50B reproduces the course reference on the same machine (English CE 2.7996, benchmarks to 4 digits)",
            "decontamination: every document containing benchmark text removed from train, dev and test (data_it_v3)",
            "divergence rule (PROPOSAL) applied to every logged training loss: never triggered; no NaN, 0 skipped updates",
            "B evaluated again on the second machine (21 December): every number identical to 12 December",
            "every Italian benchmark score recomputed from the per-question records equals the evaluator's "
            "(analysis/benchmark_stats.py)",
        ],
        "limitations": [
            "one seed: results are preliminary",
            "1B adaptation tokens only; nothing is measured beyond 1B",
            "English results are development-set results (the frozen validation is public)",
            "the learning rate was chosen in a short Kaggle pilot (about 1% of a run) and favours Italian",
            "course tokenizer kept (English BPE: about 2.75 bytes per token on Italian against 4.67 on English)",
            "Italian corpus from 1 of the 85 FineWeb2 ita_Latn train files (about 1.1% of its documents)",
            "most Italian benchmarks are near chance for a model of this size; Evalita scores mostly reflect answer bias",
            *(["second RTX 3090 session capped at 200 W by its host: about 37% slower; results are unaffected "
               "(B evaluated identically on both machines)"] if rec == ABL else []),
        ],
    }


def main():
    for arm, spec in ARMS.items():
        path = TEMPLATES / spec["out"]
        path.write_text(json.dumps(build(arm), indent=2, ensure_ascii=False) + "\n")
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
