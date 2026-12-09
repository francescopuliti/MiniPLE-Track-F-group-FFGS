# eval_50b_dev_v3: the 50B measured again on the decontaminated Italian dev split

- **Status:** Done (every command exit 0; control reproduced exactly)
- **Purpose:** the starting point of every comparison on the Italian dev split adopted on 9 December 2026 (`data_it_v3`). `templates/PROPOSAL.md` (Known risks) says that Italian dev values measured before the re-preparation, including the 50B's 2.2154 bpb (`eval_before_v1`), are measured again on the new dev and only the new values are compared. Development run.
- **Authorised:** 9 December 2026, group (Francesco Puliti): "sì, rimisura il 50B sul nuovo dev". Recorded with the go "sì, registra il run e aggiorna PROPOSAL e diario".
- **When (UTC):** pushed 2026-12-09T21:47:24Z (no queue); notebook started 2026-12-09T21:47:29Z, finished 2026-12-09T22:08:31Z (21 min, about 0.35 T4 GPU-hours).
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-eval-50b-dev-v3`, version 1. Tesla T4, GPU 0 UUID `GPU-dbc1a27e-4418-674f-4083-c10db0e25d67` (the machine had a second T4, unused), driver 580.178.04, CUDA 13.0, torch 2.11.0+cu130, sdpa. Details in `gpu_uuid.txt`, `nvidia_smi_q.txt`, `machine.txt`, `torch_version.txt`, `pip_freeze.txt`.
- **Code:** git tag `run/eval_50b_dev_v3`. The code is Kaggle dataset `francescopuliti/miniple-trackf-code` version 7 (tag `kaggle-code-v7`, commit `e442050`), with no new upload.
  - The evaluator `scripts/evaluate_loss_it.py`, its test, `train.py`, `model.py` and `tokenizer_utils.py` are unchanged since `eval_before_v1` (`kaggle-code-v2`).
  - Since `e442050`, `miniple-challenge/` has changed only in `templates/PROPOSAL.md`, which is never uploaded.
  - The notebook checks the sha256 of these five files and copies `CODE_VERSION.txt`.
- **Notebook source:** `notebook_source.py` (sha256 `d8347d036fb71b5aa4e269e353898c8ec7905e883b049cc92d6f94f9ee131ed7`), downloaded from Kaggle notebook version 1 and identical to `kaggle/eval_50b_dev_v3/eval_50b_dev_v3.py` at the tag. The notebook found commit `e44205099e` (`kaggle-code-v7`) in `CODE_VERSION.txt` (copied here).
- **Inputs:**
  - `baselines/50b/final_l3_mix.pt`, downloaded and checked by `scripts/verify_artifacts.py` (sha256 `957249a4…7898`).
  - Corpus v3: the output of `data_it_v3`. The notebook stops unless the sha256 of its `data.sha256` is `ddd0e784…ed01`, and the evaluator checks the dev file against it.
  - Corpus v2: the output of `data_it_v2`, used for the control. The notebook stops unless the sha256 of its `data.sha256` is `29b83ca9…5cf`.
- **Settings:** the same as `eval_before_v1`: full dev split, English validation (128 × 2048), sdpa attention, batch 4. There are three measurements:
  1. dev v3 in fp16, the development precision of the pilot and the later T4 runs;
  2. dev v3 in fp32, as a precision check;
  3. dev v2 in fp16, as a control. It must reproduce `eval_before_v1` (Italian CE 4.221075) within 1e-4, so that the change between v2 and v3 comes from the data, not from the run.
- **Ledger row:** `templates/PROPOSAL.md`, "eval_before v3 (Kaggle T4)".

## Checks before launch (2026-12-09)

- 6 notebook tests pass (`kaggle/eval_50b_dev_v3/test_eval_50b_dev_v3.py`):
  - the pinned hashes match the committed code and the run records;
  - the control and comparison logic;
  - the whole flow with simulated commands, and stops on wrong inputs.
- 8 mutants of the notebook, all killed. The first test version let 2 survive (evaluation flags, fp32 difference), and the tests were strengthened.

## Commands

Working directory: the repository copy `/tmp/miniple-challenge`. Exit code and seconds come from `eval_50b_dev_v3_report.json`.

| # | Command | Exit | Seconds |
|---:|---|---:|---:|
| 1 | `nvidia-smi -L \| tee /kaggle/working/gpu_uuid.txt` | 0 | 0.0 |
| 2 | `nvidia-smi -q > /kaggle/working/nvidia_smi_q.txt; nvidia-smi` | 0 | 0.8 |
| 3 | `(lscpu; echo; free -h; echo; df -h /tmp /kaggle/working) > /kaggle/working/machine.txt; cat /kaggle/working/machine.txt` | 0 | 0.1 |
| 4 | `grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt` | 0 | 0.0 |
| 5 | `/usr/bin/python3 -m pip install -q -r /tmp/requirements_no_torch.txt` | 0 | 7.2 |
| 6 | `/usr/bin/python3 -m pip freeze > /kaggle/working/pip_freeze.txt` | 0 | 1.0 |
| 7 | `/usr/bin/python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU'; print('GPU:', torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)" \| tee /kaggle/working/torch_version.txt` | 0 | 18.8 |
| 8 | `/usr/bin/python3 -m unittest discover -s tests -p test_evaluate_loss_it.py -v` | 0 | 10.2 |
| 9 | `/usr/bin/python3 scripts/download_checkpoints.py --checkpoint 50b` | 0 | 18.9 |
| 10 | `/usr/bin/python3 scripts/verify_artifacts.py --checkpoints 50b` | 0 | 3.9 |
| 11 | `/usr/bin/python3 scripts/evaluate_loss_it.py --checkpoint baselines/50b/final_l3_mix.pt --data-dir /kaggle/input/notebooks/francescopuliti/miniple-track-f-data-it-v3/fineweb2_ita_3b_v3 --english --attn sdpa --batch-size 4 --dtype fp16 --out /kaggle/working/eval_50b_v3_fp16.json` | 0 | 273.0 |
| 12 | `/usr/bin/python3 scripts/evaluate_loss_it.py --checkpoint baselines/50b/final_l3_mix.pt --data-dir /kaggle/input/notebooks/francescopuliti/miniple-track-f-data-it-v3/fineweb2_ita_3b_v3 --english --attn sdpa --batch-size 4 --dtype fp32 --out /kaggle/working/eval_50b_v3_fp32.json` | 0 | 615.5 |
| 13 | `/usr/bin/python3 scripts/evaluate_loss_it.py --checkpoint baselines/50b/final_l3_mix.pt --data-dir /kaggle/input/notebooks/francescopuliti/miniple-track-f-data-it/fineweb2_ita_3b --english --attn sdpa --batch-size 4 --dtype fp16 --out /kaggle/working/eval_50b_v2_fp16.json` | 0 | 271.6 |

## Result

Development run (Kaggle T4, sdpa, batch 4). The numbers come from `eval_50b_v3_fp16.json`, `eval_50b_v3_fp32.json` and `eval_50b_v2_fp16.json`. Each measurement scored the full dev split: 2,441 windows, 4,999,168 scored tokens.

| Measurement | Italian CE | Italian bits per byte | English CE |
|---|---:|---:|---:|
| dev v3, fp16 | 4.221147 | **2.215526** | 2.796360 |
| dev v3, fp32 | 4.221126 | 2.215515 | 2.796290 |
| dev v2, fp16 (control) | 4.221075 | 2.215437 | 2.796360 |
| `eval_before_v1`, dev v2, fp16 (2 Dec) | 4.221075 | 2.215437 | 2.796360 |

- **Control:** the dev v2 measurement reproduces `eval_before_v1` exactly; the difference is 0.0 on all three values. This is the same T4 software stack (torch 2.11.0+cu130), so the evaluation is deterministic here. Any difference between v2 and v3 therefore comes from the data alone.
- **Dev v3 against dev v2 (fp16):** Italian CE +0.00007 and bits per byte +0.00009. Only 4 of the 4,099 dev documents were replaced (5 joined), so a negligible change was expected. English is unchanged, since its validation file is the same.
- **fp32 against fp16 (dev v3):** -0.00002 CE and -0.00001 bpb in Italian; -0.00007 CE in English. This is the same agreement as in `eval_before_v1`.
- The checkpoint sha256 recorded by the evaluator is `957249a4…7898` in all three outputs.

## Decision

The 50B starting point on the adopted dev split is **2.2155 bits per byte (CE 4.2211)** in fp16 on the T4. English CE is 2.7964. From now on every development comparison on the Italian dev split uses these values. The final values are measured again on the RTX 3090 for the report.

Recorded on 9 December 2026 in `templates/PROPOSAL.md` and in the progress diary:
- the ledger row "eval_before v3 (Kaggle T4)";
- the value in Known risks;
- the Kaggle GPU-hours;
- Changes to the plan, 9 December.

## Files in this folder

| File | What it is |
|---|---|
| `RUN.md` | this card |
| `notebook_source.py` | the notebook code that ran |
| `CODE_VERSION.txt` | the code version the notebook found |
| `eval_50b_dev_v3_report.json` | commands, summaries, control and comparison |
| `eval_50b_v3_fp16.json`, `eval_50b_v3_fp32.json`, `eval_50b_v2_fp16.json` | full evaluator outputs |
| `miniple-track-f-eval-50b-dev-v3.log` | full notebook log |
| `gpu_uuid.txt`, `nvidia_smi_q.txt`, `torch_version.txt`, `machine.txt`, `pip_freeze.txt` | environment |
