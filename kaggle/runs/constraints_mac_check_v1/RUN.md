# constraints_mac_check_v1: fixed package versions for the RTX 3090, checked on the Mac

- **Status:** Done
- **Purpose:** make the RTX 3090 get the same package versions as the environment that passed every check on 10 December (`env_3090_mac_check_v1`).
  - The course installer (`scripts/install.sh`) fixes only torch, datasets, einops, Liger, FlashAttention and lm_eval. Every other package comes in its latest version on the day of installation.
  - Two earlier Kaggle failures had this kind of cause (`bench_it_check_v2`: pandas 2 against 3).
  - The new file `vast/constraints_3090.txt` lists the tested versions. `vast/run_3090.py install` hands it to pip, and stops if anything installed differs.

  This record checks, on the Mac and before renting, that the file reproduces the tested environment, and that every version can be installed on Linux x86_64 with Python 3.12.
- **Authorised:** 11 December 2026, group (Francesco Puliti): "sì, prepara il file e provalo sul Mac".
- **When (UTC):** 2026-12-11, 00:43–00:53:
  - fresh install 00:43:15–00:43:39;
  - tests and fingerprints to 00:46;
  - Linux checks 00:46–00:51;
  - final tests 00:51:42–00:53:01.
- **Where:** the Mac (Apple M5, macOS 27.2.1), CPU only.
  - **Python:** the python-build-standalone 3.12.16 of `env_3090_mac_check_v1`.
  - **Linux simulations:** pip 26.3.1, and uv 0.13.14 in a separate scratch environment. Both read the package indexes only: they do not install anything for Linux.
- **Code:** the commit that adds this folder, tagged `run/constraints_mac_check_v1`. It contains:
  - `vast/constraints_3090.txt` (sha256 `a62654c24e183e1b6aa396c647cc4548b706f934b64fc4917da4dca53618130b`);
  - the `install` changes in `vast/run_3090.py` and their tests;
  - `check_linux_wheels.py` in this folder (sha256 `999fd73f80111f2f1f75c7083ad6dfcaa038816035ae9d5469c5fbddacb26865`).
- **Inputs:**
  - `kaggle/runs/env_3090_mac_check_v1/pip_freeze.txt` (sha256 `2a821e1c…fc14`).
  - PyPI and the PyTorch `cu128` index, as they were on 11 December 2026.
  - The benchmark cache of `env_3090_mac_check_v1`, read offline.
- **Ledger row:** `templates/PROPOSAL.md`, "package versions (Mac CPU)".

## The file

`vast/constraints_3090.txt` is the tested `pip_freeze.txt`, with three changes:
- **lm_eval** is left out. pip does not accept a git link as a constraint, and `requirements-eval.txt` already pins it to a commit.
- **pip** 26.3.1 is added, because `install.sh` upgrades pip first and pip freeze does not list it.
- **torch==2.8.0** stays. It also matches the CUDA build `2.8.0+cu128` that `install.sh` takes from the PyTorch index.

FlashAttention (a pinned wheel URL), triton and the NVIDIA libraries are not listed. torch 2.8.0 fixes the last two exactly on Linux. A test checks that the file is the tested freeze plus pip, and that its torch, einops, Liger and datasets versions are the course installer's.

## Commands

`$P` is the standalone Python 3.12.16; `$V` the new environment. `PIP_CONSTRAINT=vast/constraints_3090.txt` is set for steps 1–6.

| # | Command | Exit | Duration |
|---:|---|---:|---|
| 1 | `$P -m venv $V`; then the course installer's pip commands in its order: `pip install --upgrade pip`; `pip install torch==2.8.0`; `pip install -r requirements.txt packaging ninja psutil einops==0.8.2`; `pip install --no-deps liger-kernel==0.8.4`; `pip install -r requirements-eval.txt` (`install.log`). On the Mac, torch comes from PyPI (CPU build), as on 10 December. | 0 | 24 s |
| 2 | `$V/bin/python -m pip freeze` (`pip_freeze.txt`), compared with the tested freeze | 0 | seconds |
| 3 | `python -m unittest discover -s tests` (course) and `python -m unittest test_run_3090` (launcher), in `$V` | 0 | 70 s + 18 s |
| 4 | `HF_HOME=<cache of 10 Dec> HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python scripts/evaluate_it_benchmarks.py --fingerprints-only` | 0 | about 1 min |
| 5 | `python -I check_linux_wheels.py vast/constraints_3090.txt` (`linux_wheels.txt`): for each pinned version, asks PyPI for a file installable on Linux x86_64 / CPython 3.12 | 0 | about 1 min |
| 6 | `uv pip compile linux_input.txt -c vast/constraints_3090.txt --python-version 3.12 --python-platform x86_64-manylinux_2_28 --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match` (`linux_resolution_uv.txt`). The input is everything the installer asks for apart from the two `--no-deps` wheels (`linux_input.txt`). | 0 | seconds |
| 7 | install.sh's torch step for Linux: `uv pip compile` of `torch==2.8.0` with `--index-url https://download.pytorch.org/whl/cu128`, the constraints, and nothing else | 1 | seconds |
| 8 | step 7 with `--extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match` (`step2_resolution_uv.txt`) | 0 | seconds |
| 9 | steps 7 and 8 again with pip: `pip install --dry-run --report … --platform manylinux_2_28_x86_64 … --only-binary=:all: torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128`, without and with `PIP_EXTRA_INDEX_URL=https://pypi.org/simple` (`step2_pip.txt`) | 1 / 0 | seconds |
| 10 | after the launcher change, steps 3 again in `$V` (`tests_course.log.gz`, `tests_launcher.log`), plus `test_mac_sync` (Mac python3) and the pilot tests | 0 | 80 s |

Exit 1 in steps 7 and 9 is the expected failure that the check found (see below).

Also run but not kept:
- a pip simulation of the installer's third step, replaced by step 6 because pip evaluates platform conditions for the Mac;
- a first try of step 9 without the older manylinux tags, which found nothing, because pip does not widen `--platform` by itself;
- mutation checks: four deliberate errors in `install` were each caught by the new tests.

## Result

**The file reproduces the tested environment on the Mac.**
- All 84 packages have the tested versions. pip 26.3.1 is the same too.
- The only difference: `tzdata` is no longer installed.
  - No installed package needs it on macOS or Linux; pandas asks for it only on Windows and Emscripten.
  - On 10 December it was installed together with pandas for a reason not found, and nothing required it.
- 97 course tests pass (1 skipped) and 24 launcher tests pass.
- The 41 benchmark fingerprints are identical to those of 10 December (`fingerprints.json`, sha256 `c3a31ec6…dbfe` in both).

**Every version exists for Linux x86_64 / CPython 3.12.**
- 82 have a wheel.
- `rouge_score`, `sqlitedict` and `word2number` exist only as source archives. They are pure Python and are built the same way on the Mac.

**The whole installation resolves for Linux with exactly these versions.** uv, resolving for the target platform, finds 98 packages:
- every package in the file has its pinned version;
- torch is `2.8.0+cu128`;
- the only packages not in the file are lm_eval (its pinned commit) and the exact dependencies of torch: triton 3.4.0 and 14 `nvidia-*` CUDA 12.8 libraries.

**A problem found: the torch step fails with the file alone.**
- `install.sh` takes torch only from the PyTorch index, together with torch's own dependencies.
- That index lacks three tested versions: filelock 4.4.2 (it has up to 4.2.4), setuptools 84.2.1 (up to 78.1.0) and MarkupSafe 3.0.4 (up to 3.0.3).
- With the file alone, pip stops at that step, with uv and with pip alike.
- Without the file, the 3090 would have got those older versions and a newer fsspec (2026.9.0 against the tested 2026.6.0): a different environment from the tested one.

**The fix.** When it uses the file, `run_3090.py install` sets `PIP_EXTRA_INDEX_URL=https://pypi.org/simple`, so pip may also take packages from PyPI. With it:
- the torch step resolves, with pip and with uv;
- torch still comes from the PyTorch index as `2.8.0+cu128`, which ranks above PyPI's `2.8.0`;
- the three missing versions come from PyPI.

`install.sh` itself is unchanged.

**The check on the instance.** After installing, `install` compares pip freeze with the file and stops if any version differs. Local build labels like `+cu128` are ignored. The freeze is saved under `install_logs/`. `install --no-constraints` runs the plain course installer.

Not checked here: the real installation on Linux with a GPU, FlashAttention and the CUDA libraries. It is the first step of the first RTX 3090 session, and its version check reports any difference.

## Decision

`vast/constraints_3090.txt` is used for the RTX 3090 installation, with PyPI added during installation. Recorded in `templates/PROPOSAL.md` (software environment, Our changes, Changes to the plan of 11 December, ledger), in `vast/README.md` and in the progress diary.

## Files in this folder

- `RUN.md`: this card.
- `install.log`: the commands of step 1.
- `pip_freeze.txt`: the resulting environment.
- `tests_course.log.gz`, `tests_launcher.log`: the step 10 test runs.
- `check_linux_wheels.py`, `linux_wheels.txt`: step 5.
- `linux_input.txt`, `linux_resolution_uv.txt`: step 6.
- `step2_resolution_uv.txt`: step 8.
- `step2_pip.txt`: step 9.
