#!/usr/bin/env bash
# CPU checks of the 3090 code paths that can run on the Mac: same code copy, two environments.
set -u
cd /tmp/work/env3090/copy/miniple-challenge
CK=/tmp/work/kagglecopy/miniple-challenge/baselines/50b/final_l3_mix.pt
export HF_HUB_OFFLINE=0
for env in 3090 kaggle; do
  if [ $env = 3090 ]; then V=/tmp/work/venv_3090/bin/python; export HF_HOME=/tmp/work/hf_3090_env; else V=/tmp/work/venv_kaggle/bin/python; export HF_HOME=/tmp/work/hf_kaggle_env; fi
  echo "== $env loss_it $(date -u +%T)"
  /usr/bin/time -p $V scripts/evaluate_loss_it.py --checkpoint $CK --data-dir /tmp/work/env3090/data_it_dev --out /tmp/work/env3090/loss_it_$env.json --splits dev --english --max-windows 64 --batch-size 4 --device cpu --dtype fp32 --attn sdpa --loss-backend chunked; echo "exit $?"
  echo "== $env evaluate.py limit 20 $(date -u +%T)"
  /usr/bin/time -p $V scripts/evaluate.py --checkpoint $CK --data-dir baselines/validation --out /tmp/work/env3090/bench_en_limit20_$env.json --batch-size 8 --limit 20 --attn sdpa --dtype fp32; echo "exit $?"
done
echo "== 3090 evaluate_loss.py full $(date -u +%T)"
export HF_HOME=/tmp/work/hf_3090_env
/usr/bin/time -p /tmp/work/venv_3090/bin/python scripts/evaluate_loss.py --checkpoint $CK --data-dir baselines/validation --out /tmp/work/env3090/loss_en_full_3090.json --batch-size 4 --device cpu --dtype fp32; echo "exit $?"
echo "== done $(date -u +%T)"
