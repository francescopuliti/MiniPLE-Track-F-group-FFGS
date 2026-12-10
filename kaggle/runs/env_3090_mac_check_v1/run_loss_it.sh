#!/usr/bin/env bash
set -u
cd /tmp/work/env3090/copy/miniple-challenge
CK=/tmp/work/kagglecopy/miniple-challenge/baselines/50b/final_l3_mix.pt
for env in 3090 kaggle; do
  if [ $env = 3090 ]; then V=/tmp/work/venv_3090/bin/python; export HF_HOME=/tmp/work/hf_3090_env; else V=/tmp/work/venv_kaggle/bin/python; export HF_HOME=/tmp/work/hf_kaggle_env; fi
  echo "== $env loss_it $(date -u +%T)"
  /usr/bin/time -p $V scripts/evaluate_loss_it.py --checkpoint $CK --data-dir /tmp/work/env3090/data_it_dev --out /tmp/work/env3090/loss_it_$env.json --splits dev --english --max-windows 64 --batch-size 4 --device cpu --dtype fp32 --attn sdpa --loss-backend chunked; echo "exit $?"
done
