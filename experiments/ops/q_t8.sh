#!/usr/bin/env bash
# t8 queue: photo-only seeds 0 and 1 (RTX 4070 has ~3.7 GB free next to its resident jobs -> cap at 3300 MB).
cd ~/major_jaundice/v3; L=~/major_jaundice/logs; PY=~/major_jaundice/.venv/bin/python
export TF_CPP_MIN_LOG_LEVEL=2
for s in 0 1; do
  echo "[$(date +%T)] start photo_s$s" >> $L/queue_t8.log
  $PY train.py --data ../data --cache ../cache_v3 --out ../runs/photo_s$s --seed $s --no-clin --gpu-mem 3300 > $L/photo_s$s.log 2>&1
  echo "[$(date +%T)] end photo_s$s rc=$?" >> $L/queue_t8.log
done
echo "[$(date +%T)] ALL DONE" >> $L/queue_t8.log
