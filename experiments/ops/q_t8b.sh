#!/usr/bin/env bash
# t8: after the photo-only seeds 0-1 queue, run photo-only seed 2.
cd ~/major_jaundice/v3; L=~/major_jaundice/logs; PY=~/major_jaundice/.venv/bin/python; export TF_CPP_MIN_LOG_LEVEL=2
while pgrep -f "bash .*q_t8.sh" >/dev/null; do sleep 15; done
echo "[$(date +%T)] start photo_s2" >> $L/queue_t8.log
$PY train.py --data ../data --cache ../cache_v3 --out ../runs/photo_s2 --seed 2 --no-clin --gpu-mem 3300 > $L/photo_s2.log 2>&1
echo "[$(date +%T)] end photo_s2 rc=$? ; ALL DONE (t8)" >> $L/queue_t8.log
