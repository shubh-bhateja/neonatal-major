#!/usr/bin/env bash
# t3: after v3 seed 1 finishes, run v3 seed 2 (photo-only seed 2 moved to t8).
cd ~/major_jaundice/v3; L=~/major_jaundice/logs; PY=~/major_jaundice/.venv/bin/python; export TF_CPP_MIN_LOG_LEVEL=2
while pgrep -f "out ../runs/v3_s1 " >/dev/null; do sleep 15; done
echo "[$(date +%T)] end v3_s1" >> $L/queue_t3.log; echo "[$(date +%T)] start v3_s2" >> $L/queue_t3.log
$PY train.py --data ../data --cache ../cache_v3 --out ../runs/v3_s2 --seed 2 --gpu-mem 5000 > $L/v3_s2.log 2>&1
echo "[$(date +%T)] end v3_s2 rc=$?" >> $L/queue_t3.log; echo "[$(date +%T)] ALL DONE" >> $L/queue_t3.log
