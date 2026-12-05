#!/usr/bin/env bash
# t3 queue: wait for the seed-0 final model, then explain report, then extra seeds (one GPU job at a time).
cd ~/major_jaundice/v3; L=~/major_jaundice/logs; PY=~/major_jaundice/.venv/bin/python
export TF_CPP_MIN_LOG_LEVEL=2
while pgrep -f "python train.py --data ../data --cache ../cache_v3 --out ../runs/v3 " >/dev/null; do sleep 15; done
step() { echo "[$(date +%T)] start $1" >> $L/queue_t3.log; shift; "$@"; echo "[$(date +%T)] end rc=$?" >> $L/queue_t3.log; }
step report  bash -c "$PY explain.py report --data ../data --cache ../cache_v3 --runs ../runs/v3 --gpu-mem 5000 > $L/v3_report.log 2>&1"
step v3_s1   bash -c "$PY train.py --data ../data --cache ../cache_v3 --out ../runs/v3_s1 --seed 1 --gpu-mem 5000 > $L/v3_s1.log 2>&1"
step v3_s2   bash -c "$PY train.py --data ../data --cache ../cache_v3 --out ../runs/v3_s2 --seed 2 --gpu-mem 5000 > $L/v3_s2.log 2>&1"
step photo_s2 bash -c "$PY train.py --data ../data --cache ../cache_v3 --out ../runs/photo_s2 --seed 2 --no-clin --gpu-mem 5000 > $L/photo_s2.log 2>&1"
echo "[$(date +%T)] ALL DONE" >> $L/queue_t3.log
