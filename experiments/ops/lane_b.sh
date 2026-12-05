#!/usr/bin/env bash
# GPU lane: run the given probe modes in sequence, e.g. lane_b.sh effb0 effb0_img
cd ~/major_jaundice/lab; L=~/major_jaundice/logs
export GPU_MEM_MB=${GPU_MEM_MB:-3800} TF_CPP_MIN_LOG_LEVEL=2 IMG_SIZE=160 MIXED=1
for m in "$@"; do
  echo "[$(date +%T)] start probe_$m" >> $L/run_all.log
  ~/major_jaundice/.venv/bin/python probe.py $m > $L/probe_$m.log 2>&1
  grep '^{' $L/probe_$m.log >> $L/results.jsonl
  echo "[$(date +%T)] end probe_$m" >> $L/run_all.log
done
