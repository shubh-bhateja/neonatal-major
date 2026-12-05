#!/usr/bin/env bash
# v2 re-runs on CPU (8 threads) so they don't add a third job to the GPU.
cd ~/major_jaundice/lab
L=~/major_jaundice/logs
export CUDA_VISIBLE_DEVICES= TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2
for a in "notreat dedupe" "treat nodedupe"; do
  n=v2_${a// /_}
  echo "[$(date +%T)] start $n" >> $L/run_all.log
  ~/major_jaundice/.venv/bin/python v2_honest.py $a 42 > $L/$n.log 2>&1
  grep '^{' $L/$n.log >> $L/results.jsonl
  echo "[$(date +%T)] end $n" >> $L/run_all.log
done
