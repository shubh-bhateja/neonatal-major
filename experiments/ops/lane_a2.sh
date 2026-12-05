#!/usr/bin/env bash
# After the CNN finishes, run the image-only EfficientNet ablation in that GPU lane (balances the two lanes).
cd ~/major_jaundice/lab; L=~/major_jaundice/logs
export GPU_MEM_MB=3800 TF_CPP_MIN_LOG_LEVEL=2 IMG_SIZE=160 MIXED=1
while kill -0 $1 2>/dev/null; do sleep 10; done
grep -h '^{' $L/probe_cnn.log >> $L/results.jsonl; echo "[$(date +%T)] end probe_cnn" >> $L/run_all.log
echo "[$(date +%T)] start probe_effb0_img" >> $L/run_all.log
~/major_jaundice/.venv/bin/python probe.py effb0_img > $L/probe_effb0_img.log 2>&1
grep '^{' $L/probe_effb0_img.log >> $L/results.jsonl; echo "[$(date +%T)] end probe_effb0_img" >> $L/run_all.log
