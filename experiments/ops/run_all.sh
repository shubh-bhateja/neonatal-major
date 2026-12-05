#!/usr/bin/env bash
# Runs every experiment on t3. Two GPU lanes (each capped at GPU_MEM_MB) + CPU work alongside.
set -u
cd ~/major_jaundice/lab
PY=~/major_jaundice/.venv/bin/python
LOG=~/major_jaundice/logs; mkdir -p $LOG
export GPU_MEM_MB=3800 TF_CPP_MIN_LOG_LEVEL=2
RES=$LOG/results.jsonl

# wait for the pip install to finish
while pgrep -f "pip install -q tensorflow" >/dev/null; do sleep 15; done
$PY -c "import tensorflow as tf; print('GPUs:', tf.config.list_physical_devices('GPU'))" > $LOG/tfcheck.log 2>&1

echo "[$(date +%T)] build_cache start"
$PY build_cache.py > $LOG/build_cache.log 2>&1 || { echo "build_cache FAILED"; exit 1; }
echo "[$(date +%T)] build_cache done"

run() { name=$1; shift; echo "[$(date +%T)] start $name"; "$@" > $LOG/$name.log 2>&1 && grep '^{' $LOG/$name.log >> $RES; echo "[$(date +%T)] end $name rc=$?"; }

# lane A: frozen features -> honest v2 (no leak) -> leaky v2 sanity check -> small CNN
( run feats $PY feats.py
  run v2_notreat_dedupe $PY v2_honest.py notreat dedupe 42
  run v2_treat_orig $PY v2_honest.py treat nodedupe 42
  run probe_cnn $PY probe.py cnn ) &
# lane B: fine-tuned EfficientNetB0 fusion and image-only ablation
( run probe_effb0 $PY probe.py effb0
  run probe_effb0_img $PY probe.py effb0_img ) &
# CPU: classical baseline now, frozen-feature ridge once features exist
( run probe_colour $PY probe.py colour
  while [ ! -s ~/major_jaundice/cache/feat_resnet50.npy ] && pgrep -f feats.py >/dev/null || [ ! -e ~/major_jaundice/cache/feat_effb0.npy ]; do sleep 20; pgrep -f feats.py >/dev/null || break; done
  run probe_frozen $PY probe.py frozen ) &
wait
echo "[$(date +%T)] ALL DONE"
