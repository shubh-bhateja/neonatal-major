#!/bin/sh
set -eu
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
DEST=${DEST:-reproduced}
mkdir -p "$DEST"
"$PYTHON" run.py pytest tests -q
for seed in 0 1 2; do
  "$PYTHON" run.py v4.train --features results/features --out "$DEST/seed$seed" --seed "$seed"
  "$PYTHON" run.py v4.train --features results/features --out "$DEST/boosted_seed$seed" --seed "$seed" --modes boosted boosted_multiview
  "$PYTHON" run.py v4.train --features results/features --out "$DEST/gam_seed$seed" --seed "$seed" --modes gam
  "$PYTHON" run.py v4.train --features results/features --out "$DEST/neural_seed$seed" --seed "$seed" --modes neural_fusion
done
"$PYTHON" run.py v4.train --features results/features --out "$DEST/deep_seed0" --seed 0 --modes deep deep_colour
if [ "${RUN_CNN:-0}" = 1 ]; then
  for seed in 0 1 2; do
    "$PYTHON" run.py v4.finetune --features results/features --out "$DEST/cnn_light_mean_seed$seed" --seed "$seed" --epochs 25 --threads 2
    "$PYTHON" run.py v4.finetune --features results/features --out "$DEST/cnn_light_attention_seed$seed" --seed "$seed" --epochs 25 --threads 2 --attention
    "$PYTHON" run.py v4.finetune --features results/features --out "$DEST/cnn_light_mean_lds_seed$seed" --seed "$seed" --epochs 25 --threads 2 --lds
    "$PYTHON" run.py v4.ensemble --features results/features --cnn "$DEST/cnn_light_mean_seed$seed" --tabular "$DEST/boosted_seed$seed/boosted" --out "$DEST/ensemble_seed$seed"
  done
fi
"$PYTHON" run.py v4.audit_results --results "$DEST" --out "$DEST/verification.json"
