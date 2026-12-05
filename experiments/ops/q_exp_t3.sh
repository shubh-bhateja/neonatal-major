cd ~/major_jaundice/v3
for cfg in "v2s 224 0" "convnext_t 224 0" "v2s 224 1"; do set -- $cfg
  V3_IMG=$2 nice -n 5 ../.venv/bin/python train.py --data ../data --cache ../cache_v3 --out ../runs/exp_$1_$2_s$3 --backbone $1 --seed $3 --gpu-mem 7500 > ../logs/exp_$1_$2_s$3.log 2>&1
done
