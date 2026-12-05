while kill -0 1085715 2>/dev/null; do sleep 30; done
cd ~/major_jaundice/v3
nice -n 5 ../.venv/bin/python train.py --data ../data --cache ../cache_v3 --out ../runs/exp_lds_s1 --lds --seed 1 --gpu-mem 7500 > ../logs/exp_lds_s1.log 2>&1
V3_IMG=224 nice -n 5 ../.venv/bin/python train.py --data ../data --cache ../cache_v3 --out ../runs/exp_v2s_224_s1 --backbone v2s --seed 1 --gpu-mem 7500 > ../logs/exp_v2s_224_s1.log 2>&1
