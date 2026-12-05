cd ~/major_jaundice/v3
for s in 0 1; do
  nice -n 5 ../.venv/bin/python train.py --data ../data --cache ../cache_v3 --out ../runs/exp_lds_s$s --lds --seed $s --gpu-mem 3500 > ../logs/exp_lds_s$s.log 2>&1
done
