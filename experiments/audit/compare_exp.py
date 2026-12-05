"""Compare experiment OOFs to baseline v3 seeds on the same babies (same folds). Paired baby bootstrap."""
import sys, glob, os, numpy as np, pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score
def baby(path):
    o = pd.read_csv(path, dtype={'patient_id': str}); return o.groupby('patient_id').agg(y=('tsb', 'first'), p=('pred', 'mean'))
def stats(b):
    y, p = b.y.values, b.p.values; hi = y > 15
    return dict(r2=r2_score(y, p), mae=mean_absolute_error(y, p), auc15=roc_auc_score(hi, p), err_gt18=(p - y)[y > 18].mean(),
                slope=np.polyfit(y, p, 1)[0], high_called_high=(p[hi] > 15).mean())
H = os.path.expanduser('~/major_jaundice/runs')
base = {f's{s}': baby(f'{H}/v3{"" if s == 0 else f"_s{s}"}/oof.csv') for s in range(3)}
ens = base['s0'].copy(); ens['p'] = np.mean([b.p for b in base.values()], 0)
runs = {**{f'base_{k}': v for k, v in base.items()}, 'base_ens3': ens}
for p in sys.argv[1:]:
    runs[os.path.basename(os.path.dirname(p)) if p.endswith("oof.csv") else os.path.basename(p).replace(".csv", "")] = baby(p)
print(f'{"run":22s} ' + ' '.join(f'{k:>8s}' for k in stats(ens)))
for k, b in runs.items(): print(f'{k:22s} ' + ' '.join(f'{v:8.3f}' for v in stats(b).values()))
rng = np.random.default_rng(0); idx = ens.index; n = len(idx); B = [rng.integers(0, n, n) for _ in range(1000)]
for k, b in runs.items():
    if k.startswith('base'): continue
    b = b.loc[idx]; ref = base['s0'].loc[idx]
    d = [r2_score(b.y.values[i], b.p.values[i]) - r2_score(ref.y.values[i], ref.p.values[i]) for i in B]
    print(f'{k}: R2 minus baseline seed0 = {np.mean(d):+.3f}  95% CI [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]')
