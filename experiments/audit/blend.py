"""Blend deep OOF (3 seeds) with colour-stat GBM fitted on the SAME folds; baby-level bootstrap CIs."""
import numpy as np, pandas as pd, os
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
z = np.load(os.path.expanduser('~/major_jaundice/cache_v3/color_feats.npz'), allow_pickle=True)
df = pd.read_csv(os.path.expanduser('~/major_jaundice/data/chd_jaundice_published_2.csv'), dtype={'patient_id': str}).set_index('image_idx')
oofs = [pd.read_csv(f'/tmp/oofs/v3_s{s}.csv', dtype={'patient_id': str}).set_index('image_idx') for s in range(3)]
o = oofs[0][['patient_id', 'fold', 'tsb']].copy(); o['deep'] = np.mean([x.pred for x in oofs], 0)
img = z['img']; o = o.loc[img]
clin = df.loc[img, ['gestational_age', 'age(day)', 'weight']].values.astype(float); clin = np.c_[clin, (df.loc[img, 'gender'] == 'M').values]
y = o.tsb.values; f = o.fold.values
for feat in ['white_level', 'chroma_white']:
    X = np.c_[z[feat], clin]; p = np.zeros(len(y))
    for k in range(5):
        tr, te = f != k, f == k
        p[te] = np.mean([HistGradientBoostingRegressor(max_iter=300, learning_rate=.04, random_state=s).fit(X[tr], y[tr]).predict(X[te]) for s in range(3)], 0)
    o['gbm_' + feat] = p
b = o.groupby('patient_id').agg(y=('tsb', 'first'), deep=('deep', 'mean'), gw=('gbm_white_level', 'mean'), gc=('gbm_chroma_white', 'mean'), f=('fold', 'first'))
# blend weight cross-fitted across folds
bl = np.zeros(len(b))
for k in range(5):
    tr, te = b.f != k, b.f == k
    ws = np.linspace(0, 1, 21); w = ws[np.argmin([mean_absolute_error(b.y[tr], wi * b.deep[tr] + (1 - wi) * b.gw[tr]) for wi in ws])]
    bl[te.values] = w * b.deep[te] + (1 - w) * b.gw[te]
b['blend'] = bl; b['avg'] = (b.deep + b.gw) / 2
rng = np.random.default_rng(0); n = len(b)
for c in ['deep', 'gc', 'gw', 'avg', 'blend']:
    bs = [r2_score(b.y.values[i], b[c].values[i]) for i in (rng.integers(0, n, n) for _ in range(1000))]
    print(f'{c:6s} R2 {r2_score(b.y, b[c]):.3f} [{np.percentile(bs,2.5):.3f},{np.percentile(bs,97.5):.3f}]  MAE {mean_absolute_error(b.y, b[c]):.3f}  slope {np.polyfit(b.y, b[c], 1)[0]:.2f}')
d = [(r2_score(b.y.values[i], b.avg.values[i]) - r2_score(b.y.values[i], b.deep.values[i])) for i in (rng.integers(0, n, n) for _ in range(1000))]
print('avg - deep R2 gain 95% CI', np.percentile(d, [2.5, 50, 97.5]).round(3), '| corr deep vs gbm', round(np.corrcoef(b.deep, b.gw)[0, 1], 3))
