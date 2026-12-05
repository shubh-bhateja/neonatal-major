"""Re-derive baseline numbers on deduped data using the v3 folds; save to results json."""
import numpy as np, pandas as pd, os, json
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr
H = os.path.expanduser('~/major_jaundice')
df = pd.read_csv(f'{H}/data/chd_jaundice_published_2.csv', dtype={'patient_id': str})
oof = pd.read_csv(f'{H}/runs/v3/oof.csv', dtype={'patient_id': str})
b = df.groupby('patient_id').first().loc[oof.groupby('patient_id').fold.first().index]
b['fold'] = oof.groupby('patient_id').fold.first(); b['male'] = (b.gender == 'M').astype(float)
y = b['blood(mg/dL)'].values; out = {}
for name, cols in [('clinical_only', ['gestational_age', 'age(day)', 'weight', 'male']),
                   ('clinical_plus_Treatment', ['gestational_age', 'age(day)', 'weight', 'male', 'Treatment']),
                   ('age_only', ['age(day)'])]:
    X = b[cols].values.astype(float); p = np.zeros(len(y))
    for k in range(5):
        tr, te = b.fold.values != k, b.fold.values == k
        p[te] = HistGradientBoostingRegressor(max_iter=300, learning_rate=.04, random_state=0).fit(X[tr], y[tr]).predict(X[te])
    out[name] = dict(r2=round(r2_score(y, p), 3), mae=round(mean_absolute_error(y, p), 3))
z = np.load(f'{H}/cache_v3/color_feats.npz', allow_pickle=True)
out['bstar_spearman'] = {k: round(spearmanr(z[k][:, 2], z['y']).statistic, 3) for k in ['raw', 'chroma_white', 'white_level']}
out['n_babies'] = int(len(b)); out['note'] = 'deduped data, v3 seed-0 folds, per baby, HistGBR'
print(json.dumps(out)); json.dump(out, open(f'{H}/runs/baselines_backfill.json', 'w'), indent=1)
