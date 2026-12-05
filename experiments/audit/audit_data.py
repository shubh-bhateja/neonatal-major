"""Data audit: EXIF, near-duplicates, ID/time drift, card-only confound, crop sanity."""
import os, sys, json, numpy as np, pandas as pd, cv2
from PIL import Image, ExifTags
from scipy.stats import spearmanr
sys.path.insert(0, os.path.expanduser('~/major_jaundice/v3'))
import core
D = os.path.expanduser('~/major_jaundice/data'); IM = f'{D}/images'
df = pd.read_csv(f'{D}/chd_jaundice_published_2.csv', dtype={'patient_id': str})
print(df.columns.tolist(), len(df))
out = {}
# 1 EXIF
ex = []
for f in df.image_idx:
    im = Image.open(f'{IM}/{f}'); e = im.getexif()
    d = {ExifTags.TAGS.get(k, k): v for k, v in e.items()}
    ex.append(dict(f=f, n=len(d), model=d.get('Model'), dt=d.get('DateTime'), sw=d.get('Software'), q=getattr(im, 'quantization', None) is not None, fmt=im.format, mode=im.mode, size=im.size))
ex = pd.DataFrame(ex); print('EXIF tag counts', ex.n.value_counts().head().to_dict(), 'models', ex.model.value_counts().head().to_dict(), 'dt sample', ex.dt.dropna().head(3).tolist(), 'sizes', ex['size'].astype(str).value_counts().to_dict(), 'modes', ex['mode'].value_counts().to_dict())
# file sizes (JPEG quality proxy) vs label
df['fsize'] = [os.path.getsize(f'{IM}/{f}') for f in df.image_idx]
print('filesize~TSB spearman', spearmanr(df.fsize, df['blood(mg/dL)']))
# 2 ID order drift
pt = df.groupby('patient_id').first().reset_index(); pt['pid'] = pt.patient_id.astype(int)
for c in ['blood(mg/dL)', 'age(day)', 'gestational_age', 'weight']:
    print('pid~', c, spearmanr(pt.pid, pt[c], nan_policy='omit'))
print('pid range', pt.pid.min(), pt.pid.max(), 'gaps', (np.diff(np.sort(pt.pid)) > 1).sum())
# 3 near-duplicates via 16x16 grayscale dHash on whole image and on centre crop
def dhash(g, n=16):
    r = cv2.resize(g, (n + 1, n)); return (r[:, 1:] > r[:, :-1]).flatten()
H, Hc, cardfeat, centrefeat = [], [], [], []
for f in df.image_idx:
    b = cv2.imread(f'{IM}/{f}'); g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY); h, w = g.shape
    H.append(dhash(g)); Hc.append(dhash(g[h//4:3*h//4, w//4:3*w//4]))
    lab = cv2.cvtColor(b, cv2.COLOR_BGR2LAB).astype(float)
    m = np.ones((h, w), bool); m[int(h*.2):int(h*.8), int(w*.2):int(w*.8)] = False   # outer ring = card only
    cardfeat.append(np.r_[lab[m].mean(0), lab[m].std(0), b[m].mean(0)])
    centrefeat.append(lab[int(h*.4):int(h*.6), int(w*.4):int(w*.6)].reshape(-1, 3).mean(0))
H = np.array(H); Hc = np.array(Hc)
dist = (H[:, None, :] != H[None, :, :]).sum(-1); np.fill_diagonal(dist, 999)
distc = (Hc[:, None, :] != Hc[None, :, :]).sum(-1); np.fill_diagonal(distc, 999)
pid = df.patient_id.values
for name, dm in [('whole', dist), ('centre', distc)]:
    for t in [0, 5, 10, 20]:
        i, j = np.where(np.triu(dm <= t, 1)); cross = (pid[i] != pid[j]).sum()
        print(f'{name} dHash<= {t}: pairs {len(i)}, cross-baby {cross}')
i, j = np.where(np.triu(distc <= 10, 1)); cr = [(df.image_idx[a], df.image_idx[b], int(distc[a, b])) for a, b in zip(i, j) if pid[a] != pid[b]]
print('cross-baby centre near-dups (<=10):', cr[:40])
# nearest-neighbour by whole-image hash: distance distribution within vs across
nn = dist.argmin(1); print('NN is same baby:', (pid[nn] == pid).mean(), 'median NN dist', np.median(dist.min(1)))
# 4 card-only confound: can the card ring (no skin) predict TSB? grouped CV
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
y = df['blood(mg/dL)'].values
for name, X in [('card ring only', np.array(cardfeat)), ('centre Lab', np.array(centrefeat)), ('file size', df[['fsize']].values)]:
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, pid):
        p[te] = HistGradientBoostingRegressor(max_iter=200, learning_rate=.05).fit(X[tr], y[tr]).predict(X[te])
    pb = pd.DataFrame(dict(p=p, y=y, g=pid)).groupby('g').mean()
    print(f'{name}: photo R2 {r2_score(y, p):.3f}  baby R2 {r2_score(pb.y, pb.p):.3f}')
cf = np.array(cardfeat)
for k, n in enumerate(['L', 'a', 'b', 'sL', 'sa', 'sb', 'B', 'G', 'R']):
    print('card', n, '~TSB', round(spearmanr(cf[:, k], y).statistic, 3))
# 5 within-baby: do the 3 photos look like different sites/captures? centre Lab spread
c = pd.DataFrame(np.array(centrefeat), columns=['L', 'a', 'b']); c['g'] = pid
print('within-baby SD', c.groupby('g')[['L', 'a', 'b']].std().mean().round(2).to_dict(), 'between-baby SD', c.groupby('g')[['L', 'a', 'b']].mean().std().round(2).to_dict())
# photo index effect (-1,-2,-3) on centre b*
c['idx'] = df.image_idx.str.extract(r'-(\d)\.')[0].values
print('mean centre Lab by photo index', c.groupby('idx')[['L', 'a', 'b']].mean().round(2).to_dict())
# 6 label oddities
print('TSB<2:', pt[pt['blood(mg/dL)'] < 2][['patient_id', 'blood(mg/dL)', 'age(day)']].values.tolist())
print('age>14:', (pt['age(day)'] > 14).sum(), 'age<1:', (pt['age(day)'] < 1).sum(), 'age decimal values', pt['age(day)'].dropna().map(lambda v: round(v % 1, 2)).value_counts().head(8).to_dict())
print('TSB decimals', (pt['blood(mg/dL)'] * 10 % 1 != 0).sum(), 'TSB unique', pt['blood(mg/dL)'].nunique())
print('weight<1000 or >6000', ((pt.weight < 1000) | (pt.weight > 6000)).sum(), 'GA dist', pt.gestational_age.value_counts().sort_index().to_dict())
print('gender values', df.gender.value_counts().to_dict(), 'Treatment by risk', pd.crosstab(core.risk(pt['blood(mg/dL)'].values), pt.Treatment).to_dict())
