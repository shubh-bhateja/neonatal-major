"""Compare colour-correction methods on skin crops: within/between-baby consistency and TSB signal."""
import os, sys, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.expanduser('~/major_jaundice/v3')); import core
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
D = os.path.expanduser('~/major_jaundice/data')
HUE_BINS = {'red': [(0, 8), (170, 180)], 'yellow': [(18, 35)], 'green': [(45, 85)], 'cyan': [(90, 108)], 'blue': [(108, 130)], 'magenta': [(140, 170)]}

def refs(bgr):
    h, w = bgr.shape[:2]; win = core.skin_window(bgr)
    ok = win is not None and min(win[2]-win[0], win[3]-win[1]) > .25*min(h, w)
    if not ok: win = (int(w*.3), int(h*.3), int(w*.7), int(h*.7))
    x0, y0, x1, y1 = win; mx, my = int((x1-x0)*.12), int((y1-y0)*.12)
    skin = bgr[y0+my:y1-my, x0+mx:x1-mx].reshape(-1, 3).astype(np.float32)
    ring = np.ones((h, w), bool); ring[max(0, y0-15):y1+15, max(0, x0-15):x1+15] = False
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    px = bgr[ring].astype(np.float32); hv = hsv[ring]
    r = {}
    neu = hv[:, 1] < 45; v = hv[neu, 2].astype(float); pn = px[neu]
    if neu.sum() > 2000:
        q = np.percentile(v, [3, 12, 85, 97])
        r['black'] = np.median(pn[v <= q[0]], 0); r['white'] = np.median(pn[v >= q[3]], 0)
        mid = (v > q[1] + 15) & (v < q[2] - 15)
        if mid.sum() > 300: r['grey'] = np.median(pn[mid], 0)
    sat = (hv[:, 1] > 90) & (hv[:, 2] > 50)
    for k, rngs in HUE_BINS.items():
        m = sat & np.any([(hv[:, 0] >= a) & (hv[:, 0] < b) for a, b in rngs], 0)
        if m.sum() > 300: r[k] = np.median(px[m], 0)
    return skin, r, ok

def work(f):
    return refs(cv2.imread(f'{D}/images/{f}'))

if __name__ == '__main__':
    df = pd.read_csv(f'{D}/chd_jaundice_published_2.csv', dtype={'patient_id': str})
    drop = core.find_duplicates(df, f'{D}/images'); df = df[~df.image_idx.isin(drop)].reset_index(drop=True)
    with Pool(12) as p: R = p.map(work, df.image_idx, chunksize=8)
    keys = ['black', 'grey', 'white'] + list(HUE_BINS)
    have = pd.DataFrame([{k: k in r for k in keys} for _, r, _ in R]); print('reference found rate', have.mean().round(3).to_dict())
    target = {k: np.median([r[k] for _, r, _ in R if k in r], 0) for k in keys}
    def lab_stats(bgr_px):
        x = np.clip(bgr_px, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
        lab = cv2.cvtColor(x, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
        return np.r_[lab.mean(0), np.percentile(lab, [25, 50, 75], 0).ravel(), x.reshape(-1, 3).mean(0)]
    meth = {}
    for name in ['raw', 'chroma_white (current v3)', 'white_level', 'grey_ladder_affine', 'full_ccm']:
        F = []
        for skin, r, _ in R:
            s = skin.copy()
            if name == 'chroma_white (current v3)' and 'white' in r: s = s * (r['white'].mean() / r['white'])
            elif name == 'white_level' and 'white' in r: s = s * (target['white'] / r['white'])
            elif name in ('grey_ladder_affine', 'full_ccm'):
                ks = [k for k in (['black', 'grey', 'white'] if name == 'grey_ladder_affine' else keys) if k in r]
                if len(ks) >= 3:
                    A = np.c_[np.array([r[k] for k in ks]), np.ones(len(ks))]; T = np.array([target[k] for k in ks])
                    if name == 'grey_ladder_affine':      # per-channel gain+offset
                        M = np.zeros((4, 3))
                        for c in range(3):
                            g, o = np.linalg.lstsq(A[:, [c, 3]], T[:, c], rcond=None)[0]; M[c, c], M[3, c] = g, o
                    else:
                        M = np.linalg.lstsq(A + 0, T, rcond=1e-3)[0] if len(ks) >= 6 else None
                    if M is not None: s = np.c_[s, np.ones(len(s))] @ M
            F.append(lab_stats(s))
        meth[name] = np.array(F)
    y = df['blood(mg/dL)'].values; g = df.patient_id.values
    clin = df[['gestational_age', 'age(day)', 'weight']].values.astype(float); clin = np.c_[clin, (df.gender == 'M').values]
    for name, F in meth.items():
        b = F[:, 2]; t = pd.DataFrame(dict(b=b, L=F[:, 0], g=g))
        icc_b = t.groupby('g').b.mean().var() / (t.groupby('g').b.mean().var() + t.groupby('g').b.var().mean())
        icc_L = t.groupby('g').L.mean().var() / (t.groupby('g').L.mean().var() + t.groupby('g').L.var().mean())
        res = {}
        for tag, X in [('colour', F), ('colour+clin', np.c_[F, clin])]:
            ps = []
            for seed in range(3):
                p = np.zeros(len(y))
                for tr, te in GroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
                    p[te] = HistGradientBoostingRegressor(max_iter=300, learning_rate=.04, random_state=seed).fit(X[tr], y[tr]).predict(X[te])
                pb = pd.DataFrame(dict(p=p, y=y, g=g)).groupby('g').mean(); ps.append((r2_score(pb.y, pb.p), mean_absolute_error(pb.y, pb.p)))
            res[tag] = np.round(np.mean(ps, 0), 3).tolist()
        print(f'{name:28s} b*~TSB rho {spearmanr(b, y).statistic:.3f} | ICC b* {icc_b:.2f} L* {icc_L:.2f} | baby R2/MAE colour {res["colour"]} colour+clin {res["colour+clin"]}')
    np.savez(os.path.expanduser('~/major_jaundice/cache_v3/color_feats.npz'), **{k.split(' ')[0]: v for k, v in meth.items()}, y=y, g=g, img=df.image_idx.values)
