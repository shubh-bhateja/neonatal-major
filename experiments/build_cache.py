"""Dedupe + skin-window detection + card white-balance -> cache/meta.pkl and cache/crops_wb/*.png"""
import os, hashlib, collections, cv2, numpy as np, pandas as pd
from prep import skin_window, white_gains, gray_gains

ROOT = os.environ.get('ROOT', os.path.expanduser('~/major_jaundice'))
D, C = f'{ROOT}/data/', f'{ROOT}/cache/'
os.makedirs(C + 'crops_wb', exist_ok=True)
df = pd.read_csv(D + 'chd_jaundice_published_2.csv', dtype={'patient_id': str})

# exact duplicates: same baby -> keep first copy; different babies -> owner unknown, drop every copy
h = collections.defaultdict(list)
for f in df.image_idx:
    h[hashlib.md5(open(D + 'images/' + f, 'rb').read()).hexdigest()].append(f)
drop = set()
for v in h.values():
    if len(v) > 1:
        drop |= set(v[1:]) if len({x[:4] for x in v}) == 1 else set(v)
df['drop'] = df.image_idx.isin(drop)


def lab_mean(c):
    return cv2.cvtColor(np.clip(c, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float).mean(0)


def one(f):
    im = cv2.imread(D + 'images/' + f)
    win = skin_window(im)
    x0, y0, x1, y1, _ = win
    mx, my = int((x1 - x0) * .12), int((y1 - y0) * .12)
    crop = im[y0+my:y1-my, x0+mx:x1-mx].astype(np.float32)
    wg, gg = white_gains(im, win), gray_gains(im, win)
    wb = crop * wg if wg is not None else crop
    cv2.imwrite(C + 'crops_wb/' + f.replace('.jpg', '.png'), np.clip(wb, 0, 255).astype(np.uint8))
    return dict(image_idx=f, x0=x0, y0=y0, x1=x1, y1=y1, ww=x1 - x0, wh=y1 - y0,
                white_ok=wg is not None, gray_ok=gg is not None,
                raw=lab_mean(crop), white=lab_mean(wb), gray=lab_mean(crop * gg if gg is not None else crop))


from multiprocessing import Pool
cv2.setNumThreads(1)
with Pool(20) as p:   # 20 of t3's 24 cores; leave headroom for GPU jobs' input pipelines
    rows = p.map(one, df.image_idx, chunksize=16)
df = df.merge(pd.DataFrame(rows), on='image_idx')
df.to_pickle(C + 'meta.pkl')
print('images', len(df), 'dropped', int(df['drop'].sum()), 'white ref found', round(df.white_ok.mean(), 3),
      'window min', int(df.ww.min()), int(df.wh.min()))
