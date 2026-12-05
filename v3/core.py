"""v3 shared pieces: card-aware preprocessing, deduplication, dataset loading, clinical scaling, model.

Every NeoJaundice photo is a printed colour-calibration card with a square hole showing skin.
v3 crops that hole and white-balances it against the card's white paper, instead of v2's HSV
skin mask (which also picked up the red/magenta card patches)."""
import os, json, hashlib, collections
import cv2, numpy as np, pandas as pd

IMG = int(os.environ.get('V3_IMG', 160))   # model input size (skin crops are ~190 px natively); env override for experiments
BACKBONES = {'b0': 'EfficientNetB0', 'v2s': 'EfficientNetV2S', 'convnext_t': 'ConvNeXtTiny'}
CLIN_COLS = ['gestational_age', 'age(day)', 'weight', 'male']
CLIN_NAMES = ['gestational_age', 'age_days', 'weight', 'male']
TARGET = 'blood(mg/dL)'        # TSB, mg/dL.  'Treatment' is NEVER used: Treatment==1 <=> TSB>=13 (label leak)
RISK_CUTS = (12, 15)           # Low <12, Medium 12-15, High >15


def risk(tsb):
    tsb = np.asarray(tsb)
    return np.where(tsb < RISK_CUTS[0], 0, np.where(tsb <= RISK_CUTS[1], 1, 2))


# ---------------------------------------------------------------- card-aware preprocessing
def skin_window(bgr):
    """Skin hole = region connected to the image centre whose Lab colour is close to the centre patch.
    Returns (x0, y0, x1, y1) or None."""
    if bgr is None or bgr.ndim != 3 or min(bgr.shape[:2]) < 32:
        raise ValueError('Invalid or too-small image')
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    c = lab[int(h*.45):int(h*.55), int(w*.45):int(w*.55)].reshape(-1, 3)
    med, sd = np.median(c, 0), c.std(0) + 4
    m = (np.sqrt((((lab - med) / sd) ** 2).sum(-1)) < 4).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    _, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    k = lbl[h // 2, w // 2]
    if k == 0:
        return None
    x, y, ww, hh, _ = st[k]
    return x, y, x + ww, y + hh


def white_gains(bgr, win):
    """Per-channel gains that make the card's white paper neutral (low-sat, top-20% bright pixels outside the hole)."""
    x0, y0, x1, y1 = win
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    out = np.ones(bgr.shape[:2], bool)
    out[max(0, y0-15):y1+15, max(0, x0-15):x1+15] = False
    if not out.any():
        return None
    m = out & (hsv[..., 1] < 40) & (hsv[..., 2] > np.percentile(hsv[..., 2][out], 80))
    if m.sum() < 500:
        return None
    ref = np.median(bgr[m].astype(np.float32), 0)
    if not np.isfinite(ref).all() or (ref <= 1).any():
        return None
    return ref.mean() / ref


def skin_crop(bgr, margin=0.12):
    """Card photo (BGR) -> white-balanced skin crop (BGR uint8), window, ok-flag.
    Falls back to the central 40% if the window can't be found."""
    if bgr is None or bgr.ndim != 3 or min(bgr.shape[:2]) < 32:
        raise ValueError('Invalid or too-small image')
    h, w = bgr.shape[:2]
    win = skin_window(bgr)
    ok = win is not None and min(win[2] - win[0], win[3] - win[1]) > 0.25 * min(h, w)
    if not ok:
        win = (int(w*.3), int(h*.3), int(w*.7), int(h*.7))
    x0, y0, x1, y1 = win
    mx, my = int((x1 - x0) * margin), int((y1 - y0) * margin)
    crop = bgr[y0+my:y1-my, x0+mx:x1-mx].astype(np.float32)
    g = white_gains(bgr, win)
    if g is not None:
        crop *= g
    return np.clip(crop, 0, 255).astype(np.uint8), win, ok and g is not None


# ---------------------------------------------------------------- dataset
def find_duplicates(df, img_dir):
    """Exact-duplicate photos. Same baby -> keep the first copy. Different babies -> the owner is unknown
    (label error in the source data), so drop every copy."""
    h = collections.defaultdict(list)
    for f in df.image_idx:
        h[hashlib.md5(open(os.path.join(img_dir, f), 'rb').read()).hexdigest()].append(f)
    drop = set()
    for v in h.values():
        if len(v) > 1:
            drop |= set(v[1:]) if len({x.split('-')[0] for x in v}) == 1 else set(v)
    return drop


def _crop_one(args):
    src, dst = args
    crop, win, ok = skin_crop(cv2.imread(src))
    cv2.imwrite(dst, crop)
    return ok


def load_dataset(data_dir, cache_dir, workers=16):
    """Deduped dataframe + uint8 skin crops (N, IMG, IMG, 3, RGB) + raw clinical matrix (N, 4, NaN allowed).
    Crops are cached as PNG in cache_dir/crops/."""
    df = pd.read_csv(os.path.join(data_dir, 'chd_jaundice_published_2.csv'), dtype={'patient_id': str})
    img_dir = os.path.join(data_dir, 'images')
    drop = find_duplicates(df, img_dir)
    df = df[~df.image_idx.isin(drop)].reset_index(drop=True)
    crop_dir = os.path.join(cache_dir, 'crops_v3_2'); os.makedirs(crop_dir, exist_ok=True)
    todo = [(os.path.join(img_dir, f), os.path.join(crop_dir, f.replace('.jpg', '.png')))
            for f in df.image_idx if not os.path.exists(os.path.join(crop_dir, f.replace('.jpg', '.png')))]
    if todo:
        from multiprocessing import Pool
        cv2.setNumThreads(1)
        with Pool(workers) as p:
            okf = p.map(_crop_one, todo, chunksize=16)
        print(f'cropped {len(todo)} photos, {len(okf) - sum(okf)} used a fallback (no window / no white ref)')
    ims = np.stack([cv2.resize(cv2.cvtColor(cv2.imread(os.path.join(crop_dir, f.replace('.jpg', '.png'))),
                                            cv2.COLOR_BGR2RGB), (IMG, IMG), interpolation=cv2.INTER_AREA)
                    for f in df.image_idx])
    df['male'] = (df.gender == 'M').astype(float)
    clin = df[CLIN_COLS].astype(float).values
    print(f'dataset: {len(df)} photos, {df.patient_id.nunique()} babies ({len(drop)} duplicate photos dropped)')
    return df, ims, clin


class ClinScaler:
    """Impute missing age with the training median, standardise with training mean/std. JSON-serialisable."""
    def fit(self, X):
        self.med = float(np.nanmedian(X[:, 1]))
        Xf = self._fill(X)
        self.mu, self.sd = Xf.mean(0).tolist(), (Xf.std(0) + 1e-6).tolist()
        return self

    def _fill(self, X):
        X = np.array(X, dtype=np.float32, copy=True)
        X[np.isnan(X[:, 1]), 1] = self.med
        return X

    def transform(self, X):
        return ((self._fill(X) - np.array(self.mu)) / np.array(self.sd)).astype(np.float32)

    def save(self, path):
        json.dump(dict(med=self.med, mu=self.mu, sd=self.sd), open(path, 'w'))

    @classmethod
    def load(cls, path):
        s = cls(); s.__dict__.update(json.load(open(path))); return s


# ---------------------------------------------------------------- model
def build_model(use_clin=True, backbone='b0'):
    """EfficientNetB0 (ImageNet) on the skin crop + clinical MLP -> concat -> TSB regression.
    Returns (model, backbone). Backbone layers live in the outer graph (input_tensor) so Grad-CAM can reach them."""
    import tensorflow as tf
    L = tf.keras.layers
    im_in = tf.keras.Input((IMG, IMG, 3), name='image')
    # geometric augmentation only (active in training only): colour IS the signal, never jitter it
    x = tf.keras.Sequential([L.RandomFlip('horizontal_and_vertical'), L.RandomRotation(0.5, fill_mode='reflect'),
                             L.RandomZoom((-0.15, 0.1), fill_mode='reflect')], name='augment')(im_in)
    base = getattr(tf.keras.applications, BACKBONES[backbone])(include_top=False, weights='imagenet', pooling='avg', input_tensor=x)
    base.trainable = False
    x = L.Dense(64, activation='relu', name='img_embed')(L.Dropout(.3)(base.output))
    ins = [im_in]
    if use_clin:
        c_in = tf.keras.Input((len(CLIN_COLS),), name='clinical'); ins.append(c_in)
        x = L.Concatenate(name='fusion')([x, L.Dense(32, activation='relu', name='clin_embed')(c_in)])
    x = L.Dense(64, activation='relu', name='head')(L.Dropout(.2)(x))
    return tf.keras.Model(ins, L.Dense(1, name='tsb', dtype='float32')(x)), base


def setup_tf(gpu_mem_mb=None, mixed=True):
    """Cap GPU memory (to share a box politely) and enable fp16 compute on tensor cores."""
    import tensorflow as tf
    if gpu_mem_mb:
        for d in tf.config.list_physical_devices('GPU'):
            tf.config.set_logical_device_configuration(d, [tf.config.LogicalDeviceConfiguration(memory_limit=gpu_mem_mb)])
    if mixed:
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
    return tf
