"""Explainability for a fold-0 model saved by probe.py (held-out patients of fold 0 only).
usage: python xai.py MODE   (MODE = effb0 | cnn)
Outputs -> logs/xai_MODE/: gradcam.png, colour_sensitivity.json, clinical_importance.json, modality.json"""
import os, sys, json, numpy as np, pandas as pd, cv2
import gpu, tensorflow as tf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error

MODE = sys.argv[1]
ROOT = os.environ.get('ROOT', os.path.expanduser('~/major_jaundice'))
C, OUT = f'{ROOT}/cache/', f'{ROOT}/logs/xai_{MODE}/'
os.makedirs(OUT, exist_ok=True)
df = pd.read_pickle(C + 'meta.pkl'); df = df[~df['drop']].reset_index(drop=True)
y = df['blood(mg/dL)'].values.astype(np.float32); g = df.patient_id.values
CLIN = np.c_[df.gestational_age, df['age(day)'], df.weight, (df.gender == 'M')].astype(np.float32)
CLIN_NAMES = ['gestational_age', 'age_days', 'weight', 'male']

# rebuild fold-0 split + clinical scaling exactly as probe.py did
tr, te = next(iter(GroupKFold(5).split(df, y, g)))
pts = np.unique(g[tr]); vp = np.random.default_rng(0).choice(pts, len(pts) // 10, replace=False)
tr2 = tr[~np.isin(g[tr], vp)]
X = CLIN.copy(); X[np.isnan(X[:, 1]), 1] = np.nanmedian(X[tr2, 1])
Xc = ((X - X[tr2].mean(0)) / (X[tr2].std(0) + 1e-6)).astype(np.float32)
model = tf.keras.models.load_model(C + f'model_{MODE}_fold0.keras')
S = model.inputs[0].shape[1]
IM = np.stack([cv2.resize(cv2.cvtColor(cv2.imread(C + 'crops_wb/' + f.replace('.jpg', '.png')), cv2.COLOR_BGR2RGB), (S, S))
               for f in df.image_idx[te]]).astype(np.float32)
Xc_te, y_te = Xc[te], y[te]

predict = lambda im, c: model.predict([im, c], verbose=0, batch_size=64).ravel()
base_pred = predict(IM, Xc_te)
print('fold0 test MAE', mean_absolute_error(y_te, base_pred))

# ---------- 1. Grad-CAM on the TSB output ----------
target = 'top_activation' if MODE.startswith('effb0') else 'last_conv'
gm = tf.keras.Model(model.inputs, [model.get_layer(target).output, model.output])


def gradcam(im, c):
    with tf.GradientTape() as tape:
        fmap, out = gm([tf.constant(im[None]), tf.constant(c[None])], training=False)
        tape.watch(fmap)                                        # without this Keras 3 returns None grads
        target = tf.cast(out, tf.float32)[:, 0]                # must be computed INSIDE the tape
    grads = tf.cast(tape.gradient(target, fmap)[0], tf.float32)   # d(TSB)/d(feature map)
    fmap = tf.cast(fmap, tf.float32)
    w = tf.reduce_mean(grads, axis=(0, 1))
    cam = tf.nn.relu(tf.reduce_sum(fmap[0] * w, -1)).numpy()   # regions that push predicted TSB up
    cam = cv2.resize(cam, (S, S)); return cam / (cam.max() + 1e-8)


order = np.argsort(y_te)
pick = order[np.linspace(0, len(order) - 1, 8).astype(int)]
fig, ax = plt.subplots(2, 8, figsize=(24, 6.5))
for j, i in enumerate(pick):
    cam = gradcam(IM[i], Xc_te[i])
    ax[0, j].imshow(IM[i].astype(np.uint8)); ax[0, j].set_title(f'true {y_te[i]:.1f} / pred {base_pred[i]:.1f}', fontsize=9)
    ax[1, j].imshow(IM[i].astype(np.uint8)); ax[1, j].imshow(cam, cmap='jet', alpha=.45)
    for a in ax[:, j]: a.axis('off')
plt.suptitle(f'Grad-CAM ({MODE}, layer {target}) - held-out babies, sorted by true TSB'); plt.tight_layout()
plt.savefig(OUT + 'gradcam.png', dpi=110); plt.close()

# ---------- 2. Colour sensitivity: does the model respond to yellowness like bilirubin should? ----------
def shift_lab(ims, ch, d):
    out = []
    for im in ims.astype(np.uint8):
        lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32); lab[..., ch] = np.clip(lab[..., ch] + d, 0, 255)
        out.append(cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB))
    return np.stack(out).astype(np.float32)


sens = {}
for ch, nm in [(0, 'L*'), (1, 'a*'), (2, 'b*')]:
    curve = {d: float(np.mean(predict(shift_lab(IM, ch, d), Xc_te) - base_pred)) for d in (-10, -5, 5, 10)}
    sens[nm] = curve
json.dump(sens, open(OUT + 'colour_sensitivity.json', 'w'), indent=1)

# ---------- 3. Clinical importance: permutation (global) ----------
rng = np.random.default_rng(0); imp = {}
base_mae = mean_absolute_error(y_te, base_pred)
for k, nm in enumerate(CLIN_NAMES):
    d = []
    for _ in range(5):
        Xp = Xc_te.copy(); Xp[:, k] = rng.permutation(Xp[:, k]); d.append(mean_absolute_error(y_te, predict(IM, Xp)) - base_mae)
    imp[nm] = float(np.mean(d))
json.dump(imp, open(OUT + 'clinical_importance.json', 'w'), indent=1)

# ---------- 4. Modality contribution: neutralise one input at a time ----------
mean_img = np.broadcast_to(IM.mean((0, 1, 2), keepdims=True), IM.shape).astype(np.float32)
mod = dict(mae_full=base_mae,
           mae_without_image=float(mean_absolute_error(y_te, predict(mean_img, Xc_te))),
           mae_without_clinical=float(mean_absolute_error(y_te, predict(IM, np.zeros_like(Xc_te)))))
json.dump(mod, open(OUT + 'modality.json', 'w'), indent=1)
print(json.dumps(dict(colour=sens, clinical=imp, modality=mod)))
