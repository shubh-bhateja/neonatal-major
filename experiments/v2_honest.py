"""Faithful re-run of development/multimodal_fusion_v2.ipynb with switches.
usage: python v2_honest.py {treat|notreat} {dedupe|nodedupe} [seed]"""
import sys, json, time, numpy as np, pandas as pd, cv2, gpu, tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score, confusion_matrix

USE_TREAT, DEDUPE = sys.argv[1] == 'treat', sys.argv[2] == 'dedupe'
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 42
np.random.seed(SEED); tf.random.set_seed(SEED)
import os
ROOT = os.environ.get('ROOT', os.path.expanduser('~/major_jaundice'))
D = f'{ROOT}/data/'
SEQ, IMG = 2048, 64


def wb(image):  # v2 lab_white_balance
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB); l, a, b = cv2.split(lab)
    aa, bb, lf = np.mean(a), np.mean(b), l.astype(np.float32) / 255
    a = np.clip(a.astype(np.float32) - (aa - 128) * lf, 0, 255); b = np.clip(b.astype(np.float32) - (bb - 128) * lf, 0, 255)
    return cv2.cvtColor(cv2.merge([l, a.astype(np.uint8), b.astype(np.uint8)]), cv2.COLOR_LAB2RGB)


def seq(path):  # v2 preprocess_visual
    im = wb(cv2.resize(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB), (IMG, IMG)))
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    yy, xx = np.where(cv2.inRange(hsv, np.array([0, 20, 70]), np.array([20, 255, 255])) > 0)
    if len(yy) == 0:
        return np.zeros((SEQ, 6), np.float32)
    c = np.concatenate([im[yy, xx], hsv[yy, xx]], 1).astype(np.float32) / 255; n = len(c)
    return c[np.linspace(0, n-1, SEQ, dtype=int)] if n >= SEQ else np.concatenate([c, np.zeros((SEQ-n, 6), np.float32)])


meta = pd.read_pickle(f'{ROOT}/cache/meta.pkl')
df = pd.read_csv(D + 'chd_jaundice_published_2.csv', dtype={'patient_id': str})
if DEDUPE:
    df = df[~df.image_idx.isin(meta.loc[meta['drop'], 'image_idx'])].reset_index(drop=True)
feats = ['weight', 'gestational_age', 'age(day)', 'gender'] + (['Treatment'] if USE_TREAT else [])
P = df[feats].copy()
for c in P:
    if not pd.api.types.is_numeric_dtype(P[c]):   # pandas 3 uses 'str' dtype, not object
        P[c] = LabelEncoder().fit_transform(P[c].fillna(P[c].mode()[0]).astype(str))
    else:
        P[c] = P[c].fillna(P[c].median())
Xv = np.stack([seq(D + 'images/' + f) for f in df.image_idx]); Xc = P.values.astype(np.float32)
y = df['blood(mg/dL)'].values.astype(np.float32); pid = df.patient_id.values
cls = np.where(y < 12, 0, np.where(y <= 15, 1, 2))
up = np.unique(pid); pr = np.array([cls[pid == p][0] for p in up])
tr, tmp, _, tmp_r = train_test_split(up, pr, test_size=.3, random_state=SEED, stratify=pr)
va, te, _, _ = train_test_split(tmp, tmp_r, test_size=2/3, random_state=SEED, stratify=tmp_r)
M = [np.isin(pid, s) for s in (tr, va, te)]
Xcs = MinMaxScaler().fit(Xc[M[0]]).transform(Xc).astype(np.float32)
cw = compute_class_weight('balanced', classes=np.arange(3), y=cls[M[0]])


class WCE(tf.keras.losses.Loss):
    def __init__(s, w, **k): super().__init__(**k); s.w = tf.constant(w, tf.float32)
    def call(s, yt, yp):
        return tf.keras.losses.sparse_categorical_crossentropy(yt, yp) * tf.gather(s.w, tf.cast(tf.reshape(yt, [-1]), tf.int32))


L = tf.keras.layers
vi = tf.keras.Input((SEQ, 6)); x = vi
for f, k in [(32, 7), (64, 5), (128, 3), (128, 3)]:
    x = L.MaxPooling1D(2)(L.Activation('relu')(L.BatchNormalization()(L.Conv1D(f, k, padding='same')(x))))
x = L.Dropout(.5)(L.Dense(256, activation='relu')(L.Flatten()(x))); ve = L.Dropout(.3)(L.Dense(128, activation='relu')(x))
ci = tf.keras.Input((Xc.shape[1],))
c = L.Dropout(.4)(L.Dense(128, activation='relu')(ci)); c = L.Dropout(.3)(L.Dense(64, activation='relu')(c)); ce = L.Dense(64, activation='relu')(c)
f = L.Dropout(.5)(L.Dense(256, activation='relu')(L.Concatenate()([ve, ce]))); f = L.Dropout(.3)(L.Dense(128, activation='relu')(f))
model = tf.keras.Model([vi, ci], [L.Dense(1, name='reg')(f), L.Dense(3, activation='softmax', name='cls')(f)])
model.compile(tf.keras.optimizers.AdamW(5e-4, weight_decay=1e-4), loss={'reg': 'mse', 'cls': WCE(list(cw))})
t = time.time()
model.fit([Xv[M[0]], Xcs[M[0]]], [y[M[0]], cls[M[0]]], validation_data=([Xv[M[1]], Xcs[M[1]]], [y[M[1]], cls[M[1]]]),
          epochs=150, batch_size=16, verbose=0,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=25, restore_best_weights=True),
                     tf.keras.callbacks.ReduceLROnPlateau(factor=.5, patience=8, min_lr=1e-6)])
p_r, p_c = model.predict([Xv[M[2]], Xcs[M[2]]], verbose=0); p_r = p_r.ravel(); p_c = p_c.argmax(1); yt = y[M[2]]
pp = pd.Series(p_r).groupby(pid[M[2]]).mean(); yp = pd.Series(yt).groupby(pid[M[2]]).first()
print(json.dumps(dict(treat=USE_TREAT, dedupe=DEDUPE, seed=SEED, secs=round(time.time()-t),
      rmse=float(np.sqrt(mean_squared_error(yt, p_r))), mae=float(mean_absolute_error(yt, p_r)), r2=float(r2_score(yt, p_r)),
      patient_r2=float(r2_score(yp, pp)), patient_mae=float(mean_absolute_error(yp, pp)),
      acc=float(accuracy_score(cls[M[2]], p_c)), f1_macro=float(f1_score(cls[M[2]], p_c, average='macro')),
      cm=confusion_matrix(cls[M[2]], p_c).tolist())))
