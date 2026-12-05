"""Architecture probes, patient-grouped 5-fold CV on deduped, leak-free data (no Treatment).
usage: python probe.py MODE
  colour     : 6 Lab stats (raw + card-corrected) + clinical -> GBM          (classical baseline)
  frozen     : frozen ImageNet features (effb0/resnet50) + clinical -> ridge
  cnn        : small 2D CNN from scratch on skin crop + clinical MLP (fusion)
  effb0      : fine-tuned EfficientNetB0 on skin crop + clinical MLP (fusion)
  effb0_img  : same, image only (no clinical)      -> ablation for the synopsis
Risk classes are derived from the predicted TSB (<12 / 12-15 / >15)."""
import os, sys, json, time, numpy as np, pandas as pd, cv2
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, r2_score, f1_score, confusion_matrix

MODE = sys.argv[1]
ROOT = os.environ.get('ROOT', os.path.expanduser('~/major_jaundice'))
C = f'{ROOT}/cache/'
df = pd.read_pickle(C + 'meta.pkl'); df = df[~df['drop']].reset_index(drop=True)
y = df['blood(mg/dL)'].values.astype(np.float32); g = df.patient_id.values
CLIN = np.c_[df.gestational_age, df['age(day)'], df.weight, (df.gender == 'M')].astype(np.float32)
folds = list(GroupKFold(5).split(df, y, g))


def risk(v): return np.where(v < 12, 0, np.where(v <= 15, 1, 2))


def clin_fit(tr):
    """impute age with train median, standardise with train stats"""
    X = CLIN.copy(); med = np.nanmedian(X[tr, 1]); X[np.isnan(X[:, 1]), 1] = med
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    return (X - mu) / sd


def report(pred):
    pp = pd.Series(pred).groupby(g).mean(); yp = pd.Series(y).groupby(g).first()
    out = dict(mode=MODE, img_r2=r2_score(y, pred), img_mae=mean_absolute_error(y, pred),
               pat_r2=r2_score(yp, pp), pat_mae=mean_absolute_error(yp, pp),
               pat_f1_macro=f1_score(risk(yp), risk(pp), average='macro'),
               pat_cm=confusion_matrix(risk(yp), risk(pp)).tolist())
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}), flush=True)
    np.save(C + f'oof_{MODE}.npy', pred)


pred = np.zeros_like(y)
t0 = time.time()

if MODE == 'colour':
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    X = np.c_[np.stack(df.raw), np.stack(df.white), CLIN]
    for tr, te in folds:
        pred[te] = HGB(max_iter=300, learning_rate=.05).fit(X[tr], y[tr]).predict(X[te])

elif MODE == 'frozen':
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    for name in ['effb0', 'resnet50']:
        F = np.load(C + f'feat_{name}.npy').astype(np.float32)
        for tr, te in folds:
            X = np.c_[F, clin_fit(tr)]
            pred[te] = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 20))).fit(X[tr], y[tr]).predict(X[te])
        MODE = f'frozen_{name}'; report(pred); pred = np.zeros_like(y)
    sys.exit()

else:
    import gpu, tensorflow as tf
    L = tf.keras.layers
    S = int(os.environ.get('IMG_SIZE', 224))
    if os.environ.get('MIXED') == '1':   # fp16 compute on tensor cores, fp32 output
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
    IM = np.stack([cv2.resize(cv2.cvtColor(cv2.imread(C + 'crops_wb/' + f.replace('.jpg', '.png')), cv2.COLOR_BGR2RGB), (S, S))
                   for f in df.image_idx]).astype(np.uint8)
    USE_CLIN = MODE != 'effb0_img'
    # geometric augmentation only: colour IS the signal, never jitter it
    aug = tf.keras.Sequential([L.RandomFlip('horizontal_and_vertical'), L.RandomRotation(0.5, fill_mode='reflect'),
                               L.RandomZoom((-0.15, 0.1), fill_mode='reflect')])

    def build():
        im_in = tf.keras.Input((S, S, 3), name='image'); x = aug(im_in)
        if MODE == 'cnn':
            x = L.Rescaling(1 / 255.)(x)
            for i, f in enumerate((32, 64, 128, 128)):
                x = L.Conv2D(f, 3, padding='same', use_bias=False)(x); x = L.BatchNormalization()(x); x = L.Activation('relu')(x)
                x = L.Conv2D(f, 3, padding='same', use_bias=False)(x); x = L.BatchNormalization()(x)
                x = L.Activation('relu', name='last_conv' if i == 3 else None)(x)   # Grad-CAM target
                x = L.MaxPooling2D()(x)
            x = L.GlobalAveragePooling2D()(x); base = None
        else:
            # input_tensor keeps backbone layers in the outer graph so Grad-CAM can reach 'top_activation'
            base = tf.keras.applications.EfficientNetB0(include_top=False, weights='imagenet', pooling='avg', input_tensor=x)
            base.trainable = False; x = base.output
        x = L.Dense(64, activation='relu')(L.Dropout(.3)(x))
        ins = [im_in]
        if USE_CLIN:
            c_in = tf.keras.Input((4,), name='clin'); ins.append(c_in)
            x = L.Concatenate()([x, L.Dense(32, activation='relu')(c_in)])
        x = L.Dense(64, activation='relu')(L.Dropout(.2)(x))
        return tf.keras.Model(ins, L.Dense(1, name='tsb', dtype='float32')(x)), base

    def ds(X, yy, shuffle):
        d = tf.data.Dataset.from_tensor_slices((tuple(X) if isinstance(X, list) else X, yy))
        if shuffle: d = d.shuffle(len(yy), reshuffle_each_iteration=True)
        return d.batch(32, drop_remainder=shuffle).prefetch(tf.data.AUTOTUNE)   # fixed batch shape, no retracing

    def fit(model, Xtr, ytr, Xva, yva, lr, epochs):
        model.compile(tf.keras.optimizers.AdamW(lr, weight_decay=1e-4), loss=tf.keras.losses.Huber(2.0), metrics=['mae'],
                      jit_compile=False)   # XLA compile of EfficientNet + random aug stalled for 15+ min on t3
        model.fit(ds(Xtr, ytr, True), validation_data=ds(Xva, yva, False), epochs=epochs, verbose=2,
                  callbacks=[tf.keras.callbacks.EarlyStopping('val_mae', patience=10, restore_best_weights=True),
                             tf.keras.callbacks.ReduceLROnPlateau('val_mae', factor=.5, patience=4)])

    for k, (tr, te) in enumerate(folds):
        tf.keras.utils.set_random_seed(k)
        # inner validation split by patient (10% of train patients) for early stopping
        pts = np.unique(g[tr]); rng = np.random.default_rng(k); vp = rng.choice(pts, len(pts) // 10, replace=False)
        va = tr[np.isin(g[tr], vp)]; tr2 = tr[~np.isin(g[tr], vp)]
        Xc = clin_fit(tr2)
        X = lambda idx: [IM[idx], Xc[idx]] if USE_CLIN else IM[idx]
        model, base = build()
        if base is None:
            fit(model, X(tr2), y[tr2], X(va), y[va], 1e-3, 120)
        else:
            fit(model, X(tr2), y[tr2], X(va), y[va], 1e-3, 15)           # head warm-up, backbone frozen
            base.trainable = True
            for layer in base.layers:                                     # keep BN frozen when fine-tuning on small data
                if isinstance(layer, L.BatchNormalization): layer.trainable = False
            fit(model, X(tr2), y[tr2], X(va), y[va], 1e-4, 60)
        pred[te] = model.predict(X(te), verbose=0).ravel()
        print(f'fold {k} done {time.time() - t0:.0f}s fold_mae {mean_absolute_error(y[te], pred[te]):.3f}', flush=True)
        if k == 0:
            model.save(C + f'model_{MODE}_fold0.keras')

report(pred)
print(f'total {time.time() - t0:.0f}s')
