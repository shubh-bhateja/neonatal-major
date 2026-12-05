"""Train v3.
  python train.py --data ../NeoJaundice --cache ../NeoJaundice/cache --out outputs          # 5-fold CV (honest metrics)
  python train.py ... --final                                                               # + model on all babies
CV: folds grouped by baby (no baby's photos in both train and test). Writes
  outputs/cv_metrics.json, outputs/oof.csv, outputs/fold{k}/model.keras + scaler.json  (used by explain.py)
Final: outputs/final/model.keras + scaler.json  (used for new babies)."""
import os, json, time, argparse, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, f1_score, confusion_matrix
import core
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v4.protocol import lds_weights

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='../NeoJaundice')
ap.add_argument('--cache', default='../NeoJaundice/cache')
ap.add_argument('--out', default='outputs')
ap.add_argument('--folds', type=int, default=5)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--no-clin', action='store_true', help='photo-only ablation')
ap.add_argument('--final', action='store_true', help='also train a deployment model on all babies')
ap.add_argument('--backbone', default='b0', choices=list(core.BACKBONES))
ap.add_argument('--lds', action='store_true', help='weight samples by inverse sqrt of smoothed label density (imbalanced regression)')
ap.add_argument('--gpu-mem', type=int, default=None, help='cap GPU memory (MB) to share the GPU')
a = ap.parse_args()

tf = core.setup_tf(a.gpu_mem)
os.makedirs(a.out, exist_ok=True)
df, IM, CLIN = core.load_dataset(a.data, a.cache)
y = df[core.TARGET].values.astype(np.float32)
g = df.patient_id.values
USE_CLIN = not a.no_clin


def dataset(idx, Xc, shuffle, weights=None):
    X = (IM[idx], Xc[idx]) if USE_CLIN else IM[idx]
    d = tf.data.Dataset.from_tensor_slices((X, y[idx], weights) if weights is not None else (X, y[idx]))
    if shuffle:
        d = d.shuffle(len(idx), seed=a.seed, reshuffle_each_iteration=True)
    return d.batch(32, drop_remainder=shuffle).prefetch(tf.data.AUTOTUNE)


def fit_one(tr, va, seed):
    """Two-stage fit: head warm-up with frozen backbone, then full fine-tune (BatchNorm kept frozen).
    Early stopping on a held-out set of babies (va)."""
    tf.keras.utils.set_random_seed(seed)
    train_weights = lds_weights(y[tr]) if a.lds else None
    scaler = core.ClinScaler().fit(CLIN[tr]); Xc = scaler.transform(CLIN)
    model, base = core.build_model(USE_CLIN, a.backbone)
    cbs = lambda: [tf.keras.callbacks.EarlyStopping('val_mae', patience=10, restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau('val_mae', factor=.5, patience=4)]
    for lr, epochs, unfreeze in [(1e-3, 15, False), (1e-4, 60, True)]:
        if unfreeze:
            base.trainable = True
            for layer in base.layers:
                if isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = False
        model.compile(tf.keras.optimizers.AdamW(lr, weight_decay=1e-4), loss=tf.keras.losses.Huber(2.0),
                      metrics=['mae'], jit_compile=False)
        model.fit(dataset(tr, Xc, True, train_weights), validation_data=dataset(va, Xc, False), epochs=epochs, verbose=2, callbacks=cbs())
    return model, scaler, Xc


def split_val(idx, seed):
    """Hold out 10% of the babies in idx for early stopping."""
    pts = np.unique(g[idx]); vp = np.random.default_rng(seed).choice(pts, len(pts) // 10, replace=False)
    return idx[~np.isin(g[idx], vp)], idx[np.isin(g[idx], vp)]


def metrics(pred):
    pp = pd.Series(pred).groupby(g).mean(); yp = pd.Series(y).groupby(g).first()
    return dict(
        per_photo=dict(r2=r2_score(y, pred), mae=mean_absolute_error(y, pred), rmse=float(np.sqrt(mean_squared_error(y, pred)))),
        per_baby=dict(r2=r2_score(yp, pp), mae=mean_absolute_error(yp, pp), rmse=float(np.sqrt(mean_squared_error(yp, pp))),
                      risk_f1_macro=f1_score(core.risk(yp), core.risk(pp), average='macro'),
                      risk_confusion_low_med_high=confusion_matrix(core.risk(yp), core.risk(pp)).tolist()),
        n_photos=len(y), n_babies=int(len(yp)), photo_only=not USE_CLIN, seed=a.seed, backbone=a.backbone, img=core.IMG, lds=a.lds)


t0 = time.time()
pred = np.zeros_like(y); fold_of = np.zeros(len(y), int)
for k, (tr, te) in enumerate(GroupKFold(a.folds).split(df, y, g)):
    tr2, va = split_val(tr, a.seed * 100 + k)
    model, scaler, Xc = fit_one(tr2, va, a.seed * 100 + k)
    pred[te] = model.predict(dataset(te, Xc, False), verbose=0).ravel(); fold_of[te] = k
    d = os.path.join(a.out, f'fold{k}'); os.makedirs(d, exist_ok=True)
    model.save(os.path.join(d, 'model.keras')); scaler.save(os.path.join(d, 'scaler.json'))
    print(f'fold {k} done {time.time() - t0:.0f}s  MAE {mean_absolute_error(y[te], pred[te]):.3f}', flush=True)

m = metrics(pred)
json.dump(m, open(os.path.join(a.out, 'cv_metrics.json'), 'w'), indent=2)
pd.DataFrame(dict(image_idx=df.image_idx, patient_id=g, fold=fold_of, tsb=y, pred=pred)).to_csv(os.path.join(a.out, 'oof.csv'), index=False)
print(json.dumps(m), flush=True)

if a.final:
    tr, va = split_val(np.arange(len(y)), a.seed * 100 + 99)
    model, scaler, _ = fit_one(tr, va, a.seed * 100 + 99)
    d = os.path.join(a.out, 'final'); os.makedirs(d, exist_ok=True)
    model.save(os.path.join(d, 'model.keras')); scaler.save(os.path.join(d, 'scaler.json'))
    print('final model saved', flush=True)
print(f'total {time.time() - t0:.0f}s')
