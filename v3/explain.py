"""v3 explainability.

  python explain.py report  --runs outputs                 # dataset-level report from the 5 CV fold models
  python explain.py patient --runs outputs --patient 0823  # explanation card for one baby in the dataset
  python explain.py patient --runs outputs --photos a.jpg b.jpg c.jpg --ga 38 --age 5 --weight 3200 --sex M

'report' only uses held-out predictions: each fold's model explains the babies it never saw.
  agreement.png      scatter vs blood test, Bland-Altman, risk confusion matrix
  yellowness.json/png  predicted TSB change when the skin's Lab b* / L* / a* is shifted (counterfactual)
  clinical.json      permutation importance of each clinical value
  modality.json      error with the photo or the clinical values neutralised
  uncertainty.json   does disagreement between a baby's photos predict the error?
  gradcam.png        Grad-CAM on sample babies (supporting check only, see README)
'patient' uses the final model: prediction with a 95% range (from the CV Bland-Altman limits), risk, photo vs clinical share,
per-feature clinical contribution, yellowness response and Grad-CAM per photo -> card PNG + JSON."""
import os, json, argparse, numpy as np, pandas as pd, cv2
import core

ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=['report', 'patient'])
ap.add_argument('--data', default='../NeoJaundice')
ap.add_argument('--cache', default='../NeoJaundice/cache')
ap.add_argument('--runs', default='outputs')
ap.add_argument('--patient'); ap.add_argument('--photos', nargs='+')
ap.add_argument('--ga', type=float); ap.add_argument('--age', type=float); ap.add_argument('--weight', type=float)
ap.add_argument('--sex', choices=['M', 'F'])
ap.add_argument('--cam-layer', default='top_activation')
ap.add_argument('--gpu-mem', type=int, default=None)
a = ap.parse_args()

tf = core.setup_tf(a.gpu_mem, mixed=False)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error as MAE, confusion_matrix
RISK = ['Low', 'Medium', 'High']


# ---------------------------------------------------------------- building blocks
def load(d):
    return tf.keras.models.load_model(os.path.join(d, 'model.keras')), core.ClinScaler.load(os.path.join(d, 'scaler.json'))


def predict(model, ims, xc):
    return model.predict([ims.astype(np.float32), xc], batch_size=64, verbose=0).ravel()


def shift_lab(ims, ch, delta):
    """Counterfactual: move every pixel's CIE Lab channel by delta in real units (L* 0-100, a*/b* about +-128),
    keep the rest. delta=0 gives the round-tripped image, which is the baseline for every shift."""
    out = np.empty_like(ims)
    for i, im in enumerate(ims):
        lab = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        lab[..., ch] += delta
        out[i] = np.clip(np.rint(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255), 0, 255)
    return out


def gradcam(model, im, xc, layer):
    gm = tf.keras.Model(model.inputs, [model.get_layer(layer).output, model.output])
    with tf.GradientTape() as tape:
        fmap, out = gm([tf.constant(im[None].astype(np.float32)), tf.constant(xc[None])], training=False)
        tape.watch(fmap)
        target = tf.cast(out, tf.float32)[:, 0]          # must be computed inside the tape
    grads = tf.cast(tape.gradient(target, fmap)[0], tf.float32); fmap = tf.cast(fmap[0], tf.float32)
    cam = tf.nn.relu(tf.reduce_sum(fmap * tf.reduce_mean(grads, axis=(0, 1)), -1)).numpy()
    cam = cv2.resize(cam, im.shape[:2][::-1], interpolation=cv2.INTER_CUBIC)
    return cam / (cam.max() + 1e-8)


DELTAS = [-10, -5, 0, 5, 10]
CHANNELS = [(2, 'b* (yellow)'), (0, 'L* (lightness)'), (1, 'a* (red)')]


# ---------------------------------------------------------------- dataset-level report
def report():
    out = os.path.join(a.runs, 'report'); os.makedirs(out, exist_ok=True)
    df, IM, CLIN = core.load_dataset(a.data, a.cache)
    oof = pd.read_csv(os.path.join(a.runs, 'oof.csv'), dtype={'patient_id': str})
    assert (oof.image_idx.values == df.image_idx.values).all(), 'oof.csv does not match the dataset order'
    y, g, folds = oof.tsb.values, oof.patient_id.values, oof.fold.values

    # 1. agreement with the blood test (per baby)
    b = oof.groupby('patient_id').agg(tsb=('tsb', 'first'), pred=('pred', 'mean'), spread=('pred', 'std'), n=('pred', 'size'))
    diff, mean = b.pred - b.tsb, (b.pred + b.tsb) / 2
    bias, loa = diff.mean(), 1.96 * diff.std()
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    ax[0].scatter(b.tsb, b.pred, s=10, alpha=.5); lim = [0, 27]; ax[0].plot(lim, lim, 'r--')
    for c in core.RISK_CUTS: ax[0].axvline(c, c='grey', ls=':'); ax[0].axhline(c, c='grey', ls=':')
    ax[0].set(xlabel='blood TSB (mg/dL)', ylabel='predicted TSB', title='Held-out babies (5-fold CV)')
    ax[1].scatter(mean, diff, s=10, alpha=.5)
    for v, s in [(bias, '-'), (bias + loa, '--'), (bias - loa, '--')]: ax[1].axhline(v, c='r', ls=s)
    ax[1].set(xlabel='mean of predicted and blood TSB', ylabel='predicted - blood',
              title=f'Bland-Altman: bias {bias:+.2f}, 95% limits {bias - loa:+.2f} to {bias + loa:+.2f}')
    cm = confusion_matrix(core.risk(b.tsb), core.risk(b.pred))
    ax[2].imshow(cm, cmap='Blues'); ax[2].set(xticks=range(3), yticks=range(3), xticklabels=RISK, yticklabels=RISK,
                                              xlabel='predicted risk', ylabel='true risk', title='Risk class (per baby)')
    for i in range(3):
        for j in range(3): ax[2].text(j, i, cm[i, j], ha='center', va='center')
    plt.tight_layout(); plt.savefig(os.path.join(out, 'agreement.png'), dpi=110); plt.close()

    # 2-4. counterfactual colour, clinical permutation, modality - each fold's model on its own held-out babies
    rng = np.random.default_rng(0)
    yel = {n: {d: [] for d in DELTAS} for _, n in CHANNELS}
    perm = {n: [] for n in core.CLIN_NAMES}; mod = dict(full=[], no_photo=[], no_clinical=[])
    for k in sorted(set(folds)):
        model, sc = load(os.path.join(a.runs, f'fold{k}'))
        te = np.where(folds == k)[0]; ims, xc = IM[te], sc.transform(CLIN[te]); base = predict(model, ims, xc)
        rt = predict(model, shift_lab(ims, 0, 0), xc)                    # baseline after the same colour round trip
        for ch, n in CHANNELS:
            for d in DELTAS:
                yel[n][d].append(np.mean(predict(model, shift_lab(ims, ch, d), xc) - rt) if d else 0.0)
        for j, n in enumerate(core.CLIN_NAMES):
            xp = xc.copy(); xp[:, j] = rng.permutation(xp[:, j])
            perm[n].append(MAE(y[te], predict(model, ims, xp)) - MAE(y[te], base))
        mean_img = np.broadcast_to(IM[folds != k].reshape(-1, 3).mean(0).astype(np.uint8), ims.shape)
        mod['full'].append(MAE(y[te], base))
        mod['no_photo'].append(MAE(y[te], predict(model, mean_img, xc)))      # photo replaced by average skin colour
        mod['no_clinical'].append(MAE(y[te], predict(model, ims, np.zeros_like(xc))))  # clinical set to training mean
        del model; tf.keras.backend.clear_session()
        print(f'fold {k} explained', flush=True)
    yel = {n: {d: float(np.mean(v)) for d, v in c.items()} for n, c in yel.items()}
    json.dump(yel, open(os.path.join(out, 'yellowness.json'), 'w'), indent=1)
    json.dump({n: float(np.mean(v)) for n, v in perm.items()}, open(os.path.join(out, 'clinical.json'), 'w'), indent=1)
    json.dump({n: float(np.mean(v)) for n, v in mod.items()}, open(os.path.join(out, 'modality.json'), 'w'), indent=1)
    plt.figure(figsize=(6, 4))
    for n, c in yel.items(): plt.plot(DELTAS, [c[d] for d in DELTAS], 'o-', label=n)
    plt.axhline(0, c='grey', lw=.5); plt.xlabel('shift applied to skin colour (CIE Lab units)')
    plt.ylabel('change in predicted TSB (mg/dL)'); plt.title('What the model reacts to'); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out, 'yellowness.png'), dpi=110); plt.close()

    # 5. uncertainty: is disagreement between a baby's photos a useful "low confidence" flag?
    bb = b[b.n > 1].copy(); bb['err'] = (bb.pred - bb.tsb).abs()
    hi = bb.spread > bb.spread.quantile(.8)
    unc = dict(spearman_spread_vs_error=float(bb.spread.corr(bb.err, method='spearman')),
               mae_most_consistent_80pct=float(bb.err[~hi].mean()), mae_least_consistent_20pct=float(bb.err[hi].mean()),
               spread_threshold_mgdl=float(bb.spread.quantile(.8)))
    json.dump(unc, open(os.path.join(out, 'uncertainty.json'), 'w'), indent=1)

    # 6. Grad-CAM on 8 held-out babies spanning the TSB range (fold model that did not train on them)
    order = b.sort_values('tsb').index.values; pick = order[np.linspace(0, len(order) - 1, 8).astype(int)]
    fig, ax = plt.subplots(2, 8, figsize=(24, 6.5))
    for j, pid in enumerate(pick):
        i = np.where(g == pid)[0][0]; k = folds[i]; model, sc = load(os.path.join(a.runs, f'fold{k}'))
        cam = gradcam(model, IM[i], sc.transform(CLIN[i:i+1])[0], a.cam_layer)
        ax[0, j].imshow(IM[i]); ax[0, j].set_title(f'blood {y[i]:.1f} / pred {oof.pred[i]:.1f}', fontsize=9)
        ax[1, j].imshow(IM[i]); ax[1, j].imshow(cam, cmap='jet', alpha=.45)
        for x in ax[:, j]: x.axis('off')
    plt.suptitle(f'Grad-CAM ({a.cam_layer}) on held-out babies: supporting check only'); plt.tight_layout()
    plt.savefig(os.path.join(out, 'gradcam.png'), dpi=100); plt.close()
    summary = dict(bland_altman=dict(bias=float(bias), loa_low=float(bias - loa), loa_high=float(bias + loa)),
                   population_mean_rgb=IM.reshape(-1, 3).mean(0).tolist(),   # "no photo" input for the patient card
                   yellowness=yel, clinical=json.load(open(os.path.join(out, 'clinical.json'))),
                   modality=json.load(open(os.path.join(out, 'modality.json'))), uncertainty=unc)
    json.dump(summary, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summary))


# ---------------------------------------------------------------- one baby
def patient():
    model, sc = load(os.path.join(a.runs, 'final'))
    if a.patient:
        df, IM, CLIN = core.load_dataset(a.data, a.cache)
        idx = np.where(df.patient_id.values == a.patient)[0]
        assert len(idx), f'patient {a.patient} not found (or all photos were duplicates)'
        ims, clin, truth, name = IM[idx], CLIN[idx[:1]], float(df[core.TARGET].values[idx[0]]), a.patient
        note = 'NOTE: this baby was in the final model\'s training data; use CV results for honest accuracy.'
    else:
        assert a.photos and None not in (a.ga, a.age, a.weight, a.sex), 'need --photos and --ga --age --weight --sex'
        crops = [core.skin_crop(cv2.imread(p)) for p in a.photos]
        ims = np.stack([cv2.resize(cv2.cvtColor(c[0], cv2.COLOR_BGR2RGB), (core.IMG, core.IMG), interpolation=cv2.INTER_AREA)
                        for c in crops])
        clin = np.array([[a.ga, a.age, a.weight, float(a.sex == 'M')]]); truth, name = None, 'new'
        bad = [os.path.basename(p) for p, c in zip(a.photos, crops) if not c[2]]
        note = (f'WARNING: card skin window or white reference not found in {", ".join(bad)}; '
                'central crop / no white balance used, prediction less reliable.') if bad else ''
    xc = np.repeat(sc.transform(clin), len(ims), 0)
    # plain prediction, exactly as in CV (the 95% range below was measured on these)
    per_photo = predict(model, ims, xc); tsb = float(per_photo.mean())
    # Uncertainty: the 95% Bland-Altman limits measured on held-out babies (report). Disagreement between a baby's
    # photos was tested as a confidence signal and does NOT predict the error (Spearman ~0.04), so it is shown only.
    spread = float(per_photo.std(ddof=1)) if len(ims) > 1 else 0.0
    summ = json.load(open(os.path.join(a.runs, 'report', 'summary.json'))); ba = summ['bland_altman']
    lo, hi = max(0.0, tsb - ba['loa_high']), tsb - ba['loa_low']   # blood TSB range consistent with this prediction
    contrib = {}
    for j, n in enumerate(core.CLIN_NAMES):                              # value -> training average, effect on prediction
        x0 = xc.copy(); x0[:, j] = 0; contrib[n] = float(tsb - predict(model, ims, x0).mean())
    # "clinical only": photo replaced by the POPULATION average skin colour (not this baby's own colour)
    mean_img = np.broadcast_to(np.rint(summ['population_mean_rgb']).astype(np.uint8), ims.shape)
    no_clin, no_photo = float(predict(model, ims, np.zeros_like(xc)).mean()), float(predict(model, mean_img, xc).mean())
    roundtrip = float(predict(model, shift_lab(ims, 2, 0), xc).mean())
    yel = {d: float(predict(model, shift_lab(ims, 2, d), xc).mean() - roundtrip) if d else 0.0 for d in DELTAS}
    r = int(core.risk(tsb))
    # screening decision from calibrate.py (cross-fitted referral rule); predictions are compressed at the top,
    # so the rule refers well below 15 to catch most babies whose true TSB is above 15
    cal_path = os.path.join(a.runs, 'calibration.json')
    if os.path.exists(cal_path):
        ref = json.load(open(cal_path))['referral']
        refer = tsb >= ref['threshold']
        flag = (f"RESEARCH THRESHOLD EXCEEDED (pred >= {ref['threshold']:.1f}; rule catches "
                f"{100 * ref['cv_sensitivity']:.0f}% of babies with TSB > {ref['level']:g} in CV)") if refer else \
               f"below research threshold; does not rule out jaundice (pred < {ref['threshold']:.1f})"
    else:
        refer, flag = None, 'run calibrate.py to get the screening rule'
    res = dict(baby=name, predicted_tsb=round(tsb, 2), descriptive_cv_agreement_range=[round(lo, 1), round(hi, 1)], risk=RISK[r],
               blood_test_recommended=refer, flag=flag,
               per_photo=[round(float(v), 2) for v in per_photo], photo_disagreement_sd=round(spread, 2), blood_tsb=truth,
               prediction_without_clinical=round(no_clin, 2), prediction_from_clinical_only=round(no_photo, 2),
               clinical_contribution=contrib, yellowness_response=yel, note=note)
    os.makedirs(os.path.join(a.runs, 'patients'), exist_ok=True)
    stem = os.path.join(a.runs, 'patients', f'baby_{name}')
    json.dump(res, open(stem + '.json', 'w'), indent=1)

    n = len(ims); fig = plt.figure(figsize=(4 * n + 8, 8))
    for i in range(n):
        cam = gradcam(model, ims[i], xc[i], a.cam_layer)
        ax = fig.add_subplot(2, n + 2, i + 1); ax.imshow(ims[i]); ax.set_title(f'photo {i+1}: {per_photo[i]:.1f}'); ax.axis('off')
        ax = fig.add_subplot(2, n + 2, n + 2 + i + 1); ax.imshow(ims[i]); ax.imshow(cam, cmap='jet', alpha=.45)
        ax.set_title('Grad-CAM'); ax.axis('off')
    ax = fig.add_subplot(2, n + 2, (n + 1, n + 2)); ax.axis('off')
    txt = [f'Predicted TSB: {tsb:.1f} mg/dL', f'CV agreement range (not a patient interval): {lo:.1f} - {hi:.1f}', f'Risk: {RISK[r]}']
    txt += [f'Blood test: {truth:.1f}'] if truth is not None else []
    txt += [res['flag'], '', f'Photo only (clinical at average): {no_clin:.1f}', f'Clinical only (average skin): {no_photo:.1f}', '',
            'Clinical values moved the prediction by:'] + [f'  {k}: {v:+.2f}' for k, v in contrib.items()]
    ax.text(0, 1, '\n'.join(txt), va='top', family='monospace', fontsize=11)
    ax = fig.add_subplot(2, n + 2, (2 * n + 3, 2 * n + 4))
    ax.plot(DELTAS, [yel[d] for d in DELTAS], 'o-', c='goldenrod'); ax.axhline(0, c='grey', lw=.5)
    ax.set(xlabel='skin made less / more yellow (CIE b* units)', ylabel='change in predicted TSB', title='Yellowness response')
    if note: fig.text(.01, .01, note, fontsize=9, color='grey')
    plt.tight_layout(); plt.savefig(stem + '.png', dpi=100); plt.close()
    print(json.dumps(res))


report() if a.mode == 'report' else patient()
