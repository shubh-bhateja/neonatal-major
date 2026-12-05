"""Post-hoc recalibration of v3, legacy exploratory evaluation (not fully nested), plus the screening (referral) rule.

  python calibrate.py --runs outputs outputs_s1 outputs_s2 --save outputs

v3 predictions are compressed: the slope of predicted vs true TSB is about 0.68, so babies above 18 mg/dL come out
about 4.7 too low. Every option below is CROSS-FITTED: for CV fold k, the correction is learned only from the other
folds' babies, then applied to fold k. No baby's own blood value is used to correct its own prediction.

  none       raw prediction (most accurate TSB)
  isotonic   monotone curve fit of true on predicted
  deshrink   inverse regression: (pred - c) / a, where pred = a*true + c. Undoes the compression,
             but widens the errors.
  cutoffs    raw prediction with the Low/Medium/High cut-offs re-learned to maximise macro-F1
  referral   "blood test recommended" if pred >= t, with t set so a target share (e.g. 90%) of babies
             above a TSB level (e.g. 15) are referred

Writes <save>/calibration.json (referral threshold fitted on all held-out predictions, used by explain.py patient),
<save>/report/calibration_eval.json and <save>/report/referral_curve.png."""
import os, json, argparse, numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import r2_score, mean_absolute_error, f1_score, recall_score, roc_auc_score
import core

ap = argparse.ArgumentParser()
ap.add_argument('--runs', nargs='+', required=True, help='run dirs with oof.csv (e.g. one per seed)')
ap.add_argument('--save', required=True, help='run dir that holds the final model; calibration.json goes here')
ap.add_argument('--level', type=float, default=15.0, help='refer babies whose TSB is above this (mg/dL)')
ap.add_argument('--sens', type=float, default=0.90, help='target share of those babies to refer')
a = ap.parse_args()


def babies(run):
    o = pd.read_csv(os.path.join(run, 'oof.csv'), dtype={'patient_id': str})
    return o.groupby('patient_id').agg(y=('tsb', 'first'), p=('pred', 'mean'), f=('fold', 'first'))


def tune_cutoffs(p, y):
    grid = [(c1, c2) for c1 in np.arange(8, 14.01, .25) for c2 in np.arange(c1 + .5, 17.01, .25)]
    return max(grid, key=lambda c: f1_score(core.risk(y), risk_at(p, c), average='macro'))


def risk_at(t, c):
    t = np.asarray(t); return np.where(t < c[0], 0, np.where(t <= c[1], 1, 2))


def referral_threshold(p, y, level, sens):
    pos = np.sort(p[y > level])
    return float(pos[int(np.floor((1 - sens) * len(pos)))])   # refer if pred >= this -> >= sens of positives


def evaluate(b):
    y, p, f = b.y.values, b.p.values, b.f.values
    est = {m: np.zeros_like(p) for m in ('none', 'isotonic', 'deshrink')}
    cls_cut = np.zeros(len(p), int); refer = {}
    for lv, s in [(12, .90), (12, .95), (15, .90), (15, .95)]:
        refer[(lv, s)] = np.zeros(len(p), bool)
    for k in np.unique(f):
        tr, te = f != k, f == k
        est['none'][te] = p[te]
        est['isotonic'][te] = IsotonicRegression(out_of_bounds='clip').fit(p[tr], y[tr]).predict(p[te])
        sl, ic = np.polyfit(y[tr], p[tr], 1); est['deshrink'][te] = (p[te] - ic) / sl
        cls_cut[te] = risk_at(p[te], tune_cutoffs(p[tr], y[tr]))
        for (lv, s) in refer:
            refer[(lv, s)][te] = p[te] >= referral_threshold(p[tr], y[tr], lv, s)
    out = {}
    R = core.risk(y)
    for m, e in est.items():
        c = core.risk(e)
        out[m] = dict(r2=r2_score(y, e), mae=mean_absolute_error(y, e), risk_f1_macro=f1_score(R, c, average='macro'),
                      high_recall=recall_score(R, c, labels=[2], average='macro'),
                      low_recall=recall_score(R, c, labels=[0], average='macro'), mean_error_above_18=float((e - y)[y > 18].mean()))
    out['cutoffs'] = dict(out['none'], risk_f1_macro=f1_score(R, cls_cut, average='macro'),
                          high_recall=recall_score(R, cls_cut, labels=[2], average='macro'),
                          low_recall=recall_score(R, cls_cut, labels=[0], average='macro'))
    for (lv, s), r in refer.items():
        P = y > lv
        out[f'referral_above_{lv:g}_sens{int(s * 100)}'] = dict(
            sensitivity=r[P].mean(), specificity=(~r[~P]).mean(), referred_pct=100 * r.mean(),
            missed=int((P & ~r).sum()), highest_missed_tsb=float(y[P & ~r].max()) if (P & ~r).any() else 0.0)
    out['auc_above_12'], out['auc_above_15'] = roc_auc_score(y > 12, p), roc_auc_score(y > 15, p)
    return out


def mean_of(dicts):
    if isinstance(dicts[0], dict):
        return {k: mean_of([d[k] for d in dicts]) for k in dicts[0]}
    return float(np.mean(dicts))


B = [babies(r) for r in a.runs]
ev = mean_of([evaluate(b) for b in B])
ev['n_runs'] = len(B)
ev['validation_limitation'] = 'Base models generating calibration OOF predictions may have trained on outer test patients. Use v4 nested training with disjoint calibration for final claims.'

# final referral rule: fitted on every baby's held-out prediction, pooled over runs (used for new patients)
pool = pd.concat(B)
thr = referral_threshold(pool.p.values, pool.y.values, a.level, a.sens)
cal = dict(referral=dict(level=a.level, target_sensitivity=a.sens, threshold=thr,
                         cv_sensitivity=ev[f'referral_above_{a.level:g}_sens{int(a.sens * 100)}']['sensitivity'],
                         cv_specificity=ev[f'referral_above_{a.level:g}_sens{int(a.sens * 100)}']['specificity']))
json.dump(cal, open(os.path.join(a.save, 'calibration.json'), 'w'), indent=1)
os.makedirs(os.path.join(a.save, 'report'), exist_ok=True)
json.dump(ev, open(os.path.join(a.save, 'report', 'calibration_eval.json'), 'w'), indent=1)

# trade-off curve: share of TSB>level babies referred vs share of all babies referred, over thresholds
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ts = np.arange(6, 18.01, .25)
fig, ax = plt.subplots(figsize=(7, 4.5))
for lv, c in [(12, 'tab:orange'), (15, 'tab:red')]:
    sens = [np.mean([(b.p[b.y > lv] >= t).mean() for b in B]) for t in ts]
    ax.plot(ts, sens, c=c, label=f'babies with TSB > {lv} referred')
ax.plot(ts, [np.mean([(b.p >= t).mean() for b in B]) for t in ts], 'k--', label='all babies referred')
ax.axvline(thr, c='grey', ls=':'); ax.text(thr, .03, f' rule: pred >= {thr:.1f}', fontsize=9)
ax.set(xlabel='refer for blood test if predicted TSB >= (mg/dL)', ylabel='share referred',
       title='Screening trade-off (held-out babies, mean of runs)'); ax.legend(); plt.tight_layout()
plt.savefig(os.path.join(a.save, 'report', 'referral_curve.png'), dpi=110)
print(json.dumps(dict(calibration=cal, eval=ev)))
