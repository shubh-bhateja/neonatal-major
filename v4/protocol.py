"""Statistical primitives. No model fitting or I/O at import time."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, f1_score, confusion_matrix


def lds_weights(training_labels, sigma=2.0):
    """Fit label-density weights ONLY on the proper training partition."""
    y = np.asarray(training_labels, dtype=float)
    if y.size == 0 or not np.isfinite(y).all():
        raise ValueError('Training labels must be nonempty and finite')
    bins = np.clip(y.astype(int), 0, 40)
    density = gaussian_filter1d(np.bincount(bins, minlength=41).astype(float), sigma)
    weights = 1 / np.sqrt(np.maximum(density[bins], 1e-8))
    return (weights / weights.mean()).astype(np.float32)


def conformal_radius(y_cal, p_cal, alpha=0.05):
    """Finite-sample split conformal quantile, with infinity when n is too small.

    Requires a model and all its choices fixed before seeing calibration labels.
    Marginal coverage relies on exchangeability; no subgroup/OOD guarantee.
    """
    if not 0 < alpha < 1:
        raise ValueError('alpha must lie in (0,1)')
    residual = np.abs(np.asarray(y_cal) - np.asarray(p_cal))
    if residual.size == 0 or not np.isfinite(residual).all():
        raise ValueError('Calibration residuals must be nonempty and finite')
    k = int(np.ceil((len(residual) + 1) * (1 - alpha)))
    return float(np.sort(residual)[k - 1]) if k <= len(residual) else float('inf')


def referral_threshold(y_cal, p_cal, level=15.0, sensitivity=0.95):
    """Empirical calibration-set threshold, NOT a guaranteed future sensitivity."""
    if not 0 < sensitivity <= 1:
        raise ValueError('sensitivity must lie in (0,1]')
    positive = np.sort(np.asarray(p_cal)[np.asarray(y_cal) > level])
    if len(positive) == 0:
        return None
    return float(positive[int(np.floor((1 - sensitivity) * len(positive)))])


def wilson(successes, total, z=1.959963984540054):
    if total == 0:
        return [None, None]
    p = successes / total
    den = 1 + z*z/total
    centre = (p + z*z/(2*total))/den
    half = z*np.sqrt(p*(1-p)/total + z*z/(4*total*total))/den
    return [float(centre-half), float(centre+half)]


def metrics(y, p, lo=None, hi=None, refer=None, level=15.0):
    y, p = np.asarray(y), np.asarray(p)
    e = p - y
    result = dict(n=len(y), mae=float(mean_absolute_error(y,p)),
        rmse=float(np.sqrt(mean_squared_error(y,p))), r2=float(r2_score(y,p)),
        bias=float(e.mean()), loa=[float(e.mean()-1.96*e.std(ddof=1)), float(e.mean()+1.96*e.std(ddof=1))],
        mean_error_above18=float(e[y>18].mean()) if (y>18).any() else None,
        n_above18=int((y>18).sum()))
    bands=lambda x:np.where(np.asarray(x)<12,0,np.where(np.asarray(x)<=15,1,2))
    result['experimental_band_accuracy']=float(np.mean(bands(y)==bands(p)))
    result['experimental_band_macro_f1']=float(f1_score(bands(y),bands(p),labels=[0,1,2],average='macro',zero_division=0))
    result['experimental_band_confusion']=confusion_matrix(bands(y),bands(p),labels=[0,1,2]).tolist()
    positive = y > level
    result['auc_above15'] = float(roc_auc_score(positive,p)) if len(np.unique(positive))==2 else None
    if lo is not None:
        covered = (y >= np.asarray(lo)) & (y <= np.asarray(hi))
        result.update(coverage95=float(covered.mean()), mean_interval_width=float(np.mean(np.asarray(hi)-lo)),
                      coverage95_ci=wilson(int(covered.sum()),len(y)))
    if refer is not None:
        refer = np.asarray(refer,dtype=bool)
        tp, tn = int((refer & positive).sum()), int((~refer & ~positive).sum())
        npos, nneg = int(positive.sum()), int((~positive).sum())
        missed = positive & ~refer
        fp,fn=nneg-tn,npos-tp
        result.update(precision=tp/(tp+fp) if tp+fp else None,negative_predictive_value=tn/(tn+fn) if tn+fn else None,
            referral_accuracy=(tp+tn)/len(y),referral_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
            referral_confusion=[[tn,fp],[fn,tp]],n_positive=npos,n_negative=nneg)
        result.update(sensitivity=tp/npos if npos else None, specificity=tn/nneg if nneg else None,
                      sensitivity_ci=wilson(tp,npos), specificity_ci=wilson(tn,nneg),
                      referred_fraction=float(refer.mean()), missed=int(missed.sum()),
                      highest_missed_tsb=float(y[missed].max()) if missed.any() else None)
    return result


def bootstrap(y, p, seed=2026, n=2000):
    """Resample patients, not photos. Conditional on the fitted OOF predictions."""
    y,p=np.asarray(y),np.asarray(p); rng=np.random.default_rng(seed)
    values=[]
    for _ in range(n):
        i=rng.integers(0,len(y),len(y)); yy,pp=y[i],p[i]
        err=pp-yy
        values.append([np.mean(abs(err)),np.sqrt(np.mean(err**2)),1-np.sum(err**2)/np.sum((yy-yy.mean())**2)])
    a=np.asarray(values)
    return {k:np.quantile(a[:,j],[.025,.975]).tolist() for j,k in enumerate(['mae','rmse','r2'])}


def assert_disjoint(*partitions):
    sets=[set(map(str,p)) for p in partitions]
    for i,s in enumerate(sets):
        for t in sets[i+1:]:
            if s & t:
                raise ValueError('Patient leakage between partitions')
