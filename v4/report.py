"""Generate evidence tables, scientific plots, and a standalone HTML report."""
import argparse,json,html,platform,hashlib,re
from pathlib import Path
import numpy as np,pandas as pd
from .protocol import bootstrap


def discover(root):
    found=[]
    for p in sorted(Path(root).rglob('oof.csv')):
        if p.parent.name.startswith('fold'):continue
        metric=p.parent/'metrics.json'
        if not metric.exists():continue
        m=json.loads(metric.read_text())
        if 'coverage95' not in m:continue
        name=str(p.parent.relative_to(root));found.append((name,p,m))
    return found


def generate(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);runs=discover(root)
    rows=[]
    for name,p,m in runs:
        rows.append(dict(run=name,**{k:m.get(k) for k in ['n','mae','rmse','r2','bias','mean_error_above18','coverage95','mean_interval_width','sensitivity','specificity','missed','highest_missed_tsb']}))
    table=pd.DataFrame(rows);table.to_csv(out/'all_results.csv',index=False)
    if table.empty:raise ValueError('No completed runs')
    table['variant']=table.run.map(lambda s:s.split('/')[-1] if '/' in s else re.sub(r'_seed[012]$','',s))
    base=table.groupby('variant').filter(lambda g:len(g)==3)
    summary=base.groupby('variant')[['mae','rmse','r2','coverage95','sensitivity','specificity']].agg(['mean','std'])
    summary.to_csv(out/'repeated_partition_summary.csv')
    screening=[]
    for name,p,m in runs:
        variant=name.split('/')[-1] if '/' in name else re.sub(r'_seed[012]$','',name)
        screening.append(dict(variant=variant,**{k:m.get(k) for k in ['sensitivity','specificity','precision','referral_accuracy','referral_f1','referred_fraction']}))
    screen=pd.DataFrame(screening).groupby('variant').filter(lambda g:len(g)==3).groupby('variant').mean(numeric_only=True)
    screen.to_csv(out/'screening_tradeoffs.csv')
    screen_html=screen.to_html(float_format=lambda x:f'{100*x:.1f}%',border=0)
    ensemble=table[table['variant']=='ensemble']
    headline=(f"The fixed CNN/boosting ensemble averaged MAE {ensemble.mae.mean():.2f} mg/dL and R² {ensemble.r2.mean():.3f} across three patient partitions." if len(ensemble)==3 else 'Completed internal validation results are reported below.')
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(9,5))
    v=summary.sort_values(('mae','mean'),ascending=False)
    ax.barh(v.index,v[('mae','mean')],xerr=v[('mae','std')],color='#247c8d',capsize=4)
    ax.set(xlabel='Patient MAE (mg/dL); error bars = SD across three partitions',title='Repeated internal validation of model variants')
    fig.tight_layout();fig.savefig(out/'model_comparison.png',dpi=180);plt.close(fig)
    reference=next((x for x in runs if x[0]=='seed0/fusion'),runs[0]);d=pd.read_csv(reference[1],dtype={'patient_id':str})
    fig,axs=plt.subplots(1,3,figsize=(15,4.4));y,p=d.tsb,d.pred;e=p-y
    axs[0].scatter(y,p,s=12,alpha=.5,color='#247c8d');axs[0].plot([0,27],[0,27],'k--',lw=1)
    axs[0].set(xlabel='Measured TSB (mg/dL)',ylabel='Predicted TSB (mg/dL)',title='Out-of-fold reference predictions')
    axs[1].scatter((y+p)/2,e,s=12,alpha=.5,color='#247c8d')
    for a in [e.mean(),e.mean()-1.96*e.std(),e.mean()+1.96*e.std()]:axs[1].axhline(a,color='#b25143',ls='--')
    axs[1].set(xlabel='Mean of measured and predicted TSB',ylabel='Prediction minus measured TSB',title='Descriptive Bland–Altman agreement')
    order=np.argsort(y);pick=order[::max(1,len(order)//60)];lo=d.lower95.iloc[pick];hi=d.upper95.iloc[pick]
    axs[2].vlines(y.iloc[pick],lo,hi,color='#247c8d',alpha=.4);axs[2].scatter(y.iloc[pick],p.iloc[pick],s=10)
    axs[2].plot([0,27],[0,27],'k--',lw=1);axs[2].set(xlabel='Measured TSB',ylabel='Prediction and nominal 95% interval',title='Systematically sampled patients')
    fig.tight_layout();fig.savefig(out/'reference_diagnostics.png',dpi=180);plt.close(fig)
    # Paired patient bootstrap versus the saved original seed-0 v3 predictions.
    original=root.parent/'reports/runs/v3_s0/oof.csv';comparison=None
    if original.exists():
        legacy=pd.read_csv(original,dtype={'patient_id':str}).groupby('patient_id').agg(old=('pred','mean'),old_y=('tsb','first')).reset_index()
        paired=d.merge(legacy,on='patient_id',validate='one_to_one');assert len(paired)==len(d)
        assert np.allclose(paired.tsb,paired.old_y,atol=1e-5)
        errors=np.abs(paired.pred-paired.tsb)-np.abs(paired.old-paired.tsb);rng=np.random.default_rng(871)
        values=[float(errors.to_numpy()[rng.integers(0,len(errors),len(errors))].mean()) for _ in range(5000)]
        comparison=dict(new_minus_original_mae=float(errors.mean()),bootstrap95=np.quantile(values,[.025,.975]).tolist(),
            note='Paired patients; seed-0 outer folds aligned. Different model training/calibration protocols. Conditional OOF comparison, not independent external confirmation.')
        (out/'paired_vs_original.json').write_text(json.dumps(comparison,indent=2))
    # All result links are relative so the folder remains portable.
    table_html=table.drop(columns='variant').to_html(index=False,float_format=lambda x:f'{x:.3f}',border=0)
    summary_html=summary.round(3).to_html(border=0)
    audit=json.loads((root/'features/audit.json').read_text())
    comparison_text='' if comparison is None else f"<p>Reference model minus original v3 seed-0 MAE: <strong>{comparison['new_minus_original_mae']:.3f} mg/dL</strong>; paired patient-bootstrap interval {comparison['bootstrap95'][0]:.3f} to {comparison['bootstrap95'][1]:.3f}. Negative values favour the new reference. This is an internal comparison with differing training protocols.</p>"
    content=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Neonatal jaundice research results</title>
<style>body{{font:16px/1.6 system-ui;color:#20313b;max-width:1180px;margin:36px auto;padding:0 24px;background:#fafcfc}}h1{{font-size:36px;line-height:1.2}}h2{{margin-top:36px}}table{{border-collapse:collapse;font-size:13px;width:100%;background:white}}td,th{{padding:8px;border:1px solid #dce4e7;text-align:right}}th{{background:#eaf0f2}}td:first-child,th:first-child{{text-align:left}}.scroll{{overflow:auto}}img{{max-width:100%;height:auto}}a{{color:#176479}}.lead{{font-size:19px}}code{{background:#eef2f3;padding:2px 5px}}</style>
<h1>Neonatal jaundice research results</h1><p class="lead">A reproducible internal evaluation of multimodal bilirubin estimation, with patient-independent model selection, separate calibration, and explainability.</p>
<p class="lead">{headline}</p><p><strong>Research prototype; no external validation or clinical-use claim.</strong> Improvements must be read together with high-bilirubin error, interval width, and missed cases. An ambitious architecture does not guarantee better results.</p>
<h2>Data and verification</h2><p>Public NeoJaundice: {audit['source_patients']} infants / {audit['source_rows']} photos before deduplication; {audit['patients']} infants / {audit['rows']} photos after removing {audit['dropped_photos']} photos. {audit['quality_failures']} photographs failed acquisition-quality heuristics and remain in the primary evaluation. Treatment is excluded because it encodes the target threshold.</p>
<p>Each outer test fold is separate from model fitting, inner tuning, and calibration. The repeated baseline experiments use three patient partitions; the same infant is not counted as three independent participants. Full predictions, fold membership and model choices are saved alongside each run.</p>
<h2>Repeated model results</h2><p>Means and standard deviations across the three runs. These standard deviations are not confidence intervals.</p><div class="scroll">{summary_html}</div><img src="model_comparison.png" alt="Comparison of patient mean absolute error across baseline models">
{comparison_text}
<h2>Screening trade-offs</h2><p>All values below are percentages, averaged across three partitions. Sensitivity is not overall accuracy. The referral endpoint is measured TSB &gt;15 mg/dL. Positive predictive value is shown as precision; referral fraction measures how many infants trigger the research rule.</p><div class="scroll">{screen_html}</div><h2>Complete experiment table</h2><p>Only completed five-fold runs appear below. No failed or incomplete run is presented as a complete result. All new endpoint definitions are shared: TSB in mg/dL; referral benchmark TSB &gt;15; nominal interval coverage 95%.</p><details><summary>Show every completed run</summary><div class="scroll">{table_html}</div></details>
<h2>Reference model diagnostics</h2><p>The plots use the predeclared colour-plus-clinical reference, seed 0. Bland–Altman limits describe agreement; the interval panel instead uses separately calibrated split-conformal intervals.</p><img src="reference_diagnostics.png" alt="Held-out regression, agreement, and interval diagnostics">
<h2>Explainable AI</h2><p>Held-out grouped permutation measures predictive reliance. Retrained clinical-only and image-only baselines measure modality value. Local Lab perturbations test synthetic colour sensitivity. These methods do not prove causality or bilirubin-specific physiology.</p>
<p><a href="../xai_fusion/permutation_importance.png">Reference permutation plot</a> · <a href="../xai_boosted/permutation_importance.png">Boosting permutation plot</a> · <a href="../xai_example/local_colour_sensitivity.png">Local colour sensitivity</a> · <a href="../xai_cnn/gradcam.png">CNN Grad-CAM</a> · <a href="../xai_cnn/integrated_gradients.png">CNN integrated gradients</a></p>
<h2>How to interpret the evidence</h2><ul><li>High TSB underestimation and missed cases remain essential limitations.</li><li>A calibration target of 95% sensitivity is not a guarantee; use observed sensitivity and its interval.</li><li>Split-conformal coverage assumes exchangeability and is marginal, not patient-specific certainty.</li><li>Bootstrap intervals condition on saved OOF predictions; they do not capture every component of retraining uncertainty.</li><li>Models selected after comparing all these rows need independent confirmation. Development on the same public dataset is exploratory.</li><li>No skin-tone fairness or camera-generalization claim is established by these data.</li></ul>
<h2>Reproducibility</h2><p><a href="all_results.csv">All results CSV</a> · <a href="repeated_partition_summary.csv">Repeated results CSV</a> · <a href="../verification.json">Split and metric verification</a> · <a href="../../docs/RESEARCH_PROTOCOL.md">Research protocol</a> · <a href="../../docs/CHANGES.md">Code changes</a> · <a href="../../docs/SRS_ALIGNMENT.md">SRS alignment</a></p></html>'''
    (out/'index.html').write_text(content)
    print('Report generated',len(runs),'completed runs',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',default='results');p.add_argument('--out',default='results/report');a=p.parse_args();generate(a.results,a.out)
