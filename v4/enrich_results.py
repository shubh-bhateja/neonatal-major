"""Add consistently defined classification metrics and subgroup evidence to completed OOF runs."""
import argparse,json
from pathlib import Path
import pandas as pd
from .protocol import metrics
from .features import load_features

def enrich(root):
    root=Path(root);frame,_=load_features(root/'features');records=[]
    for p in root.rglob('oof.csv'):
        if p.parent.name.startswith('fold'):continue
        dest=p.parent/'metrics.json'
        if not dest.exists():continue
        o=pd.read_csv(p,dtype={'patient_id':str})
        if 'lower95' not in o:continue
        m=json.loads(dest.read_text());recomputed=metrics(o.tsb,o.pred,o.lower95,o.upper95,o.refer)
        for k in ['mae','rmse','r2','sensitivity','specificity','coverage95']:
            assert abs(recomputed[k]-m[k])<1e-6,(str(p),k)
        # Existing scalar results are preserved; new definitions are added from saved predictions.
        m.update({k:v for k,v in recomputed.items() if k not in m})
        joined=o.merge(frame[['patient_id','age_days','gestational_age','male']],on='patient_id',validate='one_to_one')
        groups={'tsb_gt18':joined.tsb>18,'tsb_le5':joined.tsb<=5,'tsb_5to15':(joined.tsb>5)&(joined.tsb<=15),
                'tsb_gt15':joined.tsb>15,'ga_lt35':joined.gestational_age<35,'ga_ge35':joined.gestational_age>=35,
                'age_le2days':joined.age_days<=2,'age_gt2days':joined.age_days>2,'female':joined.male==0,'male':joined.male==1,
                'quality_accepted':joined.quality_ok==1,'quality_failed':joined.quality_ok==0,
                'three_photos':joined.n_photos==3,'fewer_photos':joined.n_photos<3}
        m['subgroups']={}
        for name,mask in groups.items():
            g=joined[mask]
            if len(g)>=2:m['subgroups'][name]=metrics(g.tsb,g.pred,g.lower95,g.upper95,g.refer)
        dest.write_text(json.dumps(m,indent=2))
        combined=p.parent.parent/'summary.json'
        if combined.exists():
            all_metrics=json.loads(combined.read_text())
            if p.parent.name in all_metrics:
                all_metrics[p.parent.name]=m;combined.write_text(json.dumps(all_metrics,indent=2))
        for fold,g in o.groupby('fold'):
            (p.parent/f'fold{fold}/metrics.json').write_text(json.dumps(metrics(g.tsb,g.pred,g.lower95,g.upper95,g.refer),indent=2))
        records.append(dict(run=str(p.parent.relative_to(root)),**{k:m[k] for k in ['sensitivity','specificity','precision','negative_predictive_value','referral_accuracy','referral_f1','experimental_band_accuracy','experimental_band_macro_f1','missed']}))
    pd.DataFrame(records).to_csv(root/'screening_metrics.csv',index=False)
    print('Enriched',len(records),'completed runs',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',default='results');a=p.parse_args();enrich(a.results)
