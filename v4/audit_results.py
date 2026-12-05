"""Verify saved patient manifests and prediction alignment without retraining."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from .protocol import assert_disjoint,metrics

def audit(root):
    checks=[]
    for path in sorted(Path(root).rglob('oof.csv')):
        if path.parent.name.startswith('fold'):continue
        if 'features' in path.parts:continue
        df=pd.read_csv(path,dtype={'patient_id':str})
        if 'lower95' not in df:continue
        assert df.patient_id.is_unique and len(df)==743,(path,'patient count')
        assert np.isfinite(df[['tsb','pred','lower95','upper95']].to_numpy()).all()
        assert (df.lower95<=df.upper95).all()
        for k,part in df.groupby('fold'):
            m=json.loads((path.parent/f'fold{k}'/'split.json').read_text())
            assert_disjoint(m['train'],m['validation'],m['calibration'],m['test'])
            assert set(part.patient_id)==set(m['test'])
        m=metrics(df.tsb,df.pred,df.lower95,df.upper95,df.refer)
        reported=json.loads((path.parent/'metrics.json').read_text())
        for key in ['mae','rmse','r2','coverage95','sensitivity','specificity']:
            assert abs(m[key]-reported[key])<1e-6,(path,key)
        checks.append(dict(run=str(path.parent),patients=len(df),split_disjoint=True,metrics_recomputed=True,numeric_tolerance=1e-6,max_metric_roundtrip_error=max(abs(m[k]-reported[k]) for k in ['mae','rmse','r2','coverage95','sensitivity','specificity'])))
    if not checks:raise ValueError('No complete new runs found')
    return checks
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    checks=audit(a.results);Path(a.out).write_text(json.dumps(checks,indent=2));print(len(checks),'complete runs verified')
