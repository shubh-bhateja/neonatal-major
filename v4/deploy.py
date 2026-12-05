"""Fit the predeclared colour-plus-clinical reference demo with separate calibration.

This is a research artifact. CV aggregate metrics describe the training procedure,
not a separately verified external performance of this final model.
"""
import argparse,json
from pathlib import Path
import numpy as np,joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.base import clone
from threadpoolctl import threadpool_limits
from .features import load_features,columns
from .models import candidates,fit
from .protocol import assert_disjoint,conformal_radius,referral_threshold


def deploy(features,out):
    frame,_=load_features(features);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ids=frame.patient_id.to_numpy();proper,cal=train_test_split(np.arange(len(frame)),test_size=.2,random_state=91021)
    tr,va=train_test_split(proper,test_size=.2,random_state=91022);assert_disjoint(ids[tr],ids[va],ids[cal])
    cols=columns(frame,'fusion');X=frame[cols].to_numpy(float);y=frame.tsb.to_numpy()
    options=candidates('fusion',91023);scores={}
    for name,model in options.items():fit(model,X[tr],y[tr]);scores[name]=float(mean_absolute_error(y[va],model.predict(X[va])))
    selected=min(scores,key=scores.get);model=clone(options[selected]);fit(model,X[proper],y[proper]);pc=model.predict(X[cal])
    manifest={k:ids[ix].tolist() for k,ix in [('train',tr),('validation',va),('calibration',cal)]}
    artifact=dict(model=model,columns=cols,radius=conformal_radius(y[cal],pc),threshold=referral_threshold(y[cal],pc),
        variant='fusion_reference',fold='final_reference',seed=91021,split=manifest,level=15.,selected_candidate=selected,
        preprocessing='card-v4.1',calibration_positive_count=int((y[cal]>15).sum()))
    joblib.dump(artifact,out/'model.joblib',compress=3)
    (out/'manifest.json').write_text(json.dumps({k:v for k,v in artifact.items() if k!='model'},indent=2))
    (out/'selection.json').write_text(json.dumps(scores,indent=2))
    print('Reference artifact saved',selected,'calibration n',len(cal),'radius',artifact['radius'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--features',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    with threadpool_limits(limits=2):deploy(a.features,a.out)
