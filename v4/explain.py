"""Held-out permutation explanations and local colour sensitivity.

Permutation is associational; Lab shifts are synthetic model probes, not changes
in actual bilirubin. No explanation establishes clinical causation.
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.metrics import mean_absolute_error
from .features import load_features,aggregate
from .imaging import colour_features,lab_shift
from .predict import inputs,embedding
from .runtime import prepare_native_runtime
prepare_native_runtime()


def global_explain(features,run,out,repeats=10):
    frame,_=load_features(features);run=Path(run);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for folder in sorted(run.glob('fold*')):
        a=joblib.load(folder/'model.joblib');test=set(a['split']['test'])
        f=frame[frame.patient_id.isin(test)];cols=a['columns'];X=f[cols].to_numpy(float);y=f.tsb.to_numpy()
        model=a['model'];base=mean_absolute_error(y,model.predict(X));groups={}
        for clinical in ['age_days','gestational_age','weight','male']:
            if clinical in cols:groups[clinical]=[cols.index(clinical)]
        for channel in ['R','G','B','L','a','b','hue_sin','hue_cos','S','V','Cr','Cb','r_chroma','g_chroma','blue_green','yellow_index']:
            ix=[i for i,c in enumerate(cols) if c.startswith('mean_'+channel+'_') or c.startswith('spread_'+channel+'_') or any(c.startswith(f'view{v}_'+channel+'_') for v in [1,2,3])]
            if ix:groups[channel]=ix
        deep=[i for i,c in enumerate(cols) if c.startswith('deep_')]
        if deep:groups['CNN_embedding']=deep
        rng=np.random.default_rng(500+a['fold'])
        for name,indices in groups.items():
            for repeat in range(repeats):
                xp=X.copy();order=rng.permutation(len(xp));xp[:,indices]=xp[order][:,indices]
                rows.append(dict(fold=a['fold'],feature_group=name,repeat=repeat,delta_mae=float(mean_absolute_error(y,model.predict(xp))-base)))
    data=pd.DataFrame(rows);data.to_csv(out/'heldout_permutation.csv',index=False)
    summary=data.groupby('feature_group').delta_mae.agg(['mean','std']).sort_values('mean',ascending=False)
    summary.to_csv(out/'heldout_permutation_summary.csv')
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    top=summary.head(12).iloc[::-1]
    fig,ax=plt.subplots(figsize=(8,5));ax.barh(top.index,top['mean'],color='#23788c')
    ax.set(xlabel='Increase in held-out MAE after permutation (mg/dL)',title='Model reliance on feature groups')
    fig.tight_layout();fig.savefig(out/'permutation_importance.png',dpi=170);plt.close(fig)
    (out/'interpretation.json').write_text(json.dumps(dict(
        method='Each fold model explains only its outer test patients; entire colour-channel feature groups permuted together.',
        limitations=['Correlated features can hide importance.','Standard deviations summarize folds and permutations, not confidence intervals.',
                    'Importance is predictive association, not a causal clinical effect.']),indent=2))


def local_explain(model_path,photos,ga,age,weight,sex,out):
    a=joblib.load(model_path);rgb,quality,meta,photo=inputs(photos,ga,age,weight,sex,allow_quality_failure=True)
    is_deep=any(c.startswith('deep_') for c in a['columns'])
    def estimate(images):
        rows=[]
        for i,im in enumerate(images):
            rows.append(dict(patient_id='new',image_idx=f'new-{i+1}.jpg',quality_ok=int(quality[i]['accepted']),**colour_features(im)))
        table=aggregate(pd.DataFrame(rows),meta,embedding(images) if is_deep else None)
        return float(a['model'].predict(table[a['columns']].to_numpy(float))[0])
    rows=[]
    for channel,name in [(0,'L*'),(1,'a*'),(2,'b*')]:
        baseline=estimate([lab_shift(im,channel,0) for im in rgb])
        for delta in [-10,-5,0,5,10]:
            pred=estimate([lab_shift(im,channel,delta) for im in rgb])
            rows.append(dict(channel=name,delta=delta,prediction=pred,change=pred-baseline))
    out=Path(out);out.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(out/'local_lab_sensitivity.csv',index=False)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    for name,g in pd.DataFrame(rows).groupby('channel'):ax.plot(g.delta,g.change,'o-',label=name)
    ax.axhline(0,color='gray',lw=.7);ax.legend();ax.set(xlabel='Synthetic shift in CIE Lab units',ylabel='Prediction change (mg/dL)',title='Local colour sensitivity, not a causal explanation')
    fig.tight_layout();fig.savefig(out/'local_colour_sensitivity.png',dpi=170);plt.close(fig)
    (out/'local_context.json').write_text(json.dumps(dict(model=str(model_path),quality=quality,baseline=estimate(rgb),
        interpretation='Synthetic, potentially out-of-distribution colour perturbations. Does not establish bilirubin-specific physiology.'),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True)
    g=sub.add_parser('global');g.add_argument('--features',required=True);g.add_argument('--run',required=True);g.add_argument('--out',required=True)
    l=sub.add_parser('local');l.add_argument('--model',required=True);l.add_argument('--photos',nargs='+',required=True);l.add_argument('--ga',type=float,required=True)
    l.add_argument('--age',type=float,required=True);l.add_argument('--weight',type=float,required=True);l.add_argument('--sex',choices=['M','F'],required=True);l.add_argument('--out',required=True)
    a=p.parse_args()
    if a.mode=='global':global_explain(a.features,a.run,a.out)
    else:local_explain(a.model,a.photos,a.ga,a.age,a.weight,a.sex,a.out)
