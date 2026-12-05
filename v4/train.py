"""Nested patient-independent model selection + separate split calibration.

Outer test never influences fitting, model choice, LDS density or calibration.
Each infant is one statistical unit. All candidates and failures are retained.
"""
import argparse,json,time,hashlib,platform
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.model_selection import GroupKFold,train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.base import clone
from threadpoolctl import threadpool_limits
from .features import load_features,columns
from .models import candidates,fit
from .protocol import lds_weights,conformal_radius,referral_threshold,metrics,bootstrap,assert_disjoint


def partitions(frame,meta,seed,folds=5):
    splitter=GroupKFold(folds) if seed==0 else GroupKFold(folds,shuffle=True,random_state=seed)
    ids=frame.patient_id.to_numpy()
    for k,(a,b) in enumerate(splitter.split(meta,groups=meta.patient_id)):
        outer=np.where(np.isin(ids,meta.patient_id.iloc[a].unique()))[0]
        test=np.where(np.isin(ids,meta.patient_id.iloc[b].unique()))[0]
        proper,cal=train_test_split(outer,test_size=.2,random_state=1000+seed*10+k)
        train,val=train_test_split(proper,test_size=.2,random_state=2000+seed*10+k)
        assert_disjoint(ids[train],ids[val],ids[cal],ids[test])
        yield k,train,val,proper,cal,test


def permutation_groups(cols):
    result={}
    for c in ['gestational_age','age_days','weight','male']:
        if c in cols: result[c]=[cols.index(c)]
    for prefix,label in [('deep_','deep_image_features'),('mean_','mean_colour'),('spread_','photo_variation'),('view','capture_slots')]:
        ix=[i for i,c in enumerate(cols) if c.startswith(prefix)]
        if ix:result[label]=ix
    return result


def run(features,out,seed,modes):
    frame,meta=load_features(features);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/'patients.csv',index=False)
    config=dict(seed=seed,folds=5,modes=modes,calibration_fraction=.2,tuning_fraction_of_proper=.2,
        alpha=.05,referral_level=15.,target_sensitivity=.95,
        protocol='Outer grouped CV; inner tuning split; refit proper train; untouched calibration; untouched outer test',
        primary_endpoint='patient MAE in mg/dL',secondary=['RMSE','R2','high TSB error','coverage','referral sensitivity/specificity'],
        note='Exploratory internal validation; external validity and clinical safety not established',
        python=platform.python_version(),platform=platform.platform(),
        feature_file_sha256=hashlib.sha256((Path(features)/'photo_features.csv').read_bytes()).hexdigest())
    (out/'protocol.json').write_text(json.dumps(config,indent=2))
    ids=frame.patient_id.to_numpy();y=frame.tsb.to_numpy(); all_summary={}
    for mode_label in modes:
        weighted=mode_label.endswith('_lds');mode=mode_label.removesuffix('_lds')
        cols=columns(frame,mode);X=frame[cols].to_numpy(float)
        mode_out=out/mode_label;mode_out.mkdir(exist_ok=True)
        predictions=[];tuning=[];importance=[]; t=time.time()
        for k,tr,va,proper,cal,te in partitions(frame,meta,seed):
            folder=mode_out/f'fold{k}';folder.mkdir(exist_ok=True)
            manifest={name:ids[ix].tolist() for name,ix in [('train',tr),('validation',va),('calibration',cal),('test',te)]}
            (folder/'split.json').write_text(json.dumps(manifest,indent=2))
            options=candidates(mode,seed*10+k);scores={}
            for name,model in options.items():
                fit(model,X[tr],y[tr],lds_weights(y[tr]) if weighted else None)
                scores[name]=float(mean_absolute_error(y[va],model.predict(X[va])))
            best=min(scores,key=scores.get)
            model=clone(options[best]);fit(model,X[proper],y[proper],lds_weights(y[proper]) if weighted else None)
            pc,pt=model.predict(X[cal]),model.predict(X[te])
            radius=conformal_radius(y[cal],pc)
            threshold=referral_threshold(y[cal],pc)
            # With no calibration positives, a conservative refer-all fallback is explicitly recorded.
            ref=np.ones(len(te),bool) if threshold is None else pt>=threshold
            lo=np.maximum(0,pt-radius);hi=pt+radius
            artifact=dict(model=model,columns=cols,radius=radius,threshold=threshold,level=15.,
                seed=seed,fold=k,variant=mode_label,selected_candidate=best,split=manifest,
                preprocessing='card-v4.1',calibration_positive_count=int((y[cal]>15).sum()))
            joblib.dump(artifact,folder/'model.joblib',compress=3)
            fold_metrics=metrics(y[te],pt,lo,hi,ref)
            (folder/'metrics.json').write_text(json.dumps(fold_metrics,indent=2))
            tuning.append(dict(fold=k,candidate_mae=scores,selected=best,radius95=radius,
                referral_threshold=threshold,n_calibration=len(cal),n_calibration_positive=int((y[cal]>15).sum())))
            for j,idx in enumerate(te):
                predictions.append(dict(patient_id=ids[idx],fold=k,tsb=y[idx],pred=pt[j],lower95=lo[j],upper95=hi[j],
                    refer=int(ref[j]),quality_ok=int(frame.quality_ok.iloc[idx]),n_photos=int(frame.n_photos.iloc[idx])))
            baseline=mean_absolute_error(y[te],pt);rng=np.random.default_rng(seed*100+k)
            for label,indices in permutation_groups(cols).items():
                for repeat in range(5):
                    xp=X[te].copy();perm=rng.permutation(len(te));xp[:,indices]=xp[perm][:,indices]
                    importance.append(dict(fold=k,feature_group=label,repeat=repeat,
                        mae_increase=float(mean_absolute_error(y[te],model.predict(xp))-baseline)))
            print(f'{mode_label} seed={seed} fold={k} chosen={best} MAE={fold_metrics["mae"]:.3f} R2={fold_metrics["r2"]:.3f} elapsed={time.time()-t:.0f}s',flush=True)
        oof=pd.DataFrame(predictions).sort_values('patient_id').reset_index(drop=True)
        assert len(oof)==len(frame) and oof.patient_id.is_unique
        oof.to_csv(mode_out/'oof.csv',index=False,float_format='%.17g')
        (mode_out/'tuning.json').write_text(json.dumps(tuning,indent=2))
        pd.DataFrame(importance).to_csv(mode_out/'permutation_importance.csv',index=False)
        summary=metrics(oof.tsb,oof.pred,oof.lower95,oof.upper95,oof.refer)
        summary['bootstrap95']=bootstrap(oof.tsb,oof.pred)
        summary['seconds']=time.time()-t
        subgroup={}
        joined=oof.merge(frame[['patient_id','age_days','gestational_age','male']],on='patient_id',validate='one_to_one')
        filters={'tsb_le5':joined.tsb<=5,'tsb_5to15':(joined.tsb>5)&(joined.tsb<=15),
            'tsb_gt15':joined.tsb>15,'ga_lt35':joined.gestational_age<35,'ga_ge35':joined.gestational_age>=35,
            'age_le2days':joined.age_days<=2,'age_gt2days':joined.age_days>2,
            'female':joined.male==0,'male':joined.male==1,'quality_accepted':joined.quality_ok==1,'quality_failed':joined.quality_ok==0}
        for label,mask in filters.items():
            g=joined[mask]
            if len(g)>=2:subgroup[label]=metrics(g.tsb,g.pred,g.lower95,g.upper95,g.refer)
        summary['subgroups']=subgroup
        (mode_out/'metrics.json').write_text(json.dumps(summary,indent=2))
        all_summary[mode_label]=summary
        (out/'summary.json').write_text(json.dumps(all_summary,indent=2))
        print('COMPLETE',mode_label,json.dumps({k:summary[k] for k in ['mae','r2','coverage95','sensitivity','specificity']}),flush=True)
    return all_summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--features',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--modes',nargs='+',default=['age','clinical','colour','fusion','multiview','multiview_lds'])
    a=p.parse_args()
    with threadpool_limits(limits=2):run(a.features,a.out,a.seed,a.modes)
