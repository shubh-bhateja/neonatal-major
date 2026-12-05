"""Fixed 50:50 CNN/boosting average, calibrated separately within each outer fold.

The mixing weight is fixed, not optimized against test or calibration outcomes.
This is an exploratory variant and must not be represented as external validation.
"""
import argparse,json,io,os
from pathlib import Path
import numpy as np,pandas as pd,torch,joblib
from .features import load_features
from .finetune import PatientNet,prediction
from .protocol import metrics,bootstrap,conformal_radius,referral_threshold
from .runtime import prepare_native_runtime


def run(features,cnn,tabular,out):
    prepare_native_runtime();torch.set_num_threads(2)
    features,cnn,tabular,out=map(Path,[features,cnn,tabular,out]);out.mkdir(parents=True,exist_ok=True)
    frame,meta=load_features(features);ids=frame.patient_id.to_numpy();y=frame.tsb.to_numpy()
    maps=np.load(features/'last_maps.npy',mmap_mode='r');views=np.full((len(frame),3),-1,dtype=int)
    for j,pid in enumerate(ids):
        ix=np.where(meta.patient_id.to_numpy()==pid)[0];views[j,:len(ix)]=ix
    neural_oof=pd.read_csv(cnn/'oof.csv',dtype={'patient_id':str}).set_index('patient_id')
    tab_oof=pd.read_csv(tabular/'oof.csv',dtype={'patient_id':str}).set_index('patient_id')
    rows=[]
    for k in range(5):
        source=cnn/f'fold{k}';manifest=json.loads((source/'split.json').read_text())
        artifact=joblib.load(tabular/f'fold{k}/model.joblib')
        if manifest!=artifact['split']:raise ValueError('Ensemble components must share all patient partitions')
        cfg=json.loads((source/'config.json').read_text())
        cal=np.where(np.isin(ids,manifest['calibration']))[0];te=np.where(np.isin(ids,manifest['test']))[0]
        net=PatientNet(cfg['colour_dim'],cfg['attention'],pretrained=False,tail_start=cfg.get('tail_start',6))
        net.load_state_dict(torch.load(io.BytesIO((source/'model.pt').read_bytes()),map_location='cpu',weights_only=True));net.eval()
        sc=joblib.load(source/'scaler.joblib');X=sc.transform(frame[cfg['columns']].to_numpy(float)).astype('float32')
        pcn=prediction(net,cal,views,maps,X,cfg['ym'],cfg['ys'])
        pct=artifact['model'].predict(frame[artifact['columns']].to_numpy(float)[cal])
        pc=.5*pcn+.5*pct
        pt=.5*neural_oof.loc[ids[te],'pred'].to_numpy()+.5*tab_oof.loc[ids[te],'pred'].to_numpy()
        radius=conformal_radius(y[cal],pc);threshold=referral_threshold(y[cal],pc)
        lo=np.maximum(0,pt-radius);hi=pt+radius;refer=pt>=threshold if threshold is not None else np.ones(len(te),bool)
        folder=out/f'fold{k}';folder.mkdir(exist_ok=True)
        (folder/'split.json').write_text(json.dumps(manifest,indent=2))
        (folder/'metrics.json').write_text(json.dumps(metrics(y[te],pt,lo,hi,refer),indent=2))
        (folder/'ensemble.json').write_text(json.dumps(dict(weight=.5,radius=radius,threshold=threshold,fold=k,
            cnn=os.path.relpath(source,folder),tabular=os.path.relpath(tabular/f'fold{k}/model.joblib',folder)),indent=2))
        for j,i in enumerate(te):rows.append(dict(patient_id=ids[i],fold=k,tsb=y[i],pred=pt[j],lower95=lo[j],upper95=hi[j],refer=int(refer[j]),quality_ok=int(frame.quality_ok.iloc[i]),n_photos=int(frame.n_photos.iloc[i])))
    oof=pd.DataFrame(rows).sort_values('patient_id');oof.to_csv(out/'oof.csv',index=False,float_format='%.17g')
    m=metrics(oof.tsb,oof.pred,oof.lower95,oof.upper95,oof.refer);m['bootstrap95']=bootstrap(oof.tsb,oof.pred)
    (out/'metrics.json').write_text(json.dumps(m,indent=2))
    (out/'protocol.json').write_text(json.dumps(dict(weight=.5,weight_fitted=False,cnn=str(cnn),tabular=str(tabular),calibration='disjoint calibration patients; fixed blend'),indent=2))
    print('COMPLETE',json.dumps(m),flush=True)


def predict(model_dir,photos,ga,age,weight,sex,allow_quality_failure=False):
    from .predict import predict as component_predict
    folder=Path(model_dir);cfg=json.loads((folder/'ensemble.json').read_text())
    a=component_predict(folder/cfg['cnn'],photos,ga,age,weight,sex,allow_quality_failure)
    b=component_predict(folder/cfg['tabular'],photos,ga,age,weight,sex,allow_quality_failure)
    p=cfg['weight']*a['estimated_tsb_mg_dl']+(1-cfg['weight'])*b['estimated_tsb_mg_dl'];failed=a['quality_failed'] or b['quality_failed']
    return dict(a,estimated_tsb_mg_dl=p,experimental_tsb_band=('<12' if p<12 else '12–15' if p<=15 else '>15')+' mg/dL; not a clinical risk category',split_conformal95=None if failed else [max(0,p-cfg['radius']),p+cfg['radius']],
        exceeds_research_referral_threshold=None if failed or cfg['threshold'] is None else bool(p>=cfg['threshold']),
        referral_threshold=cfg['threshold'],model_variant='fixed_cnn_boosting_ensemble',
        component_predictions=dict(cnn=a['estimated_tsb_mg_dl'],boosting=b['estimated_tsb_mg_dl']))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--features',required=True);p.add_argument('--cnn',required=True);p.add_argument('--tabular',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    run(a.features,a.cnn,a.tabular,a.out)
