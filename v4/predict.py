"""Research inference from photographs. No clinical diagnosis or rule-out claims."""
import argparse,json
from pathlib import Path
import cv2,numpy as np,pandas as pd,joblib
from .imaging import preprocess,colour_features,lab_shift
from .features import aggregate


def inputs(photos,ga,age,weight,sex,allow_quality_failure=False):
    if not (20<=ga<=45 and 0<=age<=60 and 300<=weight<=8000 and sex in ['M','F']):
        raise ValueError('Invalid metadata: GA weeks, postnatal age days, weight grams, sex M/F')
    if not 1<=len(photos)<=3:raise ValueError('Supply 1 to 3 card photographs in capture order')
    rgb=[];quality=[];meta=[];features=[]
    for i,path in enumerate(photos):
        im,q=preprocess(cv2.imread(str(path)));rgb.append(im);quality.append(q)
        name=f'new-{i+1}.jpg'
        meta.append(dict(patient_id='new',image_idx=name,gender=sex,gestational_age=ga,
            weight=weight,**{'age(day)':age,'blood(mg/dL)':np.nan}))
        features.append(dict(patient_id='new',image_idx=name,quality_ok=int(q['accepted']),**colour_features(im)))
    if not all(q['accepted'] for q in quality) and not allow_quality_failure:
        raise ValueError('Acquisition quality check failed. Re-capture with the reference card; prediction withheld.')
    return rgb,quality,pd.DataFrame(meta),pd.DataFrame(features)


def embedding(rgb):
    import torch
    from .backbone import efficientnet
    torch.set_num_threads(2);net=efficientnet().eval();net.classifier=torch.nn.Identity()
    x=torch.from_numpy(np.stack([cv2.resize(im,(160,160),interpolation=cv2.INTER_AREA) for im in rgb])).permute(0,3,1,2).float()/255
    mean=torch.tensor([.485,.456,.406])[None,:,None,None];sd=torch.tensor([.229,.224,.225])[None,:,None,None]
    with torch.no_grad():return net((x-mean)/sd).numpy()


def predict(model_path,photos,ga,age,weight,sex,allow_quality_failure=False):
    if (Path(model_path)/'ensemble.json').exists():
        from .ensemble import predict as ensemble_predict
        return ensemble_predict(model_path,photos,ga,age,weight,sex,allow_quality_failure)
    if Path(model_path).is_dir():
        from .predict_cnn import predict as cnn_predict
        return cnn_predict(model_path,photos,ga,age,weight,sex,allow_quality_failure)
    from .runtime import prepare_native_runtime
    prepare_native_runtime()
    artifact=joblib.load(model_path) # Load only artifacts from trusted sources.
    rgb,quality,meta,photo=inputs(photos,ga,age,weight,sex,allow_quality_failure)
    emb=embedding(rgb) if any(c.startswith('deep_') for c in artifact['columns']) else None
    frame=aggregate(photo,meta,emb);X=frame[artifact['columns']].to_numpy(float)
    p=float(artifact['model'].predict(X)[0]);radius=artifact['radius'];threshold=artifact['threshold']
    failed=not all(q['accepted'] for q in quality)
    result=dict(estimated_tsb_mg_dl=p,experimental_tsb_band=('<12' if p<12 else '12–15' if p<=15 else '>15')+' mg/dL; not a clinical risk category',split_conformal95=[max(0,p-radius),p+radius],
        exceeds_research_referral_threshold=None if threshold is None else bool(p>=threshold),
        referral_threshold=threshold,benchmark_target='TSB >15 mg/dL, not an age-specific treatment threshold',
        quality=quality,quality_failed=failed,model_variant=artifact['variant'],model_fold=artifact['fold'],
        statement='Research prototype. Below-threshold predictions do not rule out hyperbilirubinemia. No treatment recommendation.',
        interval_limitation='Marginal split-conformal coverage assumes exchangeability with calibration patients; not guaranteed for an individual or a new population.')
    if failed:
        result['split_conformal95']=None
        result['exceeds_research_referral_threshold']=None
        result['statement']='Exploratory override on failed image quality. No validated interval or screening interpretation.'
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--photos',nargs='+',required=True)
    p.add_argument('--ga',type=float,required=True);p.add_argument('--age',type=float,required=True);p.add_argument('--weight',type=float,required=True)
    p.add_argument('--sex',choices=['M','F'],required=True);p.add_argument('--allow-quality-failure',action='store_true');p.add_argument('--out')
    a=p.parse_args();r=predict(a.model,a.photos,a.ga,a.age,a.weight,a.sex,a.allow_quality_failure)
    text=json.dumps(r,indent=2)
    if a.out:Path(a.out).write_text(text)
    print(text)
