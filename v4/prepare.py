"""Audit images, remove exact duplicates, create versioned features and crops."""
import argparse,hashlib,json,zipfile,io
from pathlib import Path
from collections import defaultdict
import cv2,numpy as np,pandas as pd
from .imaging import preprocess,colour_features,PREPROCESS_VERSION


def prepare(data,out):
    data,out=Path(data),Path(out); out.mkdir(parents=True,exist_ok=True)
    if any((out/n).exists() for n in ['embeddings.npy','early_maps.npy','last_maps.npy']):
        raise ValueError('Use a fresh output directory: existing neural caches must not be mixed with regenerated preprocessing')
    archive=zipfile.ZipFile(data) if data.suffix=='.zip' else None
    def read(name):
        return archive.read('NeoJaundice/'+name) if archive else (data/name).read_bytes()
    csv_bytes=read('chd_jaundice_published_2.csv')
    df=pd.read_csv(io.BytesIO(csv_bytes),dtype={'patient_id':str})
    required=['patient_id','image_idx','gender','gestational_age','age(day)','weight','blood(mg/dL)']
    if not set(required)<=set(df): raise ValueError('Missing dataset columns')
    if df.image_idx.duplicated().any(): raise ValueError('Repeated image names')
    if df.groupby('patient_id')['blood(mg/dL)'].nunique().max()!=1: raise ValueError('Inconsistent patient labels')
    byhash=defaultdict(list); hashes={}
    for i,row in df.iterrows():
        digest=hashlib.sha256(read('images/'+row.image_idx)).hexdigest()
        byhash[digest].append(i);hashes[row.image_idx]=digest
    drop=set(); duplicates=[]
    for digest,indices in byhash.items():
        if len(indices)>1:
            cross=df.loc[indices,'patient_id'].nunique()>1
            removed=indices if cross else indices[1:]; drop.update(removed)
            duplicates.append(dict(sha256=digest,images=df.loc[indices,'image_idx'].tolist(),cross_patient=bool(cross),removed=df.loc[removed,'image_idx'].tolist()))
    clean=df.drop(index=list(drop)).reset_index(drop=True)
    crops=out/'crops'; crops.mkdir(exist_ok=True)
    records=[]
    for i,row in clean.iterrows():
        rgb,q=preprocess(cv2.imdecode(np.frombuffer(read('images/'+row.image_idx),np.uint8),cv2.IMREAD_COLOR))
        filename=row.image_idx.replace('.jpg','.png')
        cv2.imwrite(str(crops/filename),cv2.cvtColor(cv2.resize(rgb,(160,160),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2BGR))
        f=colour_features(rgb)
        records.append(dict(patient_id=row.patient_id,image_idx=row.image_idx,**f,
            quality_ok=int(q['accepted']),window_ok=int(q['window_ok']),white_ok=int(q['white_reference_ok']),
            clipped_fraction=q['clipped_fraction'],sharpness=q['sharpness'],sha256=hashes[row.image_idx]))
        if i%300==0: print(f'preprocessed {i}/{len(clean)}',flush=True)
    clean.to_csv(out/'metadata.csv',index=False)
    pd.DataFrame(records).to_csv(out/'photo_features.csv',index=False)
    audit=dict(source_rows=len(df),source_patients=int(df.patient_id.nunique()),rows=len(clean),patients=int(clean.patient_id.nunique()),
        duplicates=duplicates,dropped_photos=len(drop),preprocess_version=PREPROCESS_VERSION,
        quality_failures=sum(not x['quality_ok'] for x in records),
        treatment_target_mismatches=int((df.Treatment.astype(int)!=(df['blood(mg/dL)']>=13).astype(int)).sum()) if 'Treatment' in df else None,
        dataset_csv_sha256=hashlib.sha256(csv_bytes).hexdigest())
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps({k:v for k,v in audit.items() if k!='duplicates'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();prepare(a.data,a.out)
