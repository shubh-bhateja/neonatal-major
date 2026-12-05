"""Patient-level aggregation, shared verbatim by training and inference."""
from pathlib import Path
import numpy as np
import pandas as pd

CLINICAL=['gestational_age','age_days','weight','male']
EXCLUDED={'patient_id','image_idx','quality_ok','window_ok','white_ok','clipped_fraction','sharpness','sha256'}


def aggregate(photo_features, metadata, embeddings=None):
    """One row per infant, all photographs stay together. No target-derived features."""
    if not np.array_equal(photo_features.image_idx.values,metadata.image_idx.values):
        raise ValueError('Photo features and metadata are misaligned')
    colour=[c for c in photo_features if c not in EXCLUDED]
    records=[]
    for pid, group in metadata.groupby('patient_id',sort=True):
        ix=group.index.to_numpy(); first=group.iloc[0]
        values=photo_features.loc[ix,colour].to_numpy(float)
        rec=dict(patient_id=str(pid),tsb=float(first['blood(mg/dL)']),
                 gestational_age=float(first.gestational_age),age_days=float(first['age(day)']),
                 weight=float(first.weight),male=float(first.gender=='M'),
                 quality_ok=float(photo_features.loc[ix,'quality_ok'].min()),n_photos=len(ix))
        for j,c in enumerate(colour):
            rec['mean_'+c]=float(values[:,j].mean())
            rec['spread_'+c]=float(values[:,j].std())
        # Capture-slot features; filename index is NOT asserted to be an anatomical site.
        for slot in [1,2,3]:
            match=[i for i in ix if metadata.loc[i,'image_idx'].rsplit('-',1)[-1].split('.')[0]==str(slot)]
            for c in colour:
                rec[f'view{slot}_{c}']=float(photo_features.loc[match[0],c]) if match else np.nan
        if embeddings is not None:
            for j,v in enumerate(embeddings[ix].mean(axis=0)):
                rec[f'deep_{j}']=float(v)
        records.append(rec)
    return pd.DataFrame(records)


def load_features(root):
    root=Path(root)
    meta=pd.read_csv(root/'metadata.csv',dtype={'patient_id':str})
    photo=pd.read_csv(root/'photo_features.csv',dtype={'patient_id':str})
    emb=np.load(root/'embeddings.npy') if (root/'embeddings.npy').exists() else None
    return aggregate(photo,meta,emb),meta


def columns(frame,mode):
    mean=[c for c in frame if c.startswith('mean_')]
    multi=mean+[c for c in frame if c.startswith(('spread_','view'))]
    deep=[c for c in frame if c.startswith('deep_')]
    choices={'gam':[c for c in ['mean_L_mean','mean_a_mean','mean_b_mean','mean_r_chroma_mean','mean_g_chroma_mean','mean_blue_green_mean','mean_S_mean','mean_yellow_index_mean'] if c in frame]+CLINICAL,'age':['age_days'],'clinical':CLINICAL,'colour':mean,'fusion':mean+CLINICAL,
             'boosted':mean+CLINICAL,'boosted_multiview':multi+CLINICAL,'multiview':multi+CLINICAL,'neural_fusion':deep+mean+CLINICAL,'deep':deep+CLINICAL,'deep_colour':deep+mean+CLINICAL}
    selected=choices[mode]
    if (mode.startswith('deep') or mode=='neural_fusion') and not deep: raise ValueError('Run v4.extract before deep models')
    assert not {'tsb','Treatment','patient_id'} & set(selected)
    return selected
