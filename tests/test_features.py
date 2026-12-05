import pandas as pd,numpy as np
from v4.features import aggregate,columns


def test_patient_aggregation_and_no_label_features():
    meta=pd.DataFrame(dict(patient_id=['001','001','002'],image_idx=['001-1.jpg','001-2.jpg','002-1.jpg'],
        gender=['M','M','F'],gestational_age=[38]*3,weight=[3000]*3,**{'age(day)':[2]*3,'blood(mg/dL)':[10,10,20]}))
    photo=pd.DataFrame(dict(patient_id=meta.patient_id,image_idx=meta.image_idx,R_mean=[1,3,5],quality_ok=[1,1,0]))
    frame=aggregate(photo,meta)
    assert len(frame)==2 and frame.mean_R_mean.iloc[0]==2
    assert frame.spread_R_mean.iloc[0]==1 and np.isnan(frame.view3_R_mean.iloc[0])
    assert not {'tsb','Treatment','patient_id'} & set(columns(frame,'multiview'))
