from pathlib import Path
import csv
import pytest
from v4.predict import predict,inputs

ROOT=Path(__file__).parents[1]

def test_heldout_photo_inference_matches_saved_prediction():
    artifact=ROOT/'results/seed0/fusion/fold2/model.joblib'
    photos=[ROOT/f'examples/NeoJaundice/images/0003-{i}.jpg' for i in [1,2,3]]
    if not artifact.exists() or not all(p.exists() for p in photos):pytest.skip('Release artifacts not present')
    result=predict(artifact,photos,40,5.2,3280,'F')
    row=next(r for r in csv.DictReader(open(ROOT/'results/seed0/fusion/oof.csv')) if r['patient_id']=='0003')
    assert result['estimated_tsb_mg_dl']==pytest.approx(float(row['pred']),abs=1e-8)
    assert not result['quality_failed']

def test_metadata_validation():
    with pytest.raises(ValueError):inputs([],10,5,3200,'F')
    with pytest.raises(ValueError):inputs([],38,5,3200,'F')

def test_cnn_heldout_inference_matches_cached_pipeline():
    from v4.predict_cnn import predict as cnn_predict
    artifact=ROOT/'results/cnn_light_mean_seed0/fold2'
    photos=[ROOT/f'examples/NeoJaundice/images/0003-{i}.jpg' for i in [1,2,3]]
    if not (artifact/'model.pt').exists():pytest.skip('CNN release artifact not present')
    result=cnn_predict(artifact,photos,40,5.2,3280,'F')
    row=next(r for r in csv.DictReader(open(ROOT/'results/cnn_light_mean_seed0/oof.csv')) if r['patient_id']=='0003')
    assert result['estimated_tsb_mg_dl']==pytest.approx(float(row['pred']),abs=3e-5)


def test_ensemble_heldout_inference_matches_saved_prediction():
    artifact=ROOT/'results/ensemble_seed0/fold2'
    photos=[ROOT/f'examples/NeoJaundice/images/0003-{i}.jpg' for i in [1,2,3]]
    if not (artifact/'ensemble.json').exists():pytest.skip('Ensemble release artifact not present')
    result=predict(artifact,photos,40,5.2,3280,'F')
    row=next(r for r in csv.DictReader(open(ROOT/'results/ensemble_seed0/oof.csv')) if r['patient_id']=='0003')
    assert result['estimated_tsb_mg_dl']==pytest.approx(float(row['pred']),abs=3e-5)
    assert result['split_conformal95'][0]==pytest.approx(float(row['lower95']),abs=3e-5)
    assert result['split_conformal95'][1]==pytest.approx(float(row['upper95']),abs=3e-5)
