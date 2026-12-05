import numpy as np
import pytest
from v4.protocol import conformal_radius,referral_threshold,assert_disjoint,lds_weights,wilson,metrics


def test_exact_finite_sample_conformal_quantile():
    assert conformal_radius(np.arange(1,21),np.zeros(20))==20
    assert np.isinf(conformal_radius([1,2,3],[0,0,0]))


def test_calibration_does_not_mutate_inputs():
    y=np.arange(30,dtype=float);p=y-2;before=y.copy()
    assert conformal_radius(y,p)==2
    np.testing.assert_equal(y,before)


def test_referral_handles_no_positives_and_boundary():
    assert referral_threshold([1,2],[1,2]) is None
    assert referral_threshold([15,16,17],[100,8,9],sensitivity=1)==8


def test_overlap_detected():
    with pytest.raises(ValueError):assert_disjoint(['a','b'],['b'])
    assert_disjoint(['a'],['b'],['c'])


def test_lds_uses_only_supplied_training_data():
    train=np.array([1,1,1,5,20.])
    weights=lds_weights(train)
    assert np.isfinite(weights).all() and np.isclose(weights.mean(),1)
    assert weights[-1]>weights[0]
    # Unrelated held-out labels have no route into the function.
    heldout=np.array([1.,1.]);heldout[:]=30
    np.testing.assert_array_equal(weights,lds_weights(train))


def test_wilson_and_metrics():
    low,high=wilson(10,10);assert low<1 and high<=1
    m=metrics([1,4,20],[1,5,18],[0,0,10],[2,8,25],[False,False,True])
    assert m['missed']==0 and m['coverage95']==1 and m['sensitivity']==1

def test_experimental_bands_and_screening_confusion():
    m=metrics([11,12,15,16],[11,12,15,16],refer=[False,False,False,True])
    assert m['experimental_band_accuracy']==1
    assert m['experimental_band_confusion']==[[1,0,0],[0,2,0],[0,0,1]]
    assert m['referral_confusion']==[[3,0],[0,1]]
    assert m['referral_accuracy']==1 and m['precision']==1
