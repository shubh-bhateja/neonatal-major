import numpy as np
import pytest
from v4.imaging import preprocess,colour_features,lab_shift


def test_invalid_image_rejected():
    for image in [None,np.zeros((5,5,3),np.uint8),np.zeros((64,64),np.uint8)]:
        with pytest.raises(ValueError):preprocess(image)


def test_uniform_image_does_not_crash_or_pass_quality():
    for value in [0,128,255]:
        crop,q=preprocess(np.full((160,160,3),value,np.uint8))
        assert crop.size and not q['accepted']
        assert np.isfinite(list(colour_features(crop).values())).all()


def test_colour_counterfactual_real_lab_units():
    import cv2
    im=np.full((64,64,3),[170,130,100],np.uint8)
    a=cv2.cvtColor(lab_shift(im,2,0).astype(np.float32)/255,cv2.COLOR_RGB2LAB).mean((0,1))
    b=cv2.cvtColor(lab_shift(im,2,5).astype(np.float32)/255,cv2.COLOR_RGB2LAB).mean((0,1))
    assert abs((b-a)[2]-5)<1
    assert abs((b-a)[0])<1
