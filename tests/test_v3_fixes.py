import importlib.util
from pathlib import Path
import numpy as np
import pytest
spec=importlib.util.spec_from_file_location('legacy_core',Path(__file__).parents[1]/'v3/core.py')
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)

def test_empty_white_reference_returns_none():
    im=np.full((64,64,3),128,np.uint8)
    assert core.white_gains(im,(0,0,64,64)) is None

def test_invalid_legacy_input_rejected():
    with pytest.raises(ValueError):core.skin_crop(None)
