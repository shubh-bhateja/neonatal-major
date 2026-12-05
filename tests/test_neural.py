import numpy as np
from v4.neural import FusionRegressor

def test_neural_fusion_finite_predictions_and_attributions():
    rng=np.random.default_rng(1);X=rng.normal(size=(24,12));y=10+X[:,0]
    model=FusionRegressor(epochs=2,hidden=8).fit(X,y)
    assert np.isfinite(model.predict(X)).all()
    attr=model.integrated_gradients(X[:2],steps=8)
    assert attr.shape==(2,12) and np.isfinite(attr).all()
