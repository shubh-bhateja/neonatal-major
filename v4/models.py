"""Predeclared candidate models. Imputation/scaling are fitted within each split."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.ensemble import HistGradientBoostingRegressor,ExtraTreesRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA


def candidates(mode,seed):
    def prep(model,scale=False):
        steps=[SimpleImputer(strategy='median',keep_empty_features=True)]
        if scale: steps.append(StandardScaler())
        return make_pipeline(*steps,model)
    if mode=='gam':
        return {f'spline_ridge_{alpha}':make_pipeline(SimpleImputer(keep_empty_features=True),
            SplineTransformer(n_knots=4,degree=3,extrapolation='linear'),StandardScaler(),Ridge(alpha=alpha))
            for alpha in [10.,100.,1000.]}
    if mode.startswith('boosted'):
        import sys,ctypes,importlib.util
        from pathlib import Path
        if sys.platform == 'darwin':
            spec = importlib.util.find_spec('torch')
            omp = Path(spec.origin).parent / 'lib' / 'libomp.dylib' if spec else None
            if omp and omp.exists():
                ctypes.CDLL(str(omp), mode=ctypes.RTLD_GLOBAL)
        from xgboost import XGBRegressor
        return {f'xgb_depth{depth}_reg{reg}':prep(XGBRegressor(n_estimators=350,max_depth=depth,
            learning_rate=.035,subsample=.85,colsample_bytree=.85,min_child_weight=10,
            reg_lambda=reg,objective='reg:squarederror',n_jobs=2,random_state=seed))
            for depth,reg in [(2,10),(3,10),(4,20)]}
    if mode=='neural_fusion':
        from .neural import FusionRegressor
        return {f'fusion_nn_{epochs}':prep(FusionRegressor(epochs=epochs,random_state=seed),True) for epochs in [80,160]}
    if mode.startswith('deep'):
        from .neural import FusionRegressor
        return {
            'fusion_nn_80':prep(FusionRegressor(epochs=80,random_state=seed),True),
            'fusion_nn_160':prep(FusionRegressor(epochs=160,random_state=seed),True),
            'ridge_100':prep(Ridge(alpha=100),True),
            'ridge_1000':prep(Ridge(alpha=1000),True),
            'pca_rbf':make_pipeline(SimpleImputer(keep_empty_features=True),StandardScaler(),
                PCA(n_components=32,random_state=seed),KernelRidge(alpha=1,kernel='rbf',gamma=.001)),
            'mlp_64':prep(MLPRegressor(hidden_layer_sizes=(64,32),activation='relu',alpha=1.,
                max_iter=300,early_stopping=False,random_state=seed,learning_rate_init=.001),True)}
    return {
        'hgb_7':prep(HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=7,learning_rate=.05,
            l2_regularization=10,early_stopping=False,random_state=seed)),
        'hgb_15':prep(HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=15,learning_rate=.05,
            l2_regularization=10,early_stopping=False,random_state=seed)),
        'extra_trees':prep(ExtraTreesRegressor(n_estimators=250,min_samples_leaf=5,max_features=.8,n_jobs=2,random_state=seed)),
        'rbf':prep(KernelRidge(alpha=1,kernel='rbf',gamma=.01 if mode in ('age','clinical') else .002),True)}


def fit(model,X,y,weights=None):
    options={} if weights is None else {list(model.named_steps)[-1]+'__sample_weight':weights}
    model.fit(X,y,**options)
    return model
