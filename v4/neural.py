"""Trainable multimodal fusion on frozen CNN embeddings and clinical metadata.

Compatible with sklearn pipelines. All scaling and target statistics are trained
inside the supplied partition. No internal random validation of photo rows.
"""
import numpy as np
import torch
from torch import nn
from sklearn.base import BaseEstimator,RegressorMixin
from sklearn.utils.validation import check_is_fitted

class FusionNetwork(nn.Module):
    def __init__(self,visual_dim,clinical_dim,hidden,dropout):
        super().__init__();self.clinical_dim=clinical_dim
        self.image_branch=nn.Sequential(nn.Linear(visual_dim,hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,32),nn.ReLU())
        self.clinical_branch=nn.Sequential(nn.Linear(clinical_dim,16),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(48,32),nn.ReLU(),nn.Dropout(dropout),nn.Linear(32,1))
    def forward(self,x):
        return self.head(torch.cat([self.image_branch(x[:,:-self.clinical_dim]),self.clinical_branch(x[:,-self.clinical_dim:])],dim=1)).squeeze(1)

class FusionRegressor(RegressorMixin,BaseEstimator):
    def __init__(self,clinical_dim=4,hidden=64,dropout=.2,epochs=120,learning_rate=.001,weight_decay=.01,random_state=0):
        self.clinical_dim=clinical_dim;self.hidden=hidden;self.dropout=dropout;self.epochs=epochs
        self.learning_rate=learning_rate;self.weight_decay=weight_decay;self.random_state=random_state
    def fit(self,X,y,sample_weight=None):
        torch.set_num_threads(2);torch.manual_seed(self.random_state)
        self.n_features_in_=X.shape[1];self.y_mean_=float(np.mean(y));self.y_std_=float(np.std(y)+1e-6)
        self.net_=FusionNetwork(X.shape[1]-self.clinical_dim,self.clinical_dim,self.hidden,self.dropout)
        x=torch.tensor(np.asarray(X),dtype=torch.float32);t=torch.tensor((np.asarray(y)-self.y_mean_)/self.y_std_,dtype=torch.float32)
        w=torch.ones(len(y)) if sample_weight is None else torch.tensor(sample_weight,dtype=torch.float32)
        optimizer=torch.optim.AdamW(self.net_.parameters(),lr=self.learning_rate,weight_decay=self.weight_decay)
        loss_fn=nn.HuberLoss(delta=1.,reduction='none');self.loss_history_=[]
        for epoch in range(self.epochs):
            self.net_.train();order=torch.randperm(len(y));losses=[]
            for idx in order.split(64):
                optimizer.zero_grad();loss=(loss_fn(self.net_(x[idx]),t[idx])*w[idx]).mean()
                loss.backward();nn.utils.clip_grad_norm_(self.net_.parameters(),5);optimizer.step();losses.append(float(loss.detach()))
            self.loss_history_.append(float(np.mean(losses)))
        self.net_.eval();return self
    def predict(self,X):
        check_is_fitted(self,'net_');self.net_.eval()
        with torch.no_grad():
            return self.net_(torch.tensor(np.asarray(X),dtype=torch.float32)).numpy()*self.y_std_+self.y_mean_
    def integrated_gradients(self,X,steps=64):
        """Embedding/clinical attribution vs zero (training-standardized mean).
        This is not a pixel explanation or a causal clinical effect.
        """
        check_is_fitted(self,'net_');self.net_.eval()
        x=torch.tensor(np.asarray(X),dtype=torch.float32);grads=torch.zeros_like(x)
        for alpha in np.linspace(0,1,steps):
            z=(x*float(alpha)).detach().requires_grad_(True)
            g=torch.autograd.grad(self.net_(z).sum(),z)[0];grads+=g
        attr=x*grads/steps*self.y_std_
        return attr.detach().numpy()
