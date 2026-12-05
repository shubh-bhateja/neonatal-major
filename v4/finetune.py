"""Patient-level CNN + clinical + colour fusion with optional attention.

Cache label-free early ImageNet feature maps, then fine-tune the final EfficientNet
pointwise block independently in every fold. Model/epoch selection uses inner validation;
refitting uses proper training only; calibration and outer test remain untouched.
"""
import argparse,copy,json,time
from pathlib import Path
import cv2,numpy as np,pandas as pd,torch
from torch import nn
from .backbone import efficientnet
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error
import joblib
from .features import load_features,CLINICAL
from .train import partitions
from .protocol import metrics,bootstrap,conformal_radius,referral_threshold,lds_weights


def cache_maps(root,threads=3):
    root=Path(root);path=root/'last_maps.npy'
    if path.exists():return
    torch.set_num_threads(threads)
    net=efficientnet().eval().features[:8]
    meta=pd.read_csv(root/'metadata.csv');out=None;t=time.time()
    mean=torch.tensor([.485,.456,.406])[None,:,None,None];sd=torch.tensor([.229,.224,.225])[None,:,None,None]
    with torch.inference_mode():
        for start in range(0,len(meta),32):
            images=[cv2.cvtColor(cv2.imread(str(root/'crops'/f.replace('.jpg','.png'))),cv2.COLOR_BGR2RGB) for f in meta.image_idx.iloc[start:start+32]]
            x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255
            z=net((x-mean)/sd).numpy()
            if out is None:out=np.lib.format.open_memmap(path,mode='w+',dtype='float16',shape=(len(meta),*z.shape[1:]))
            out[start:start+len(z)]=z
            if start%320==0:print('early maps',start,len(meta),round(time.time()-t),flush=True)
    out.flush()
    (root/'last_maps_spec.json').write_text(json.dumps(dict(backbone='EfficientNetB0 IMAGENET1K_V1',frozen_blocks='features[:8]',input_size=160,rows=len(meta)),indent=2))

class PatientNet(nn.Module):
    def __init__(self,colour_dim,attention=False,pretrained=True,tail_start=8):
        super().__init__();self.attention=attention
        base=efficientnet(pretrained)
        self.tail=base.features[tail_start:]
        self.visual=nn.Sequential(nn.Linear(1280,64),nn.ReLU(),nn.Dropout(.2))
        self.clinical=nn.Sequential(nn.Linear(4,16),nn.ReLU())
        self.colour=nn.Sequential(nn.Linear(colour_dim,16),nn.ReLU())
        self.attn=nn.Linear(64,1)
        self.head=nn.Sequential(nn.Linear(96,48),nn.ReLU(),nn.Dropout(.2),nn.Linear(48,1))
    def forward(self,maps,mask,tab,return_attention=False):
        b,v=maps.shape[:2]
        z=self.tail(maps.reshape(b*v,*maps.shape[2:])).mean((2,3))
        z=self.visual(z).reshape(b,v,-1)
        if self.attention:
            w=torch.softmax(self.attn(z).squeeze(-1).masked_fill(~mask,-1e9),dim=1)
        else:w=mask.float()/mask.sum(1,keepdim=True)
        pooled=(z*w[...,None]).sum(1)
        out=self.head(torch.cat([pooled,self.colour(tab[:,:-4]),self.clinical(tab[:,-4:])],1)).squeeze(1)
        return (out,w) if return_attention else out


def make_batches(indices,view_indices,maps,X,y=None,weights=None,shuffle=False,batch_size=12):
    ids=np.asarray(indices).copy()
    if shuffle:np.random.shuffle(ids)
    for start in range(0,len(ids),batch_size):
        ix=ids[start:start+batch_size]; vi=view_indices[ix];mask=vi>=0
        a=np.asarray(maps[np.maximum(vi,0)],dtype=np.float32)
        yield ix,torch.from_numpy(a),torch.from_numpy(mask),torch.tensor(X[ix],dtype=torch.float32)


def prediction(net,indices,views,maps,X,ym,ys):
    net.eval();out=[]
    with torch.no_grad():
        for ix,a,m,t in make_batches(indices,views,maps,X):out.extend((net(a,m,t).numpy()*ys+ym).tolist())
    return np.asarray(out)


def fit_net(tr,va,views,maps,raw,y,seed,attention,weighted,epochs,fixed_epochs=None):
    torch.manual_seed(seed);np.random.seed(seed)
    sc=make_pipeline(SimpleImputer(keep_empty_features=True),StandardScaler()).fit(raw[tr]);X=sc.transform(raw).astype('float32')
    ym=float(y[tr].mean());ys=float(y[tr].std()+1e-6)
    net=PatientNet(raw.shape[1]-4,attention)
    tail_ids={id(p) for p in net.tail.parameters()}
    opt=torch.optim.AdamW([{'params':net.tail.parameters(),'lr':1e-4},
        {'params':[p for p in net.parameters() if id(p) not in tail_ids],'lr':1e-3}],weight_decay=.01)
    weights=np.ones(len(y),dtype='float32')
    if weighted:weights[tr]=lds_weights(y[tr])
    best=float('inf');best_epoch=0;history=[];state=None;start=time.time()
    limit=fixed_epochs if fixed_epochs is not None else epochs
    for epoch in range(limit):
        net.train()
        for module in net.modules():
            if isinstance(module,nn.BatchNorm2d):module.eval()
        for p in net.tail.parameters():p.requires_grad_(epoch>=3)
        losses=[]
        for ix,a,m,t in make_batches(tr,views,maps,X,shuffle=True):
            opt.zero_grad();p=net(a,m,t);target=torch.tensor((y[ix]-ym)/ys,dtype=torch.float32)
            loss=((p-target)**2*torch.tensor(weights[ix])).mean();loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();losses.append(float(loss.detach()))
        record=dict(epoch=epoch+1,train_loss=float(np.mean(losses)))
        if fixed_epochs is None:
            pv=prediction(net,va,views,maps,X,ym,ys);score=float(mean_absolute_error(y[va],pv));record['validation_mae']=score
            if score<best:best=score;best_epoch=epoch+1;state=copy.deepcopy(net.state_dict())
            if epoch+1-best_epoch>=7:
                history.append(record);break
        history.append(record)
        if epoch%5==0:print('epoch',epoch+1,record,'seconds',round(time.time()-start),flush=True)
    if fixed_epochs is None:net.load_state_dict(state)
    else:best_epoch=fixed_epochs
    return net,sc,X,ym,ys,history,best_epoch


def run(root,out,seed=0,attention=False,weighted=False,epochs=30,threads=3):
    torch.set_num_threads(threads);root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cache_maps(root,threads)
    frame,meta=load_features(root);maps=np.load(root/'last_maps.npy',mmap_mode='r')
    views=np.full((len(frame),3),-1,dtype=int)
    for j,pid in enumerate(frame.patient_id):
        ix=np.where(meta.patient_id.to_numpy()==pid)[0];views[j,:len(ix)]=ix
    cols=[c for c in frame if c.startswith('mean_')]+CLINICAL
    raw=frame[cols].to_numpy(float);y=frame.tsb.to_numpy();ids=frame.patient_id.to_numpy()
    protocol=dict(seed=seed,attention=attention,lds=weighted,max_epochs=epochs,
        architecture='Frozen early EfficientNetB0; fine-tuned final pointwise block; patient photo pooling; colour MLP; clinical MLP; regression',
        validation='Inner epoch selection; fresh refit on proper train; separate calibration; outer grouped test',
        loss='MSE',referral_level=15,target_sensitivity=.95,alpha=.05,columns=cols)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2));predictions=[];start=time.time()
    for k,tr,va,proper,cal,te in partitions(frame,meta,seed):
        folder=out/f'fold{k}';folder.mkdir(exist_ok=True)
        if (folder/'oof.csv').exists():
            predictions.extend(pd.read_csv(folder/'oof.csv',dtype={'patient_id':str}).to_dict('records'));continue
        manifest={name:ids[ix].tolist() for name,ix in [('train',tr),('validation',va),('calibration',cal),('test',te)]}
        (folder/'split.json').write_text(json.dumps(manifest,indent=2))
        print('START FOLD',k,flush=True)
        net,sc,X,ym,ys,hist,best_epoch=fit_net(tr,va,views,maps,raw,y,seed*10+k,attention,weighted,epochs)
        del net
        print('REFIT FOLD',k,'selected_epochs',best_epoch,flush=True)
        net,sc,X,ym,ys,refit,_=fit_net(proper,va,views,maps,raw,y,seed*10+k,attention,weighted,epochs,best_epoch)
        pc=prediction(net,cal,views,maps,X,ym,ys);pt=prediction(net,te,views,maps,X,ym,ys)
        radius=conformal_radius(y[cal],pc);threshold=referral_threshold(y[cal],pc)
        lo=np.maximum(0,pt-radius);hi=pt+radius;refer=pt>=threshold if threshold is not None else np.ones(len(te),bool)
        config=dict(tail_start=8,colour_dim=len(cols)-4,columns=cols,attention=attention,ym=ym,ys=ys,radius=radius,threshold=threshold,
                    selected_epochs=best_epoch,seed=seed,fold=k,level=15.)
        torch.save(net.state_dict(),folder/'model.pt');joblib.dump(sc,folder/'scaler.joblib')
        (folder/'config.json').write_text(json.dumps(config,indent=2));(folder/'history.json').write_text(json.dumps(dict(selection=hist,refit=refit),indent=2))
        rows=[dict(patient_id=ids[i],fold=k,tsb=y[i],pred=pt[j],lower95=lo[j],upper95=hi[j],refer=int(refer[j]),
            quality_ok=int(frame.quality_ok.iloc[i]),n_photos=int(frame.n_photos.iloc[i])) for j,i in enumerate(te)]
        pd.DataFrame(rows).to_csv(folder/'oof.csv',index=False,float_format='%.17g');predictions.extend(rows)
        m=metrics(y[te],pt,lo,hi,refer);(folder/'metrics.json').write_text(json.dumps(m,indent=2))
        print('DONE FOLD',k,json.dumps(m),'elapsed',round(time.time()-start),flush=True)
    oof=pd.DataFrame(predictions).sort_values('patient_id');oof.to_csv(out/'oof.csv',index=False,float_format='%.17g')
    m=metrics(oof.tsb,oof.pred,oof.lower95,oof.upper95,oof.refer);m['bootstrap95']=bootstrap(oof.tsb,oof.pred)
    (out/'metrics.json').write_text(json.dumps(m,indent=2));print('COMPLETE',json.dumps(m),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--features',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--attention',action='store_true');p.add_argument('--lds',action='store_true')
    p.add_argument('--epochs',type=int,default=30);p.add_argument('--threads',type=int,default=3)
    a=p.parse_args();run(a.features,a.out,a.seed,a.attention,a.lds,a.epochs,a.threads)
