"""Frozen ImageNet EfficientNetB0 embeddings; no neonatal labels used."""
import argparse,json,time,os
from pathlib import Path
import cv2,numpy as np,pandas as pd,torch
from .backbone import efficientnet


def encode(root, batch_size=32, threads=4):
    root=Path(root);torch.set_num_threads(threads)
    net=efficientnet().eval()
    net.classifier=torch.nn.Identity()
    meta=pd.read_csv(root/'metadata.csv'); values=[];t=time.time()
    mean=torch.tensor([.485,.456,.406])[None,:,None,None]
    std=torch.tensor([.229,.224,.225])[None,:,None,None]
    with torch.inference_mode():
        for start in range(0,len(meta),batch_size):
            images=[]
            for f in meta.image_idx.iloc[start:start+batch_size]:
                im=cv2.cvtColor(cv2.imread(str(root/'crops'/f.replace('.jpg','.png'))),cv2.COLOR_BGR2RGB)
                images.append(cv2.resize(im,(160,160),interpolation=cv2.INTER_AREA))
            x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255
            values.append(net((x-mean)/std).numpy())
            if start%(batch_size*10)==0:print(f'embeddings {start}/{len(meta)} {time.time()-t:.0f}s',flush=True)
    np.save(root/'embeddings.npy',np.concatenate(values).astype('float32'))
    (root/'embedding_spec.json').write_text(json.dumps(dict(backbone='torchvision.efficientnet_b0',weights='IMAGENET1K_V1',
        frozen=True,size=160,normalization='ImageNet mean/std',seconds=time.time()-t,torch=torch.__version__),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--features',required=True);p.add_argument('--threads',type=int,default=4)
    a=p.parse_args();encode(a.features,threads=a.threads)
