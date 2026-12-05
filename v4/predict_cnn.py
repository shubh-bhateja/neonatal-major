"""Inference and supporting explanations for the patient-level CNN artifact."""
import argparse,json,io
from pathlib import Path
import cv2,numpy as np,pandas as pd,torch,joblib
from .backbone import efficientnet
from .features import aggregate
from .finetune import PatientNet
from .predict import inputs


def load_case(model_dir,photos,ga,age,weight,sex,allow_quality_failure=False):
    folder=Path(model_dir);cfg=json.loads((folder/'config.json').read_text());torch.set_num_threads(2)
    rgb,quality,meta,photo=inputs(photos,ga,age,weight,sex,allow_quality_failure)
    frame=aggregate(photo,meta);sc=joblib.load(folder/'scaler.joblib')
    tab=torch.tensor(sc.transform(frame[cfg['columns']].to_numpy(float)),dtype=torch.float32)
    start=cfg.get('tail_start',6)
    early=efficientnet().eval().features[:start]
    x=torch.from_numpy(np.stack([cv2.resize(im,(160,160),interpolation=cv2.INTER_AREA) for im in rgb])).permute(0,3,1,2).float()/255
    mean=torch.tensor([.485,.456,.406])[None,:,None,None];sd=torch.tensor([.229,.224,.225])[None,:,None,None]
    with torch.no_grad():maps=early((x-mean)/sd)[None]
    # Training cached early maps in float16; preserve the same quantization at inference.
    maps=maps.half().float()
    mask=torch.ones((1,len(rgb)),dtype=torch.bool)
    net=PatientNet(cfg['colour_dim'],cfg['attention'],pretrained=False,tail_start=start)
    net.load_state_dict(torch.load(io.BytesIO((folder/'model.pt').read_bytes()),map_location='cpu',weights_only=True));net.eval()
    return net,maps,mask,tab,cfg,rgb,quality


def predict(model_dir,photos,ga,age,weight,sex,allow_quality_failure=False):
    net,maps,mask,tab,cfg,rgb,quality=load_case(model_dir,photos,ga,age,weight,sex,allow_quality_failure)
    with torch.no_grad():p,w=net(maps,mask,tab,return_attention=True)
    value=float((p.numpy()*cfg['ys']+cfg['ym'])[0]);failed=not all(q['accepted'] for q in quality)
    return dict(estimated_tsb_mg_dl=value,experimental_tsb_band=('<12' if value<12 else '12–15' if value<=15 else '>15')+' mg/dL; not a clinical risk category',split_conformal95=None if failed else [max(0,value-cfg['radius']),value+cfg['radius']],
        exceeds_research_referral_threshold=None if failed or cfg['threshold'] is None else bool(value>=cfg['threshold']),
        referral_threshold=cfg['threshold'],benchmark_target='TSB >15 mg/dL, not an age-specific treatment threshold',
        quality=quality,quality_failed=failed,model_variant='cnn_attention' if cfg['attention'] else 'cnn_mean',model_fold=cfg['fold'],
        photo_pooling_weights=w[0].tolist(),statement='Research prototype. Below-threshold predictions do not rule out hyperbilirubinemia. No treatment recommendation.',
        interval_limitation='Marginal split-conformal coverage assumes exchangeability with calibration patients; no individual or new-population guarantee.')


def explain(model_dir,photos,ga,age,weight,sex,out):
    net,maps,mask,tab,cfg,rgb,quality=load_case(model_dir,photos,ga,age,weight,sex,True)
    maps.requires_grad_(True);pred=net(maps,mask,tab)
    gradient=torch.autograd.grad(pred.sum(),maps)[0]
    channel_weights=gradient.mean((-2,-1),keepdim=True)
    cam=torch.relu((maps*channel_weights).sum(2))[0].detach().numpy()
    # Integrated gradients for tabular inputs; image remains fixed. Baseline is training-standardized zero.
    image=maps.detach();total=torch.zeros_like(tab);steps=64
    for i,alpha in enumerate(np.linspace(0,1,steps+1)):
        t=(tab*float(alpha)).detach().requires_grad_(True)
        g=torch.autograd.grad(net(image,mask,t).sum(),t)[0]
        total+=g*(.5 if i in (0,steps) else 1.)
    attribution=(tab*total/steps*cfg['ys'])[0].detach().numpy()
    with torch.no_grad():actual_change=float((net(image,mask,tab)-net(image,mask,torch.zeros_like(tab))).item()*cfg['ys'])
    explanation=dict(feature_attribution=dict(zip(cfg['columns'],map(float,attribution))),
        attribution_sum=float(attribution.sum()),actual_change_from_baseline=actual_change,
        completeness_error=float(attribution.sum()-actual_change),
        baseline='Zero standardized clinical and colour inputs (proper-training means); photographs held fixed.',
        gradcam_resolution=list(cam.shape[-2:]),
        limitations=['Grad-CAM is a coarse supporting visualization, not validated lesion localization.',
                    'Integrated gradients depend on the baseline and do not establish clinical causation.',
                    'This example is from the public training-development dataset; use its held-out fold model.'])
    out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'neural_explanation.json').write_text(json.dumps(explanation,indent=2))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,len(rgb),figsize=(4*len(rgb),7),squeeze=False)
    for j,im in enumerate(rgb):
        axes[0,j].imshow(im);axes[0,j].set_title(f'Capture {j+1}')
        heat=cv2.resize(cam[j],(im.shape[1],im.shape[0]),interpolation=cv2.INTER_LINEAR)
        heat=heat/(heat.max()+1e-8);axes[1,j].imshow(im);axes[1,j].imshow(heat,cmap='magma',alpha=.45,vmin=0,vmax=1)
        axes[1,j].set_title(f'Coarse Grad-CAM ({cam.shape[-1]} × {cam.shape[-2]})')
        axes[0,j].axis('off');axes[1,j].axis('off')
    fig.suptitle('Held-out example: supporting model explanation, not a diagnostic map');fig.tight_layout()
    fig.savefig(out/'gradcam.png',dpi=160);plt.close(fig)
    values=[float(attribution[:-4].sum()),*map(float,attribution[-4:])]
    fig,ax=plt.subplots(figsize=(8,4));ax.barh(['Colour features','Gestational age','Postnatal age','Weight','Sex'],values,color='#247c8d')
    ax.axvline(0,color='gray',lw=.8);ax.set(xlabel='Attribution relative to training-mean baseline (mg/dL)',title='Integrated gradients with photographs held fixed')
    fig.tight_layout();fig.savefig(out/'integrated_gradients.png',dpi=170);plt.close(fig)
    return explanation

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--photos',nargs='+',required=True)
    p.add_argument('--ga',type=float,required=True);p.add_argument('--age',type=float,required=True);p.add_argument('--weight',type=float,required=True)
    p.add_argument('--sex',choices=['M','F'],required=True);p.add_argument('--explain-out');p.add_argument('--out')
    a=p.parse_args();result=predict(a.model,a.photos,a.ga,a.age,a.weight,a.sex)
    if a.explain_out:explain(a.model,a.photos,a.ga,a.age,a.weight,a.sex,a.explain_out)
    text=json.dumps(result,indent=2)
    if a.out:Path(a.out).write_text(text)
    print(text)
