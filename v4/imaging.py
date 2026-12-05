"""Deterministic card preprocessing and interpretable colour features.

No labels, learned population statistics, or patient IDs enter these functions.
Quality heuristics are acquisition checks, not validated clinical thresholds.
"""
from __future__ import annotations
import cv2
import numpy as np

PREPROCESS_VERSION = 'card-v4.1'


def preprocess(bgr):
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or min(bgr.shape[:2]) < 32:
        raise ValueError('Image must decode to a BGR image at least 32 x 32')
    h,w=bgr.shape[:2]
    lab=cv2.cvtColor(cv2.GaussianBlur(bgr,(7,7),0),cv2.COLOR_BGR2LAB).astype(float)
    centre=lab[int(h*.45):int(h*.55),int(w*.45):int(w*.55)].reshape(-1,3)
    med,sd=np.median(centre,axis=0),centre.std(axis=0)+4
    mask=(np.sqrt((((lab-med)/sd)**2).sum(-1))<4).astype('uint8')
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
    _, labels, stats, _=cv2.connectedComponentsWithStats(mask)
    k=labels[h//2,w//2]
    window_ok=False
    if k:
        x,y,ww,hh,_=stats[k]
        window_ok=(min(ww,hh)>.25*min(h,w) and ww*hh<.80*w*h)
    if not window_ok:
        x,y,ww,hh=int(.3*w),int(.3*h),int(.4*w),int(.4*h)
    x,y,ww,hh=map(int,(x,y,ww,hh))
    outside=np.ones((h,w),bool)
    outside[max(0,y-15):min(h,y+hh+15),max(0,x-15):min(w,x+ww+15)]=False
    hsv=cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV)
    refmask=np.zeros((h,w),bool)
    if outside.any():
        refmask=outside & (hsv[...,1]<40) & (hsv[...,2]>np.percentile(hsv[...,2][outside],80))
    gains=np.ones(3,dtype=float)
    white_ok=refmask.sum()>=500
    if white_ok:
        ref=np.median(bgr[refmask].astype(float),axis=0)
        white_ok=bool((ref>1).all())
        if white_ok:
            gains=ref.mean()/ref
            white_ok=bool(np.isfinite(gains).all() and (gains>.5).all() and (gains<2).all())
    if not white_ok: gains=np.ones(3)
    mx,my=int(.12*ww),int(.12*hh)
    raw=bgr[y+my:y+hh-my,x+mx:x+ww-mx]
    if raw.size==0: raise ValueError('Empty skin crop')
    corrected=np.clip(np.rint(raw.astype(float)*gains),0,255).astype('uint8')
    rgb=cv2.cvtColor(corrected,cv2.COLOR_BGR2RGB)
    gray=cv2.cvtColor(corrected,cv2.COLOR_BGR2GRAY)
    clipping=float(np.mean((corrected.max(axis=2)>=250)|(corrected.min(axis=2)<=5)))
    quality=dict(window_ok=bool(window_ok),white_reference_ok=bool(white_ok),
                 accepted=bool(window_ok and white_ok and clipping<.15),
                 clipped_fraction=clipping,sharpness=float(cv2.Laplacian(gray,cv2.CV_32F).var()),
                 window=[x,y,x+ww,y+hh],gains_bgr=gains.tolist(),preprocess_version=PREPROCESS_VERSION)
    return rgb,quality


def colour_features(rgb):
    im=cv2.resize(rgb,(96,96),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    lab=cv2.cvtColor(im,cv2.COLOR_RGB2LAB)
    hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
    ycc=cv2.cvtColor(im,cv2.COLOR_RGB2YCrCb)
    total=im.sum(-1)+1e-6
    channels={**{n:im[...,i] for i,n in enumerate(['R','G','B'])},
              **{n:lab[...,i] for i,n in enumerate(['L','a','b'])},
              'hue_sin':np.sin(hsv[...,0]*np.pi/180),'hue_cos':np.cos(hsv[...,0]*np.pi/180),
              'S':hsv[...,1],'V':hsv[...,2],'Cr':ycc[...,1],'Cb':ycc[...,2],
              'r_chroma':im[...,0]/total,'g_chroma':im[...,1]/total,
              'blue_green':im[...,2]/(im[...,1]+.02),'yellow_index':(im[...,0]+im[...,1]-2*im[...,2])/total}
    features={}
    for name,c in channels.items():
        for suffix,val in [('mean',c.mean()),('std',c.std()),('q10',np.quantile(c,.1)),
                           ('q50',np.quantile(c,.5)),('q90',np.quantile(c,.9))]:
            features[name+'_'+suffix]=float(val)
    return features


def lab_shift(rgb, channel, delta):
    lab=cv2.cvtColor(rgb.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
    lab[...,channel]+=delta
    return np.clip(np.rint(cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)*255),0,255).astype('uint8')
