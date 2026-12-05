"""Extract frozen ImageNet features from colour-corrected skin crops (cache/crops_wb)."""
import cv2, numpy as np, pandas as pd, gpu, tensorflow as tf
from tensorflow.keras.applications import efficientnet, resnet50
import os
C = os.environ.get('ROOT', os.path.expanduser('~/major_jaundice')) + '/cache/'
df = pd.read_pickle(C + 'meta.pkl'); df = df[~df['drop']].reset_index(drop=True)
X = np.stack([cv2.resize(cv2.cvtColor(cv2.imread(C + 'crops_wb/' + f.replace('.jpg', '.png')), cv2.COLOR_BGR2RGB), (224, 224))
              for f in df.image_idx]).astype(np.float32)
for name, net, pre in [('effb0', efficientnet.EfficientNetB0(include_top=False, pooling='avg'), efficientnet.preprocess_input),
                       ('resnet50', resnet50.ResNet50(include_top=False, pooling='avg'), resnet50.preprocess_input)]:
    F = net.predict(pre(X.copy()), batch_size=32, verbose=0)
    np.save(C + f'feat_{name}.npy', F.astype(np.float16)); print(name, F.shape, flush=True)
