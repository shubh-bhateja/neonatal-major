# Data source and reuse

Dataset: NeoJaundice: Neonatal Jaundice Evaluation in Demographic Images.

Source: https://springernature.figshare.com/articles/dataset/22302559

API metadata: https://api.figshare.com/v2/articles/22302559

Original archive: https://ndownloader.figshare.com/files/39672982

The source record reports CC0: https://creativecommons.org/publicdomain/zero/1.0/

Verified original archive MD5: `7330ef5106eeff4099b072f4d98d96b6`.

The complete API metadata is retained in `results/features/source.json`. The archive checksum verified before extraction. To conserve local disk space, images were read directly from the archive; compact feature tables and neural feature maps were retained and the task-owned archive was removed. A download script reproduces source acquisition. The full processed crop cache remains in task scratch storage and is omitted from the release; recreate it with `v4.prepare` in a fresh directory. The three example photographs are selected from the same public dataset and are not independent validation data.

The dataset contains 2,235 photographs from 745 infants. Exact-duplicate processing leaves 2,205 photographs from 743 infants. The audit records every duplicate group, content hash, removed filename and quality failure. The exact meaning of capture indices is not assumed to be a known anatomical site.

ImageNet pretrained EfficientNetB0 weights are downloaded through torchvision. They are used as a labelled source of pretrained visual representations, not as neonatal training or validation examples. Early layers are frozen in the partially fine-tuned experiment.

## Rebuild from the original source

Run from the project root with the documented Python environment:

```sh
python run.py v4.download --out data/NeoJaundice.zip
python run.py v4.prepare --data data/NeoJaundice.zip --out rebuilt/features
python run.py v4.extract --features rebuilt/features --threads 2
python run.py v4.train --features rebuilt/features --out rebuilt/seed0 --seed 0
python run.py v4.finetune --features rebuilt/features --out rebuilt/cnn_mean_seed0 --seed 0 --epochs 25 --threads 2
```

The CNN command generates frozen maps when absent. Keep sufficient disk space for the source archive, crop cache, maps and model artifacts. Do not run preparation over an existing feature-cache directory. The recorded archive checksum refers to the reviewed dataset version; if the upstream record changes, investigate that change before comparing results.
