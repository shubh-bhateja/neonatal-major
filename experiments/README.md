# Experiments behind the v3 proposal

Scripts used to compare architectures under one leak-free protocol (see `reports/v3_proposal.md`):
the 30 duplicate photos are dropped, `Treatment` is never an input, and 5-fold CV is grouped by baby.

They expect this layout (override the root with `ROOT=/path`):
```
$ROOT/data/   chd_jaundice_published_2.csv, images/
$ROOT/cache/  (created)
$ROOT/logs/   (created)
```

| Script | Purpose |
|---|---|
| `build_cache.py` | Dedupe, skin-window detection, card white-balance → `cache/meta.pkl`, `cache/crops_wb/` |
| `v2_honest.py treat\|notreat dedupe\|nodedupe` | Faithful re-run of `development/multimodal_fusion_v2.ipynb`, with switches for `Treatment` and dedupe |
| `feats.py` | Frozen ImageNet features (EfficientNetB0, ResNet50) |
| `probe.py colour\|frozen\|cnn\|effb0\|effb0_img` | CV probes; results in `reports/results/cv_results.jsonl` |
| `xai.py cnn\|effb0` | Grad-CAM, yellowness test, clinical importance, photo vs clinical contribution |

GPU scripts import `gpu.py`, which caps GPU memory through `GPU_MEM_MB` (default 3800) so jobs can share a card.
