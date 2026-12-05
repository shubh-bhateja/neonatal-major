# Implementation alignment with the SRS

| Requirement | Delivered implementation | Scope and remaining work |
|---|---|---|
| Image acquisition | Public NeoJaundice archive download with checksum | No newly collected clinical cohort |
| Card calibration | Skin-window detection and white-reference gains | One dataset/card design; heuristic quality checks |
| ROI extraction | Deterministic crop with quality flags | No claim of universally valid segmentation |
| Colour representation | RGB, CIE Lab, circular hue, saturation, YCrCb, chromaticity and ratios | Features are predictors, not a physical bilirubin measurement |
| Clinical branch | Gestational age, postnatal age, weight, sex | No target-derived Treatment input; clinical metadata available at prediction time |
| Neural multimodal learning | EfficientNet features, learned image and clinical branches, colour branch, regression | Frozen and partially fine-tuned variants have separate results |
| Explainable AI | Held-out permutation, modality ablation, Lab sensitivity, CNN Grad-CAM and integrated gradients | Explanations do not prove clinical causation |
| Continuous prediction | TSB regression in mg/dL | High-TSB error explicitly reported |
| Uncertainty | Separate-calibration split-conformal intervals | Marginal coverage assumption; not individual certainty or OOD guarantee |
| Risk classification | Research referral benchmark at TSB >15; experimental numeric bands <12, 12–15, >15 | Fixed bins are not treatment thresholds; no AAP decision engine without sufficient inputs |
| UI | Local browser upload form and results | Research demo, not a secured hospital deployment |
| API | Local `/predict` multipart endpoint and `/health` | No public hosting, hospital integration, or production authentication |
| Storage | Versioned files, models, manifests and reports | No patient-record database; uploads discarded |
| Validation | Grouped outer CV, inner selection, held-out calibration, repeated partitions | No external validation |
| Response time | Local API smoke-test latency is recorded in verification evidence | No blanket guarantee of SRS 2–5 seconds |
| Security and privacy | Localhost default, upload-size limit, temporary files, input checks | Production security review and clinical governance remain future work |

The SRS should describe the implemented EfficientNet family rather than claiming the old 1D-CNN is the final architecture. Separate the software acceptance criteria from clinical performance hypotheses. Label the public dataset's population, acquisition conditions, units and licence explicitly. Provide full literature citations rather than generic reference categories.
