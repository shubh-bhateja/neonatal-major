---
library_name: keras
tags:
- medical-imaging
- neonatal-jaundice
- bilirubin
- efficientnet
- regression
- explainability
---

# NeoJaundice v3: neonatal bilirubin from skin photos + clinical data

Estimates neonatal total serum bilirubin (TSB, mg/dL) from colour-card skin photos plus gestational age, age in days, weight and sex.
Code, training details and the full report: GitHub `shubh-bhateja/neonatal-jaundice-screening`, branch `yash-aggarwal` (`v3/`, `reports/v3_report.docx`).

**Research prototype for screening. Not a medical device and not a replacement for a blood test.**

## Model
- Card-aware preprocessing: find the skin window in the colour-calibration card, crop it, white-balance against the card's white paper (`v3/core.py`).
- EfficientNetB0 (ImageNet, fine-tuned) on a 160×160 crop, fused with a 4-feature clinical MLP; single TSB regression output.
- Risk class read off the prediction: Low < 12, Medium 12–15, High > 15.
- Screening rule (`calibration.json`): recommend a blood test if the prediction is ≥ 11.8 mg/dL.

## Files
| Path | What |
|---|---|
| `final/model.keras`, `final/scaler.json` | Trained on all 743 babies (10% of them held out for early stopping). Use this for new patients. The referral threshold and 95% range were measured on the CV fold models, not on this model. |
| `fold0..4/model.keras`, `scaler.json` | Seed-0 cross-validation models; each never saw its fold's babies. Needed for `explain.py report`. |
| `calibration.json` | Referral threshold, fitted on held-out predictions. |
| `report/summary.json` | Bland-Altman limits used for the patient card's 95% range (required by `explain.py patient`). |
| `report/*.json`, `cv_metrics.json`, `oof.csv` | Seed-0 explainability results, CV metrics and held-out predictions. |

## Results (5-fold CV grouped by baby, 3 seeds, per baby = mean of the baby's photos)
| | R² | MAE (mg/dL) |
|---|---|---|
| v3 photo + clinical | 0.70 ± 0.02 | 2.18 ± 0.10 |
| v3 photo only | 0.68 ± 0.01 | 2.25 ± 0.02 |

- Bland-Altman vs blood TSB: bias −0.20, 95% limits −6.0 to +5.6 mg/dL.
- AUC 0.85 (TSB > 15), 0.89 (TSB > 12). Referral rule: 90% sensitivity, 61% specificity for TSB > 15.

## Usage
Put this repo's files in a run directory (e.g. `outputs/`) and use the code from the GitHub branch:
```bash
hf download AI-Coder-27/neojaundice-v3 --local-dir v3/outputs
cd v3 && python explain.py patient --runs outputs --photos a.jpg b.jpg c.jpg --ga 38 --age 5 --weight 3200 --sex M
```
Requires TensorFlow 2.22 / Keras 3.15 (`v3/requirements.txt`). Photos must show the same colour-calibration card as the NeoJaundice dataset.

## Limitations
- Predictions are compressed: TSB above ~18 is under-estimated by about 4.7 mg/dL.
- About 10% of babies above 15 mg/dL are still missed by the referral rule (some at 19–20).
- Trained on one dataset (NeoJaundice), one card type, one population; no external validation.

## Training data
NeoJaundice: 2,235 photos of 745 babies; after removing duplicates 2,205 photos / 743 babies. The `Treatment` column was excluded because it encodes TSB ≥ 13.

## Authors
Shubh Bhateja, Yash Aggarwal
