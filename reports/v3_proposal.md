# Neonatal Jaundice — v3 Proposal: Better Architecture + Explainability

> **Update (final v3, 3 seeds × 5 folds):**
>
> | Model | R² per baby | MAE per baby (mg/dL) |
> |---|---|---|
> | v3, photo + clinical | 0.70 ± 0.02 | 2.18 ± 0.10 |
> | v3, photo only | 0.68 ± 0.01 | 2.25 ± 0.02 |
>
> - The single-run 0.71 below was a favourable seed.
> - Photo disagreement turned out **not** to predict error, so the patient card uses the CV Bland-Altman limits as its 95% range instead.
> - See the README for the final pipeline.

*2 Dec 2026. All numbers are from GPU runs on t3 (RTX 3080 Ti) and t7 (RTX 4090). Experiment scripts are in `experiments/`; raw results are in `reports/results/`; figures in `reports/figures/`. The production pipeline is `v3/`.*

## 0. How everything was evaluated
- **Data:** 2,205 photos from 743 babies. The 30 exact-duplicate photos were removed: same-baby copies dropped, and every copy shared between two different babies dropped.
- **`Treatment` is never an input.** It encodes the answer exactly (Treatment = 1 ⇔ bilirubin ≥ 13).
- **5-fold cross-validation, grouped by baby:** every baby is tested exactly once, and never by a model that saw any of their photos.
- **Two kinds of score:**
  - per photo;
  - **per baby** (the average of their photos). This is what matters for screening.
- **Risk class (Low < 12, Medium 12–15, High > 15) comes from the predicted bilirubin**, not from a separate classification output.

## 1. Results

| Model | R² per photo | R² per baby | MAE per baby (mg/dL) | Macro-F1 (risk) |
|---|---|---|---|---|
| Repo v2 as published (with `Treatment`, single split) | 0.63 | 0.63 | 2.61 | 0.57 |
| **Repo v2 without the leak (the honest current best)** | **0.32** | **0.33** | **3.40** | 0.41 |
| Frozen EfficientNetB0 features + ridge | 0.52 | 0.60 | 2.64 | 0.49 |
| Frozen ResNet50 features + ridge | 0.53 | 0.63 | 2.52 | 0.55 |
| 12 card-corrected colour values + clinical (gradient-boosted trees) | 0.60 | 0.66 | 2.35 | 0.56 |
| Small 2D CNN (from scratch) + clinical | 0.59 | 0.66 | 2.39 | 0.53 |
| EfficientNetB0 fine-tuned, **photo only** | 0.60 | 0.68 | 2.30 | 0.56 |
| **EfficientNetB0 fine-tuned + clinical (proposed v3)** | **0.65** | **0.71** | **2.18** | **0.60** |
| Average of v3 and the colour model | 0.67 | 0.71 | 2.17 | — |

- **Goal 1 is met.** v3 more than doubles the honest R² of v2 (0.33 → 0.71) and cuts the error by about 1.2 mg/dL.
- **It matches v2's published (leaky) score without the leak.** v3 reaches the R² that v2 only got by being given the answer.
- **The synopsis's comparison now exists:**

  | Inputs | R² per baby |
  |---|---|
  | Clinical only | 0.34 |
  | Photo only | 0.68 |
  | Combined (fusion) | 0.71 |

## 2. Proposed v3 pipeline
1. **Card-aware preprocessing.** This replaces v2's HSV skin mask, which also picked up red and magenta card patches: 18–46% of its "skin" pixels were card.
   - Detect the skin window inside the card (region growing from the image centre).
   - Crop it with a 12% margin.
   - **White-balance against the card's white paper** (per-channel gains). This alone raised the yellowness–bilirubin correlation from 0.50 to 0.58.
2. **Photo branch:** EfficientNetB0 pretrained on ImageNet, fine-tuned on the 160 px skin crop.
   - Two-stage training: 15 epochs with the backbone frozen, then fine-tuning with the BatchNorm layers kept frozen.
   - **Geometric augmentation only** (flips, rotation, zoom). Never jitter colour: colour is the signal.
3. **Clinical branch:** gestational age, postnatal age in days, weight and sex, standardised using training-fold statistics only. Feeds a Dense(32) layer.
4. **Fusion:** the two branches are joined, then Dense(64) → a single bilirubin output, trained with Huber loss and AdamW, using half-precision arithmetic.
5. **Per-baby prediction:** the average of the baby's photo predictions, with risk class read off at 12 and 15.

## 3. Next improvements to try (ranked by expected gain per GPU-hour)
1. **Full colour-card correction.** Fit a 3×3 colour-correction matrix from all the patches (greys plus the 6 colours), not just the white paper. White alone was worth +0.08 R² on the colour model.
2. **Explicit colour branch.** Feed the 12 corrected Lab values as a third input. Averaging v3 with the colour model already gave a small gain; a learned version should gain more.
3. **Model that looks at all of a baby's photos together**, with attention pooling over the photos, instead of averaging predictions afterwards.
4. **Larger backbones at native resolution:** EfficientNetV2-S or ConvNeXt-Tiny at about 224 px. The 4090 on `t7` does 5 folds of EfficientNetB0 in about 22 minutes.
5. **Loss that respects the risk cut-offs** at 12 and 15. The Medium group is still the weakest (macro-F1 0.60).
6. **3 seeds × 5 folds**, to report mean ± standard deviation for the final paper.

## 4. Explainability: what works for this task (measured on held-out babies)

| Method | Result | Verdict |
|---|---|---|
| **Yellowness test** (shift the photo's b*, L* or a* and re-predict) | b* +10 → +4.0 mg/dL; b* −10 → −6.0. L* and a* change the prediction by at most 1.4 | **Primary explanation.** Shows the model reads skin yellowness, the clinical basis of jaundice, and not brightness or redness. Also works for a single patient. |
| **Photo vs clinical contribution** (blank one input at a time) | MAE 2.47 full → 3.78 without the photo, 3.40 without clinical data | Show for every prediction: "x% from the photo, y% from clinical data". |
| **Clinical value importance** (shuffle one value, measure the error increase; SHAP for per-patient plots) | Age in days +0.37 mg/dL; gestational age, weight and sex ≈ 0.03 | Matches clinical knowledge: bilirubin peaks around days 3–5. |
| **Grad-CAM** (implemented, last conv layer) | Heat sits on the image corners and borders, in the same place on every photo | **Not informative on its own.** Jaundice is a whole-skin colour change, so a uniform skin crop has nothing to localise. Keep it only as a supporting check. |
| Uncertainty: spread of a baby's photo predictions, plus Monte Carlo dropout | not run yet | Recommended: flag "low confidence, retake photo or do a blood test". |
| Bland-Altman plot and calibration curve against the blood test | not run yet | Standard clinical-agreement figures; reviewers expect them. |

**How to make Grad-CAM useful in the final version:**
- Run it on the **whole card photo**, to show the model ignores the card and glare and looks through the window.
- Or use **Score-CAM or occlusion maps**, which suffer less from the corner artefact.
- Present it as a **sanity check**, with the yellowness test as the headline explanation.

## 5. Compute
- **t7 (RTX 4090, 24 GB):** fastest. Use it for the main runs. Its pip cache made the TensorFlow install take about 1 minute.
- **t3 (RTX 3080 Ti, 12 GB):** about 8.5 GB usable because of a resident process. Good for one secondary job at a time.
- **Kaggle:** use it for the final reproducible notebook (T4/P100 GPUs). Upload the dataset as a private Kaggle dataset.
- **Do not train on the Mac** (8 GB RAM, nearly full disk).
