# Full audit and roadmap (3 December 2026)

What we checked, what was wrong, what holds up, what the literature says, and what to do next. Every number here comes from a file in `reports/` or from a script in `experiments/audit/`.

## 1. Verdict in one paragraph
**The v3 headline result is honest:** per-baby R² 0.70 ± 0.02 and MAE 2.18, with a 3-seed ensemble at R² 0.714 (95% CI 0.67–0.75). An independent code review found no path where test babies influence training, scaling, early stopping, calibration or the referral threshold.

What was wrong is narrower, and is now fixed or reworded:
- **Two explainability bugs:**
  - the Lab colour counterfactual used OpenCV's 8-bit units and truncation;
  - the patient card's "clinical only" number used the baby's own skin colour.
- **Overstated uncertainty:** all seeds shared the same folds.
- **Several documentation numbers had no results file behind them.**

**The bigger finding is about the ceiling.** The model's predictions for a baby's photos already agree closely with each other (ICC 0.89), and a simple colour-statistics model matches the CNN at r = 0.94. Any approach built on average skin colour is therefore near its limit (R² ≈ 0.75). Further gains have to come from **new information or a better training objective**, not from a bigger network or more photos of the same kind. The one change that clearly helped is a training objective: **label-density weighting (LDS) calls 8 more points of High-risk babies High at no cost to accuracy** (§5).

## 2. Data audit

| Check | Result | Consequence |
|---|---|---|
| What is `Treatment`? | The dataset's source paper (MedFMC, *Scientific Data* 2023) publishes NeoJaundice with a **binary label at 12.9 mg/dL**. `Treatment` equals TSB ≥ 13 exactly. It is that derived label, not a phototherapy record. | Never use it as an input: clinical + Treatment alone gives R² 0.77 with no photo. "Did the baby have phototherapy?" cannot be analysed with this data. |
| Hidden near-duplicates | Perceptual hash (dHash, whole image and centre) at thresholds 0–20 finds **only** the 24 exact MD5 pairs already removed. The nearest neighbour of a photo is from the same baby only 2.4% of the time. | Deduplication was complete. |
| Can the card itself predict TSB (lighting, ward or camera confound)? | Colour statistics of the card ring alone: photo R² −0.01, baby R² 0.10. File size: ≈ 0. EXIF: stripped. | No meaningful confound from the card or capture conditions. |
| The 3 photos per baby | The source paper says the photos are of the **head, face and chest**. Photo 1 is darker (L 133 vs 141–143) and often shows creased skin. Per-position accuracy is similar (R² 0.61 / 0.64 / 0.63). | Site differences are small. A site indicator is not a priority. |
| Photo-to-photo noise | Raw centre b* varies a lot within a baby (SD 3.6 vs 4.7 between babies). The **model's** predictions are consistent (ICC 0.89). | With unlimited photos per baby, R² would rise only from 0.72 to ≈ 0.75. |
| Age dominates the label | Mean TSB is 3.4 at day 0–1, 10.1 at days 1–3, 13.9 at days 3–7. Age alone: **R² 0.42**. | The honest baseline to beat is 0.42, not 0. v3 adds +0.29. A fixed 12/15 risk cut-off ignores age, which is clinically wrong (see §5). |
| Label oddities | 30 babies have TSB < 2 (mostly day 0–0.5, plausible). One baby has TSB 0.0. 2 babies have no age (imputed). Weight and GA are in plausible ranges. | No action needed. Treat TSB 0.0 as suspicious. |
| ID order | Patient ID correlates with age (ρ −0.26) and GA (−0.22), but **not** with TSB (−0.04). | Later recruitment skews younger. No label drift. |

## 3. Code audit
An independent reviewer read every file. I verified the important items myself.

**Correct:**
- deduplication happens before the folds;
- the scaler and imputation are fit on the training babies only;
- early stopping uses a validation split of training babies, inside the fold;
- all calibration is cross-fitted;
- EfficientNet receives RGB in [0, 255], as it expects, and colour order is the same in training and inference;
- augmentation is off at inference;
- BatchNorm is frozen in stage 2;
- every metric was recomputed from the held-out prediction files and matches.

**Fixed now:**
1. **Colour counterfactual** (`explain.py shift_lab`): it shifted OpenCV 8-bit Lab, where 10 units of L is only 3.9 real L* units, and truncated to integers. It now shifts real CIE Lab, rounds, and uses the round-tripped image as its baseline. Verified: a +10 b* shift moves b* by +9.98 and leaves the other channels within 0.1. **The yellowness figures need re-running.** The earlier claim that "lightness barely matters" was understated about 2.5×.
2. **Patient card "clinical only"**: it replaced the photo with *the baby's own* average colour, so the yellowness signal leaked in. It now uses the population mean colour, saved by `explain.py report`.
3. **Silent fallbacks**: the card now warns when the skin window or white reference was not found.
4. **Documentation numbers**:
   - clinical-only is now 0.40 / 3.08 on the v3 folds (was 0.34 / 3.24 from the pre-dedup study);
   - "6 photos" is now "6 duplicate pairs (12 photos)";
   - "~363" is now 356;
   - "Trained on all 743" now notes the 10% early-stopping split;
   - "~1,500 training babies" in the .docx should read "~1,500 training photos (~535 babies)". The .docx was not regenerated because it was edited outside this session.

**Still open:**
- **Seed variance was understated.** All runs used the same `GroupKFold` folds, so ±0.02 hides fold luck. A baby-level bootstrap gives a 95% CI of [0.67, 0.75] for the ensemble. Report bootstrap CIs from now on.
- **The referral threshold (11.8) and the 95% range were measured on the CV fold models, not the deployed `final` model.** Deploy the 5 fold models as an ensemble, or re-validate.
- **Architecture was chosen on the same folds it is reported on.** The bias is mild, since the gap to the next model is large, but a final paper needs nested CV or a held-out test set.
- **Grad-CAM:** the last feature map is 5×5 at 160 px, and cubic upsampling produces the corner pattern. Use an earlier layer or drop Grad-CAM.

## 4. Where we stand against the literature
| Work | Data / protocol | Result | Comparable? |
|---|---|---|---|
| **MedFMC** (source paper, *Sci Data* 2023) | NeoJaundice, binary at 12.9, **patient split**, 20% train / 80% test | AUC 0.79–0.83 (EfficientNet-B4 0.829) | **Yes.** Under the same 20/80 protocol, our card-corrected **colour model reaches AUC 0.86 ± 0.01** (10 repeats, per baby). With 5-fold CV, v3 reaches 0.885 at 12.9. |
| Makhloughi, *Sci Rep* 2025 | NeoJaundice, 70/10/20 split **by image** | R² 0.91 | No: babies' photos are probably split across sets. |
| Taha et al., *Computers* 2026 | NeoJaundice, augmentation **before** splitting | R² 0.965, AUC 0.986 | No: almost certainly leaked. |
| BiliSG (JAMA Netw Open 2024), Picterus (2025), app meta-analysis (2023) | Smartphone apps, prospective | r 0.84 / ρ 0.68 / pooled r 0.77. Picterus limits about −7.6 to +5.9 and under-estimates high TSB by about 5. | Our r = 0.85 and limits −5.7 to +5.2 are at the level of commercial apps. **The high-TSB under-estimate is seen in the field too.** |
| Transcutaneous meters (Pediatrics 2023 meta-analysis) | Device | Limits about ±2.5 mg/dL | That is the realistic target; we are about 2× wider. |

**Takeaway:** our protocol is the most careful one published on this dataset. The papers with far higher scores on NeoJaundice almost certainly leaked data. We beat the source paper's benchmark under its own protocol. Write this up.

## 5. Experiments run during this audit
All use the v3 folds, per baby.

| Experiment | Question | Result | Decision |
|---|---|---|---|
| Colour correction: none / white chroma (v3) / white + exposure / grey-ladder affine / full colour matrix from all card patches | Does a fuller card correction help? (our previous #1 next step) | b*–TSB ρ: 0.51 / 0.58 / **0.61** / 0.58 / 0.60. Colour + clinical R²: 0.64 / 0.69 / **0.69** / 0.64 / 0.66 | **No.** Patch-based matrices are noisier; white + exposure is equal or slightly better. Dropped as a priority. |
| Deep model + colour-statistics model blend | Complementary? | Correlation 0.94. Blend R² 0.721 vs 0.714 (gain CI −0.005 to +0.019) | Not worth a second model. |
| **Label-density-weighted loss (LDS, deep imbalanced regression)** | Can we fix compression without the R² loss that de-shrinking caused? | Seed 0: R² 0.693, slope **0.73** (vs 0.67–0.69), High called High **50%** (vs 37–42%), error above 18 **−4.1** (vs −4.6 to −4.9). Seed 1: R² 0.704, slope 0.71, High called High 45%. **2-seed ensembles, paired bootstrap against the baseline's seeds 0+1:** High called High **+8 points (95% CI +3 to +13)**, error above 18 **+0.49 (CI +0.33 to +0.67)**, R² +0.003 (CI −0.006 to +0.011), MAE −0.03 (CI −0.07 to +0.01). | **Adopt.** The first change that reduces compression with no cost to accuracy. It does not remove compression (slope 0.72 vs 0.68), so the referral rule stays. |
| EfficientNetV2-S at 224 px | Bigger backbone, native resolution | Seed 0: R² 0.717, MAE 2.13, High called High 47%. Inside the baseline's seed range (0.674–0.716). | Not pursued: the colour-ceiling analysis caps the realistic gain at about +0.01, and it costs about 2–3× the training time of B0 at 160 px. |
| ConvNeXt-Tiny at 224 px | Different architecture family | Stopped after 3 of 5 folds: another job took over the GPU and each step slowed to about 5 minutes. Per-photo MAE on folds 0–2: 2.31 / 2.43 / 2.60 (mean 2.45), against 2.47 for the baseline seeds on the same folds. About 3× slower to train. | No gain so far, at triple the cost. Not pursued. |

## 6. Roadmap, ranked by expected value

**A. Do now (days, low risk)**
1. **Re-run `explain.py report` with the fixed counterfactual** and regenerate the yellowness figure and patient card. Update the README and .docx text.
2. **Report with bootstrap CIs and repeated, shuffled-fold CV** instead of ± over seeds on fixed folds.
3. **Deploy the 5-fold (× seeds) ensemble** instead of the single `final` model. The referral threshold and 95% range then apply as measured, and seed averaging is worth about +0.01 R² for free.
4. **Retrain v3 with the LDS loss** (`train.py --lds`, 3 seeds + final). Confirmed on 2 seeds: +8 points of High-risk babies called High, no accuracy cost. Then re-run `calibrate.py`: the referral threshold will move up and specificity should improve.

**B. Improve the clinical framing (high impact on how the work is judged)**
5. **Age-aware risk instead of fixed 12/15 cut-offs.** AAP 2022 thresholds depend on age in hours and GA, and our labels show TSB rising 4× between day 0 and day 5. Predict TSB, then compare it with the age- and GA-specific phototherapy threshold: "distance to threshold" is the clinically meaningful quantity. Age is given in days, so treat it as an interval.
6. **Report like a device paper:** Pearson r, Bland-Altman, sensitivity and specificity at 12.9 (MedFMC) and at the AAP threshold, and the MedFMC 20/80 protocol for direct comparison.

**C. New information (the only route past the ≈ 0.75 ceiling)**
7. **Ranking and contrastive regularisers** (RankSim, Rank-N-Contrast, ConR). They target compressed predictions and the poorly separated 12–15 band directly. This is a cheap training change.
8. **Multi-instance model over a baby's 3 site photos** (attention-MIL), so the model can weight head, face and chest per baby. Expected gain is small (≤ +0.03, from the ICC analysis), but it is principled.
9. **Physically motivated inputs:** bilirubin absorbs at 450–460 nm, so add calibrated b*, blue/green ratio and yellowness index as an explicit input branch. Cheap, and it makes the explanations clearer.
10. **External validation** (Picterus/BiliCam-style data, or the Benha set used by Taha et al. 2026) before any generalisation claim. A single Chinese population limits skin-tone generalisation.
11. **Data collection, if possible:** sclera photos (neoSCB-style), flash-on/flash-off pairs (ambient subtraction), and the exact photo-to-blood-draw interval. These add information that skin colour under room light cannot give.

**D. Not worth it now (with evidence)**
- Full colour-matrix card correction (tested: no gain).
- Ensembling with colour statistics (tested: correlation 0.94).
- More photos per baby of the same kind (ICC: at most +0.03).
- DINOv2/CLIP features: they are trained to ignore colour shifts (colour-jitter invariance), which is exactly our signal.
- Post-hoc de-shrinking (it costs 0.13 R², as expected, because compression here is regression to the mean).

## 7. Files
- `experiments/audit/`: `audit_data.py` (EXIF, near-duplicates, card confound, labels), `color_audit.py` (colour-correction comparison), `blend.py`, `backfill.py`, `compare_exp.py`.
- `reports/results/baselines_backfill.json` (clinical, age and Treatment baselines on v3 folds), `reports/results/audit/`.
- New training options: `train.py --backbone {b0,v2s,convnext_t} --lds`, `V3_IMG=224`.
