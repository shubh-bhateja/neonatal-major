# Neonatal Jaundice Screening — Multi-Modal Deep Learning

Non-invasive estimation of neonatal total serum bilirubin (TSB) from skin photos and clinical parameters, with explainability.

## v3 (current)

**Pipeline:**
- Find the skin window in the colour-calibration card, crop it, and white-balance it against the card's white paper.
- Fine-tune **EfficientNetB0** on the skin crop.
- Fuse it with a **clinical MLP** (gestational age, age in days, weight, sex).
- Predict TSB with a single regression output. The risk class (Low < 12, Medium 12–15, High > 15 mg/dL) is read off the prediction.

### Results
- 5-fold cross-validation, grouped by baby (no baby's photos in both training and test).
- 3 random seeds.
- 2,205 photos / 743 babies after removing duplicates.

| Model | R² per baby | MAE per baby (mg/dL) | R² per photo | Macro-F1 (risk) |
|---|---|---|---|---|
| **v3: photo + clinical** | **0.70 ± 0.02** | **2.18 ± 0.10** | 0.65 | 0.58 |
| v3 photo-only ablation | 0.68 ± 0.01 | 2.25 ± 0.02 | 0.60 | 0.56 |
| Card-corrected colour statistics + clinical (gradient-boosted trees) | 0.66 | 2.35 | 0.60 | 0.56 |
| Clinical only (gradient-boosted trees) | 0.40 | 3.08 | — | — |
| Age in days only (gradient-boosted trees) | 0.42 | 2.99 | — | — |
| **v2, honest re-run** (no `Treatment`, duplicates dropped) | **0.33** | **3.40** | 0.32 | 0.41 |

- "Per baby" is the average of the baby's photos. ± is the standard deviation over the 3 seeds; single seeds vary by up to 0.04 R².
- **The photo carries most of the signal.** Adding clinical data gains +0.02 R² per baby (within seed noise) and +0.05 per photo.
- Rows without ± are single runs:
  - the colour and v2 rows come from `experiments/` (`reports/results/cv_results.jsonl`);
  - clinical-only and age-only use the v3 folds (`reports/results/baselines_backfill.json`).

Bland-Altman against the blood test (held-out babies): bias −0.20 mg/dL, 95% limits of agreement −6.0 to +5.6 mg/dL.

**Full audit and roadmap (Dec 2026):** [reports/audit_and_roadmap.md](reports/audit_and_roadmap.md): data and code audit, literature comparison, experiments (the LDS loss calls +8 points more High-risk babies High at no accuracy cost) and ranked next steps.

### Why v2's published numbers were too high
- **`Treatment` leaks the label.** In this dataset Treatment = 1 exactly when TSB ≥ 13 mg/dL. Using it as an input hands the model the answer: clinical values + `Treatment` alone reach R² 0.77 with no photo. v2 re-run: R² 0.63 as published, 0.33 with `Treatment` removed and duplicates dropped (single 150-baby test split each, so only roughly comparable).
- **30 duplicate photos.**
  - 18 pairs are copies within one baby.
  - 6 duplicate pairs (12 photos) span *different* babies with different TSB labels: 0012↔0013 (all 3 photos), 0101↔0102, 0278↔0279, 0834↔0835.
  - v3 drops one copy of each within-baby duplicate and every cross-baby copy.
- **v2's skin mask picked up the card.** Its HSV mask kept the red and magenta card patches: 18–46% of its "skin" pixels were card.

### Run it
GPU recommended. Tested on an RTX 3080 Ti / 4070 / 4090 with Python 3.12.

```bash
pip install -r v3/requirements.txt
```

```bash
cd v3
```

```bash
python train.py --data ../NeoJaundice --cache ../NeoJaundice/cache --out outputs --final
```

```bash
python explain.py report --data ../NeoJaundice --cache ../NeoJaundice/cache --runs outputs
```

```bash
python calibrate.py --runs outputs outputs_s1 outputs_s2 --save outputs
```

```bash
python explain.py patient --runs outputs --photos a.jpg b.jpg c.jpg --ga 38 --age 5 --weight 3200 --sex M
```

**Trained weights** (private, ask for access): [AI-Coder-27/neojaundice-v3](https://huggingface.co/AI-Coder-27/neojaundice-v3) on Hugging Face: the final model, the seed-0 fold models, scalers, `calibration.json` and the report JSONs. Download them into `v3/outputs` to run `explain.py patient` or `explain.py report` without training:

```bash
hf download AI-Coder-27/neojaundice-v3 --local-dir v3/outputs
```

`calibrate.py` takes one run directory per seed (`train.py --seed 1 --out outputs_s1`, and so on). A single run also works.

- `train.py` writes:
  - `outputs/cv_metrics.json` and `outputs/oof.csv`, the held-out prediction for every photo;
  - one model per fold;
  - with `--final`, a model trained on all babies, used for new patients.
- Add `--seed N` for repeat runs, `--no-clin` for the photo-only ablation, and `--gpu-mem MB` to share a GPU.
- Expected data layout: `NeoJaundice/chd_jaundice_published_2.csv` and `NeoJaundice/images/*.jpg`.

### Explainability (`explain.py`)
Everything in `report` is computed on held-out babies: each fold's model explains only the babies it never saw.

| Output | What it shows | Finding |
|---|---|---|
| `yellowness.png/json` | Counterfactual: shift the skin's Lab b* (yellow), L* (lightness) or a* (red) and re-predict | b* +10 → +3.9 mg/dL, b* −10 → −5.2. L* and a* change the prediction by about 1 or less. **The model reads yellowness, the clinical sign of jaundice.** |
| `modality.json` | Error with the photo replaced by average skin, or the clinical values set to the training mean | MAE 2.49 full → 3.69 without the photo, 3.15 without clinical. Both inputs carry information. |
| `clinical.json` | Permutation importance of each clinical value | Age in days dominates (+0.54 mg/dL MAE when shuffled), matching the physiological peak around days 3–5. GA, weight and sex are ≤ 0.03. |
| `agreement.png` | Scatter, Bland-Altman and risk confusion matrix | See Limitations. |
| `uncertainty.json` | Does disagreement between a baby's photos predict the error? | **No** (Spearman 0.04), so it is not used as a confidence signal. |
| `gradcam.png` | Grad-CAM on the last conv layer | **A supporting check only.** Jaundice is a whole-skin colour change, so on a uniform skin crop Grad-CAM mostly lights up image corners and edges. Change the layer with `--cam-layer`. |

`patient` produces a card (PNG + JSON) for one baby:
- the prediction per photo and overall;
- a 95% range for the blood TSB, from the CV Bland-Altman limits;
- the risk class, and the **screening decision** ("blood test recommended") from the referral rule below;
- photo-only vs clinical-only predictions;
- how much each clinical value moved the prediction;
- the baby's yellowness response;
- Grad-CAM per photo.

Example: [reports/figures/v3/patient_card_example.png](reports/figures/v3/patient_card_example.png).

### Recalibration and screening rule (`calibrate.py`)
**The problem.** v3's predictions are compressed toward the middle:
- the slope of predicted vs true TSB is about 0.68;
- babies above 18 mg/dL come out about 4.7 too low;
- babies below 5 come out about 1.2 too high;
- with the plain 12/15 cut-offs, only **39% of High-risk (> 15) babies are called High**.

**How the options were compared.** Every option is **cross-fitted**: the correction for each CV fold is learned only from the other folds' babies. Results are averaged over 3 seeds and computed per baby.

| Option | R² | MAE | High called High | Low called Low | Mean error, TSB > 18 |
|---|---|---|---|---|---|
| None (raw) | 0.70 | 2.18 | 39% | 79% | −4.7 |
| Isotonic recalibration | 0.69 | 2.21 | 50% | 75% | −4.2 |
| De-shrink (inverse regression) | 0.57 | 2.74 | 71% | 74% | −2.6 |
| Raw + re-learned Low/Medium/High cut-offs | 0.70 | 2.18 | 55% | 72% | −4.7 |

- **No calibration fixes both the estimate and the extremes.**
- De-shrinking catches more High-risk babies, but makes the TSB estimate clearly worse (R² 0.70 → 0.57).
- **v3 therefore keeps the raw estimate (the most accurate) and adds a screening rule.** This is standard for transcutaneous bilirubin screening: refer for a blood test when the prediction passes a threshold chosen for high sensitivity.

| Referral rule (cross-fitted) | Sensitivity | Specificity | Babies referred | Missed (of ~196) |
|---|---|---|---|---|
| **TSB > 15, 90% target: refer if pred ≥ 11.8 (default)** | **90%** | **61%** | 52% | 20 |
| TSB > 15, 95% target | 95% | 54% | 59% | 10 |
| TSB > 12, 90% target | 90% | 70% | 58% | 37 (of 356) |

- **How well the prediction separates risk (AUC):** 0.85 for TSB > 15 and 0.89 for TSB > 12.
- **Missed babies can still be high:** the highest missed TSB was about 19–20 mg/dL. The tool is for **screening, not for replacing the blood test**.
- **The trade-off curve:** [reports/figures/v3/referral_curve.png](reports/figures/v3/referral_curve.png).

### Limitations
- **High TSB is under-predicted** (see above). The screening rule compensates for referral decisions, but the displayed TSB value stays too low for very jaundiced babies.
- **The Medium band (12–15) is narrow** compared with the ±6 mg/dL agreement limits, so the risk class is less reliable than the TSB estimate.
- **One dataset.** Not validated on other populations, cameras or cards.

## Repository layout
```
v3/                 production pipeline: core.py (preprocessing, data, model), train.py, explain.py, calibrate.py, requirements.txt
experiments/        scripts behind the architecture comparison (see experiments/README.md)
reports/            v3_proposal.md, results/ (CV metrics, seeds, XAI summaries), figures/
development/        v1/v2 notebooks (v2 = multimodal_fusion_v2.ipynb)
code/               early exploration scripts
NeoJaundice/        chd_jaundice_published_2.csv (+ images/, gitignored)
```

## Legacy v2
- **Input:** a pixel sequence (RGB+HSV) from an HSV skin mask.
- **Model:** a 1D-CNN fused with a clinical MLP that included `Treatment`.
- **Outputs:** regression plus a weighted 3-class head.
- **Evaluation:** a single 70/10/20 split by baby.
- **Published numbers:** 77.3% accuracy, R² 0.61–0.63. Those come from the `Treatment` leak; the honest figure is R² 0.33 (see above).

## Authors
Shubh Bhateja, Yash Aggarwal
