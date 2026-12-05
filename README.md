# Neonatal jaundice: reproducible multimodal research prototype

GitHub repository: https://github.com/shubh-bhateja/neonatal-major

**Full runnable package:** download the ZIP from the [v4.0.0 release](https://github.com/shubh-bhateja/neonatal-major/releases/tag/v4.0.0). Git contains the source, reports and prediction records; trained models, cached neural features, pretrained weights and the original-code ZIP are included in the release asset. Extract the whole package before running the application or reproducing experiments. The Developer folder already contains these artifacts.

This release extends the original minor project with patient-level validation, partially fine-tuned CNNs, clinical and colour features, calibrated uncertainty, explainability, and a local research application. All reported results are measured on public NeoJaundice data. No hospital data or external clinical validation was available.

**Start with [`results/report/index.html`](results/report/index.html)** for the complete experiment report. Open that file locally after extracting the whole folder. The source revision is `3ce8b79e19f51dbc45a46da84f12f632c9569eb5`; its exact repository backup is in `backups/original_repository.zip`. Historical notebooks and reports retain their original results; new results are exclusively in `results/`.

## Main result

The fixed 50:50 CNN/boosting ensemble achieved **MAE 2.101 mg/dL, RMSE 2.746 mg/dL, and R² 0.723**, averaged across three five-fold patient partitions. Its observed research-referral sensitivity was **95.9%** and specificity **52.6%**, for measured **TSB >15 mg/dL**. Sensitivity is not overall accuracy. Nominal 95% split-conformal intervals covered **94.9%**, with mean width **10.74 mg/dL**.

These results are a modest improvement, not a claim of near-perfect screening. The ensemble missed 5, 9, and 10 of 196 above-threshold infants in the three partitions; these are overlapping evaluations of the same cohort, not independent cohorts. For true TSB >18, mean underestimation was approximately 3.8 mg/dL. The highest missed TSB was 19.2 mg/dL. The wide intervals and high-TSB errors limit clinical interpretation.

The public dataset contains 745 infants and 2,235 photographs before exact duplicate auditing; the analysis uses 743 infants and 2,205 photographs. Each infant contributes one outcome. Failed heuristic image-quality cases remain in primary validation. The target-derived `Treatment` column is never a predictor. A research threshold or a predicted numeric TSB band is not an age-specific treatment decision.

## Run the delivered application

Use Python 3.11 in a fresh virtual environment. The pinned runtime was tested on macOS CPU; CPU numerical differences across platforms are possible.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python run.py v4.app
```

Open the localhost address printed by the server. Upload 1–3 reference-card photographs in capture order and enter gestational age in weeks, postnatal age in days, weight in grams, and sex. Failed-quality images are rejected by default. The app stores uploads only temporarily and exposes `/health` and `/predict`. It is a local demo without production authentication or hospital integration.

The default model is the conventional seed-0 fold-0 ensemble. It was fitted on that fold's proper-training patients and calibrated separately; it is not a model trained on all 743 infants. The CV report evaluates the training procedure across held-out folds, not an independently tested all-data deployment model. `results/deployment/` contains a separate colour/clinical reference demo; do not equate its fitted performance with the CV results.

A reproducible **held-out** example uses infant 0003 (measured TSB 3.9 mg/dL), excluded from both components' seed-0 fold-2 fitting and calibration:

```sh
python run.py v4.predict --model results/ensemble_seed0/fold2 \
  --photos examples/NeoJaundice/images/0003-1.jpg examples/NeoJaundice/images/0003-2.jpg examples/NeoJaundice/images/0003-3.jpg \
  --ga 40 --age 5.2 --weight 3280 --sex F
```

Use `run.py` for module commands: it supplies the bundled OpenMP library path needed by XGBoost on macOS. Bundled neural weights allow inference without downloading another pretrained model. Load only trusted model files: joblib/pickle artifacts can execute code.

## Evidence and variants

- `results/report/`: all completed run metrics, repeated-partition summaries, comparisons and diagnostic plots.
- `results/verification.json`: independent split-disjointness and metric-recalculation checks for each completed run.
- `results/test_results.txt`: final automated tests, including raw-photo predictions matching saved held-out predictions.
- Every experiment folder: full out-of-fold predictions, per-fold patient manifests, model artifacts, tuning/epoch histories where applicable, and metrics with subgroup counts.
- `results/screening_metrics.csv`: sensitivity, specificity, precision, NPV, accuracy, F1 and experimental numeric-band metrics. These endpoints are distinct.
- `results/xai_fusion/` and `results/xai_boosted/`: held-out grouped permutation importance.
- `results/xai_cnn/`: coarse-resolution Grad-CAM and integrated gradients for a held-out infant, including completeness error.
- `results/xai_example/`: synthetic Lab colour sensitivity with a consistent round-trip baseline.
- `backups/incomplete_attempts/`: explicitly incomplete exploratory attempts, excluded from all complete-result tables.

Variants include age-only, clinical-only, image-colour-only, colour/clinical fusion, multiple capture slots, training-only label-density weighting, boosted trees, spline regression, frozen EfficientNet features, learned neural fusion, partially fine-tuned CNN mean pooling, attention pooling, CNN label-density weighting, and a fixed ensemble. Underperforming variants are retained. Capture-slot features do not assume unverified anatomical identities.

## Reproduce

```sh
python run.py pytest tests -q
python run.py v4.audit_results --results results --out results/verification.json
# Retrain classical/frozen-neural variants into a new directory:
sh reproduce.sh
# Include all CNN variants and fixed ensembles:
RUN_CNN=1 sh reproduce.sh
```

`PYTHON` and `DEST` may override the interpreter and output directory. The full run is substantial; no fixed completion time is promised. The release includes derived features and frozen neural maps for reproducibility. Full raw photos/crops are not duplicated in this folder; source retrieval and fresh preprocessing are documented in [`DATA_SOURCE.md`](DATA_SOURCE.md). Use a fresh preprocessing destination to avoid mixing caches with different row orders. The source archive checksum and feature-cache metadata hashes are recorded.

After adding complete runs under `results/`, regenerate standardized subgroup metrics and the report:

```sh
python run.py v4.enrich_results --results results
python run.py v4.report --results results --out results/report
```

## Research interpretation and paper direction

The proper-training, inner-validation, calibration, and outer-test patient sets are separate. Inner validation selects hyperparameters or epochs, then training and validation are combined for refitting. Calibration patients set prediction intervals and referral thresholds. Outer-test patients evaluate those choices. Bootstrap intervals condition on saved predictions; repeated-partition SD is not a confidence interval.

The final choice of architecture followed comparisons on this same public dataset. Consequently the headline result remains exploratory, even though each individual fit respects its held-out patients. No external population, device, hospital, or skin-tone fairness claim is established. Explainability shows model reliance and sensitivity, not physiological causality. No image-derived estimate should be used here to rule out jaundice or select treatment.

A defensible paper contribution is a transparent, calibration-aware comparison of multimodal methods under patient-independent validation, including failure analysis and reproducible code. A strong journal claim requires more than a higher internal R²: an independent cohort or genuinely independent public dataset would materially strengthen the evidence. Further tuning this same dataset cannot substitute for that evidence.

See [`docs/RESEARCH_PROTOCOL.md`](docs/RESEARCH_PROTOCOL.md), [`docs/SRS_ALIGNMENT.md`](docs/SRS_ALIGNMENT.md), and [`docs/CHANGES.md`](docs/CHANGES.md). The SRS's conceptual 1D-CNN should be revised to describe the delivered EfficientNet-based model; clinical database/authentication and prospective deployment remain outside this release.
