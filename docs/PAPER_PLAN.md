# From this release to a defensible manuscript

## Proposed framing

“Patient-independent evaluation of multimodal smartphone bilirubin estimation with calibrated uncertainty and explainability on a public neonatal dataset.” This is a working title, not a verified novelty claim. The contribution is an auditable evaluation and failure analysis; the architecture alone is not sufficient novelty.

## What can be supported now

The release supports internal comparisons on a single dataset: whether adding photographs improves over available clinical metadata, how simple interpretable colour features compare with learned features, whether fine-tuning or attention improves error, and how uncertainty and sensitivity trade off against specificity. Report the unsuccessful variants. Treat the fixed ensemble as exploratory because its inclusion followed examining component results, even though its mixing weight was not fitted on held-out labels.

Use patient-level MAE as the main endpoint, with RMSE, R², high-TSB signed error, measured interval coverage and width, and a clearly defined screening endpoint. Present confidence intervals, subgroup denominators, model-training/calibration details and the number of candidates tried. Avoid a single “accuracy” number for the regression task. Experimental numeric-band classification should be labelled separately from clinical risk stratification.

## Recommended manuscript evidence

1. Dataset flow diagram: source counts, duplicates, exclusions, remaining infants, quality flags and exact group splitting.
2. Repeated-partition baseline/ablation table: clinical, colour, fusion, boosted, frozen deep, learned neural, CNN pooling/weighting, ensemble.
3. Calibration and failure figures: agreement, interval coverage versus width, high-TSB errors, false negatives, and subgroup sample sizes.
4. Explainability evidence: held-out permutation importance, retrained modality comparisons, coarse Grad-CAM, integrated-gradient completeness, and controlled colour perturbations. Do not describe an attractive heatmap as proof of correctness.
5. Reproducibility supplement: source checksum, software pins, model and code hashes, patient split manifests, saved OOF predictions, complete hyperparameter/epoch selection records, and negative experiments.

## What is still missing

An independent external cohort or genuinely independent public dataset is the most valuable next evidence. Verify that another dataset does not contain overlapping infants or repackaged NeoJaundice images. It must provide appropriately timed reference bilirubin, acquisition metadata, reuse permission, and enough relevant high-TSB cases to support the intended endpoint. Do not merge incompatible labels or casually call synthetic colour changes an external test.

If hospital access remains unavailable, submit with a clearly bounded public-data/internal-validation claim. A substantial journal may still require external validation; no code change can guarantee acceptance. Ask a neonatal clinician to review the clinical endpoint and interpretation before submission. TRIPOD+AI provides a reporting framework, not a quality certification.

The future protocol should be fixed before seeing new test labels, including the final architecture, acquisition-quality rules, preprocessing, tuning budget, calibration procedure, endpoint and subgroup analyses. Preserve the new test set for that locked analysis. Repeatedly changing models after examining the same test results invalidates its role as independent confirmation.

## Reference anchors

- Dataset and reuse metadata: https://springernature.figshare.com/articles/dataset/22302559
- TRIPOD+AI reporting statement: https://doi.org/10.1136/bmj-2023-078378
- AAP clinical guideline (2022): https://doi.org/10.1542/peds.2022-058859

The fixed TSB >15 mg/dL benchmark in this code is not the AAP age-specific phototherapy threshold. The software does not implement treatment recommendations.
