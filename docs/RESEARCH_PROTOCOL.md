# Research protocol and interpretation

Primary endpoint: patient-level mean absolute error in mg/dL. Secondary endpoints: RMSE, R², signed error above TSB 18 mg/dL, Bland–Altman descriptive limits, interval coverage/width, and referral performance for the research endpoint TSB >15 mg/dL.

All photos from an infant are kept together. Seed 0 uses the legacy grouped outer fold construction for comparability. Seeds 1 and 2 shuffle outer patient groups. Within each outer-training set, 20% is reserved for calibration, then 20% of the remaining proper-training set is used for candidate or epoch selection. The selected model is refitted on the proper-training set before calibration. No preprocessing scaler, target normalization, LDS density, or model selection uses outer-test or calibration labels.

A calibration set can set an empirical referral threshold, but a target sensitivity of 95% is not a guarantee. Report observed sensitivity and its interval. Calibration sets are small, so threshold uncertainty is material. The finite-sample split-conformal quantile provides a marginal coverage construction under exchangeability; it does not establish conditional coverage at high TSB, an individual guarantee, or validity on new cameras/populations.

Patient bootstrap confidence intervals resample the saved OOF predictions and are conditional on those fits. They do not include the full uncertainty of retraining/model selection. Wilson intervals describe binomial endpoints conditional on the fitted procedure and are approximate in pooled CV. Fold results and repeated partitions are therefore also retained.

Do not pool three repeated predictions for the same infant as three independent participants. Do not call the best observed CV model externally validated. Do not compare a literature headline with this result without matching patient splits, target definitions, and aggregation units. Report unsuccessful variants and hyperparameter candidates as well as the selected models.

ImageNet early feature extraction is label-free and can be cached before splitting. Every trainable neonatal model is fit separately within each fold. The deep variant preserves clinical and image branches. The colour-only and clinical-only retrained models quantify modality value more defensibly than replacing one input with zeros.

The source Treatment column equals TSB >=13 in the supplied data and is excluded. It cannot be interpreted as a recorded treatment history. No skin-tone fairness claim is possible without suitable independent annotations and sample sizes. No unmeasured neurotoxicity factors should be assumed absent.

Reporting reference: Collins et al., TRIPOD+AI statement, BMJ 2024, doi:10.1136/bmj-2023-078378. Clinical framing reference: AAP 2022 hyperbilirubinemia guideline for infants >=35 weeks, doi:10.1542/peds.2022-058859. These do not validate this prototype.
