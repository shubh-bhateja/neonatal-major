// Builds reports/v3_report.docx: findings on v2, tests run, defence of the approach, results.
const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, HeadingLevel, AlignmentType,
  WidthType, ShadingType, BorderStyle, LevelFormat, PageBreak, Footer, PageNumber, TableOfContents,
} = require('docx');

const REPO = path.join(__dirname, '..');   // run: npm install docx && node reports/make_report.js
const FIG = path.join(REPO, 'reports/figures/v3');
const OUT = path.join(REPO, 'reports/v3_report.docx');
const W = 9026;                       // A4 text width in DXA with 1" margins
const FONT = 'Arial';

// ---------- helpers ----------
// runs: "plain **bold** plain"
const runs = (s) => s.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map(t =>
  t.startsWith('**') ? new TextRun({ text: t.slice(2, -2), bold: true }) : new TextRun(t));
const P = (s, o = {}) => new Paragraph({ children: runs(s), spacing: { after: 120 }, ...o });
const H1 = (s) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(s)] });
const H2 = (s) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(s)] });
const B = (s, level = 0) => new Paragraph({ numbering: { reference: 'bullets', level }, children: runs(s), spacing: { after: 60 } });
const N = (s) => new Paragraph({ numbering: { reference: 'numbers', level: 0 }, children: runs(s), spacing: { after: 60 } });
const CAP = (s) => new Paragraph({ children: [new TextRun({ text: s, italics: true, size: 18, color: '555555' })],
  alignment: AlignmentType.CENTER, spacing: { after: 200 } });
const IMG = (file, wpx, hpx) => {
  const w = 600, h = Math.round(hpx * w / wpx);
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 },
    children: [new ImageRun({ type: 'png', data: fs.readFileSync(path.join(FIG, file)), transformation: { width: w, height: h } })] });
};
const border = { style: BorderStyle.SINGLE, size: 4, color: 'BFBFBF' };
const borders = { top: border, bottom: border, left: border, right: border };
function T(headers, rows, rel, highlight = []) {
  const tot = rel.reduce((a, b) => a + b, 0);
  const cols = rel.map(r => Math.floor(W * r / tot)); cols[cols.length - 1] = W - cols.slice(0, -1).reduce((a, b) => a + b, 0);
  const cell = (txt, i, head, hl) => new TableCell({
    borders, width: { size: cols[i], type: WidthType.DXA }, margins: { top: 60, bottom: 60, left: 100, right: 100 },
    shading: head ? { fill: '1F3864', type: ShadingType.CLEAR, color: 'auto' } : hl ? { fill: 'E2EFDA', type: ShadingType.CLEAR, color: 'auto' } : undefined,
    children: [new Paragraph({ children: head ? [new TextRun({ text: txt, bold: true, color: 'FFFFFF', size: 18 })]
      : runs(String(txt)).map(r => { r.root?.push; return r; }) , spacing: { after: 0 } })],
  });
  return new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: cols,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r, ri) => new TableRow({ children: r.map((c, i) => cell(c, i, false, highlight.includes(ri))) }))],
  });
}
const SP = () => new Paragraph({ children: [], spacing: { after: 120 } });

// ---------- content ----------
const c = [];

// Title block
c.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun('Neonatal Jaundice Screening')] }));
c.push(new Paragraph({ children: [new TextRun({ text: 'Re-evaluation of the v2 model and the v3 multimodal model with explainability', size: 28, color: '1F3864' })], spacing: { after: 120 } }));
c.push(P('Repository: shubh-bhateja/neonatal-jaundice-screening, branch **yash-aggarwal** · 2 December 2026'));
c.push(P('Companion files in the repository: README.md (how to run), reports/v3_proposal.md, reports/results/ (all metrics), reports/runs/ (per-seed outputs and held-out predictions), reports/figures/.'));
c.push(new TableOfContents('Contents', { hyperlink: true, headingStyleRange: '1-2' }));
c.push(new Paragraph({ children: [new PageBreak()] }));

// 1. Summary
c.push(H1('1. Summary'));
c.push(P('We audited the existing v2 model, rebuilt the evaluation so that it cannot leak information, compared several architectures under one protocol, and built v3: a card-aware image pipeline with a fine-tuned EfficientNetB0 fused with clinical data, plus explainability and a screening rule.'));
c.push(B('**The published v2 accuracy came mainly from a label leak.** The "Treatment" column equals "bilirubin ≥ 13 mg/dL" exactly. With it removed (and duplicate photos dropped), v2 scores **R² 0.33** per baby instead of 0.63–0.71.'));
c.push(B('**v3 scores R² 0.70 ± 0.02 and MAE 2.18 mg/dL per baby** (3 seeds × 5-fold cross-validation grouped by baby). That is more than double the honest v2.'));
c.push(B('**The model reacts to skin yellowness**, the clinical sign of jaundice: making the skin 10 units yellower (Lab b*) raises the prediction by about 4 mg/dL, while lightness and redness barely matter.'));
c.push(B('**Screening rule:** recommend a blood test if the predicted value is ≥ 11.8 mg/dL. This catches 90% of babies whose true bilirubin is above 15 (specificity 61%). AUC 0.85 for > 15 and 0.89 for > 12.'));
c.push(B('**Main limitation:** predictions are compressed at the top, so very jaundiced babies (> 18 mg/dL) are estimated about 4.7 mg/dL too low. The tool is for screening, not for replacing the blood test.'));
c.push(T(['Model (per baby, held-out)', 'R²', 'MAE (mg/dL)', 'Notes'], [
  ['v2 as published (with Treatment)', '0.63', '2.61', 'faithful re-run; inflated by the leak'],
  ['v2 honest (no Treatment, deduplicated)', '0.33', '3.40', 'the real starting point'],
  ['**v3: photo + clinical**', '**0.70 ± 0.02**', '**2.18 ± 0.10**', '3 seeds × 5 folds'],
  ['v3: photo only', '0.68 ± 0.01', '2.25 ± 0.02', '3 seeds × 5 folds'],
], [3.2, 1.2, 1.3, 3], [2]));
c.push(CAP('Table 1. Headline results. All numbers are on babies the model never saw during training.'));

// 2. Data
c.push(H1('2. The dataset as found'));
c.push(B('**NeoJaundice:** 2,235 skin photos of 745 babies (3 photos each), plus a spreadsheet with patient ID, image name, gender, gestational age (30–42 weeks), postnatal age in days (0.1–34; 2 babies missing), weight (1,690–5,290 g), blood total serum bilirubin (TSB, 0–25.7 mg/dL, mean 11.2) and Treatment.'));
c.push(B('**Risk classes used by v2:** Low < 12 (380 babies), Medium 12–15 (169), High > 15 (196).'));
c.push(B('**Every photo is a printed colour-calibration card** (grey squares, a checkerboard strip, and red, green, blue, cyan, yellow and magenta patches) with a square hole in the middle showing the skin. The card is rotated differently from photo to photo, and some patches show glare.'));
c.push(B('All 2,235 images match the spreadsheet one-to-one, and each baby\'s clinical values are identical across their 3 photos.'));

// 3. Findings on v2
c.push(H1('3. Findings on the original architecture (v2)'));
c.push(P('v2 (development/multimodal_fusion_v2.ipynb) resized each photo to 64×64, applied a LAB white balance, kept pixels inside an HSV "skin" range, and fed up to 2,048 of them as a 2,048×6 RGB+HSV sequence into a 4-block 1D-CNN. A clinical MLP took weight, gestational age, age in days, gender and Treatment. The two branches were concatenated and fed a regression output and a weighted 3-class output. It was evaluated on one 70/10/20 split by baby.'));

c.push(H2('3.1 Treatment leaks the answer'));
c.push(B('In the data, **Treatment = 0 for every baby with TSB ≤ 12.9 and Treatment = 1 for every baby with TSB ≥ 13.0**, with no overlap. Treatment is decided from the blood test, so it is not available before the test and it encodes the target.'));
c.push(B('Proof that it dominates: a gradient-boosted tree on clinical values + Treatment, with **no photos at all**, reached R² 0.76 under baby-grouped cross-validation, more than v2\'s own 0.71.'));
c.push(B('A faithful re-run of v2 reproduces the README (77.3% accuracy, R² 0.63). Removing only Treatment and the duplicate photos drops it to **R² 0.33, MAE 3.40**.'));

c.push(H2('3.2 Duplicate photos and label errors'));
c.push(B('MD5 hashing found **24 exact-duplicate pairs (30 surplus photos)**. 18 pairs are copies within one baby, so that baby effectively has 2 photos, not 3.'));
c.push(B('**6 photos are shared between different babies with different labels:** 0012↔0013 (all 3 photos; TSB 12.6 vs 12.5), 0101-1 = 0102-3 (15.8 vs 14.3), 0278-1 = 0279-1 (19.4 vs 13.0), 0834-3 = 0835-3 (20.9 vs 14.3). The true owner is unknown, so these are label errors in the source data.'));

c.push(H2('3.3 The skin mask also captures the card'));
c.push(B('The HSV range (hue 0–20) also selects the red and magenta card patches and checkerboard edges. Depending on how tightly the skin window is drawn, **18–46% of v2\'s "skin" pixels are card pixels**, and more than a quarter in 380 photos.'));
c.push(B('The colour card was explored in development/model.ipynb but **never used for correction** in v2.'));

c.push(H2('3.4 Representation and evaluation weaknesses'));
c.push(B('**The 1D pixel sequence throws away where each pixel was.** That rules out meaningful spatial explanations such as Grad-CAM, one of the project goals.'));
c.push(B('**The classification head never predicted the Medium class** (its row in v2\'s confusion matrix is [21, 0, 81]), so the reported 3-class accuracy came only from Low and High.'));
c.push(B('**A single 150-baby test split is noisy:** the same v3 recipe gives per-fold MAE from 2.30 to 2.78 depending only on which babies are tested.'));
c.push(B('**The README numbers (R² 0.614, 77.3%) did not match the saved evaluation JSON** (R² 0.71, 76%).'));
c.push(B('**Code issues:** all paths hardcoded to the original author\'s machine; code/roi.py empty; code_gemini.ipynb trained to NaN because 6 rows have a blank age and were never filled, and it calls an undefined function.'));

// 4. Protocol & defence
c.push(H1('4. Evaluation protocol and why'));
c.push(P('Every number in this report was produced under the same protocol. Each choice below closes a specific way the earlier numbers could be wrong.'));
c.push(T(['Choice', 'Why', 'What it protects against'], [
  ['Drop Treatment as an input', 'It equals TSB ≥ 13 and is only known after the blood test', 'Label leakage'],
  ['Remove duplicates: keep 1 copy within a baby, drop every copy shared between babies', 'Identical photos must not be in train and test; cross-baby copies have contradictory labels', 'Leakage and label noise'],
  ['5-fold cross-validation, **grouped by baby**', 'A baby\'s 3 photos share one label and look alike; every baby is tested exactly once', 'Memorising babies; split luck'],
  ['5 folds (not 3 or 10)', 'Each model sees 80% of babies; 10 folds doubles the GPU cost for little gain; 3 trains on only 67%', 'Pessimistic or noisy estimates'],
  ['Early stopping on 10% of the training babies (by baby)', 'The test fold never influences training', 'Optimistic test scores'],
  ['No hyperparameter tuning on test folds', 'Standard fine-tuning defaults were fixed in advance', 'Overfitting to the test set'],
  ['Score per photo **and per baby** (mean of photos)', 'The clinical decision is per baby', 'Mismatch with clinical use'],
  ['3 random seeds, mean ± SD', 'Seed-to-seed spread is up to 0.04 R²', 'Mistaking a lucky run for progress'],
  ['Single regression output; risk class read off at 12 and 15', 'v2\'s separate class head never learned Medium; one output keeps TSB and class consistent', 'Inconsistent outputs'],
], [2.6, 3.6, 2]));
c.push(CAP('Table 2. Evaluation protocol.'));

// 5. Tests run
c.push(H1('5. Tests run and why'));
c.push(P('Each test answers one question. All use the protocol in Section 4 (single seed unless stated), so their numbers are directly comparable. Scripts: experiments/; raw results: reports/results/cv_results.jsonl.'));
c.push(T(['Test', 'Question it answers', 'R² per baby', 'MAE'], [
  ['v2 faithful re-run, with / without Treatment', 'How good is v2 really?', '0.63 / 0.33', '2.61 / 3.40'],
  ['Clinical only (gradient-boosted trees)', 'How much do clinical values alone explain?', '0.34', '3.24'],
  ['Clinical + Treatment, no photos (before dedupe)', 'Is Treatment a leak?', '0.76', '—'],
  ['12 colour statistics (raw + card-corrected Lab) + clinical, trees', 'Simple baseline any deep model must beat', '0.66', '2.35'],
  ['Frozen ImageNet features (EfficientNetB0 / ResNet50) + ridge', 'Are off-the-shelf features enough without training?', '0.60 / 0.63', '2.64 / 2.52'],
  ['Small 2D CNN from scratch + clinical', 'Does a small, easy-to-explain image model work?', '0.66', '2.39'],
  ['EfficientNetB0 fine-tuned, photo only', 'Does a pretrained network help? Is clinical data needed?', '0.68', '2.30'],
  ['**EfficientNetB0 fine-tuned + clinical (v3)**', 'Best fusion', '**0.71**', '**2.18**'],
  ['Average of v3 and the colour model', 'Does a simple ensemble add anything?', '0.71', '2.17'],
], [3.4, 3.4, 1.1, 1.1], [7]));
c.push(CAP('Table 3. Architecture comparison (single seed). The 0.71 for v3 was later shown to be a favourable seed: 0.70 ± 0.02 over 3 seeds (Section 7).'));
c.push(P('**Reading the table:**'));
c.push(B('Correcting the colours against the card is worth having on its own: correlation of skin yellowness (b*) with TSB rose from 0.50 to 0.58, and image-only R² from 0.55 to 0.63 in the colour model.'));
c.push(B('Frozen features lose to 12 hand-picked colour values: ImageNet features describe objects, not subtle skin tints. **So the network has to be fine-tuned.**'));
c.push(B('Fine-tuned EfficientNetB0 beats every baseline; adding clinical data gives the best result. The ensemble gain (+0.003) is too small to justify two models.'));

// 6. v3 design
c.push(H1('6. v3 design decisions and defence'));
c.push(T(['Decision', 'Defence'], [
  ['**Find the skin hole in the card and crop it** (region grown from the image centre, 12% margin)', 'Removes all card pixels. Detection succeeded on all but 14 of 2,205 photos, which fall back to a central crop.'],
  ['**White-balance against the card\'s white paper**', 'The card is in every photo, so it gives a per-photo lighting reference. Measured gain: b*–TSB correlation 0.50 → 0.58.'],
  ['**EfficientNetB0 pretrained on ImageNet, fine-tuned**', 'With ~1,500 training babies, transfer learning beats training from scratch (0.68 vs 0.66 photo-only). Frozen features were not enough (0.60–0.63).'],
  ['**Two-stage training:** 15 epochs head only (lr 1e-3), then up to 60 epochs full network (lr 1e-4) with BatchNorm frozen', 'Protects the pretrained weights from large early gradients; re-estimating BatchNorm statistics from small data would destabilise them.'],
  ['**Geometric augmentation only** (flips, rotation ±180°, zoom −15% to +10%)', 'Colour is the signal: colour jitter would teach the model to ignore it. Skin has no natural orientation.'],
  ['**160×160 input, half-precision training**', 'Skin crops are only ~190 px, so little is lost; about 2–3× faster on the GPUs.'],
  ['**Clinical branch:** gestational age, age in days, weight, sex (median-impute age, standardise on training folds only)', 'Everything available before a blood test; Treatment excluded (Section 3.1).'],
  ['**Huber loss (δ = 2), AdamW (weight decay 1e-4), batch 32, early stopping on validation MAE (patience 10)**', 'Huber limits the pull of mislabelled babies; AdamW and early stopping regularise a 4M-parameter network on small data.'],
  ['**Per-baby prediction = mean of the baby\'s photos**', 'Matches the clinical unit, and averaging reduces photo-to-photo noise (R² 0.65 per photo → 0.70 per baby).'],
], [3.6, 5.4]));
c.push(CAP('Table 4. v3 design.'));

// 7. Results
c.push(H1('7. Results'));
c.push(T(['Model (3 seeds × 5 folds)', 'R² per baby', 'MAE per baby', 'R² per photo', 'Macro-F1 (risk)'], [
  ['**v3: photo + clinical**', '**0.70 ± 0.02**', '**2.18 ± 0.10**', '0.65', '0.58'],
  ['v3: photo only', '0.68 ± 0.01', '2.25 ± 0.02', '0.60', '0.56'],
], [3, 1.6, 1.6, 1.4, 1.4], [0]));
c.push(CAP('Table 5. Final results. Seeds for v3: R² 0.674, 0.715, 0.716.'));
c.push(B('**The photo carries most of the signal.** Clinical data adds +0.02 R² per baby (within seed noise) and +0.05 per photo.'));
c.push(B('**Agreement with the blood test (Bland-Altman):** bias −0.20 mg/dL; 95% limits of agreement −6.0 to +5.6 mg/dL.'));
c.push(B('**Ranking ability:** AUC 0.85 for TSB > 15 and 0.89 for TSB > 12.'));
c.push(IMG('agreement.png', 1870, 550));
c.push(CAP('Figure 1. Held-out babies (seed 0): predicted vs blood TSB, Bland-Altman, and risk confusion matrix.'));

// 8. XAI
c.push(H1('8. Explainability'));
c.push(P('All explanations in the report are computed on held-out babies: each fold\'s model explains only the babies it never saw. Script: v3/explain.py.'));
c.push(T(['Method', 'Result', 'Verdict'], [
  ['**Yellowness counterfactual:** shift the skin\'s Lab b*, L* or a* and re-predict', 'b* +10 → +3.9 mg/dL; b* −10 → −5.2. L* and a* ±10 → about ±1', '**Primary explanation.** The model reads yellowness, the physiological sign of jaundice.'],
  ['**Photo vs clinical contribution** (neutralise one input)', 'MAE 2.49 full → 3.69 without photo, 3.15 without clinical', 'Both inputs carry information; shown per baby on the card.'],
  ['**Clinical permutation importance**', 'Age in days +0.54 mg/dL MAE when shuffled; GA, weight, sex ≤ 0.03', 'Matches the known bilirubin peak at days 3–5.'],
  ['**Grad-CAM** (last conv layer)', 'Heat sits on image corners and edges, the same on every photo', 'Supporting check only: jaundice is a whole-skin colour change, so a uniform skin crop has nothing to localise.'],
  ['**Photo disagreement as uncertainty**', 'Spearman 0.04 with the error; MAE 2.29 vs 2.33', '**Rejected.** It does not predict error, so it is not used as a confidence flag.'],
], [2.8, 3.1, 3.1]));
c.push(CAP('Table 6. Explainability methods and findings.'));
c.push(IMG('yellowness.png', 660, 440));
c.push(CAP('Figure 2. Change in predicted TSB when the skin colour is shifted in Lab space (held-out babies, all 5 folds).'));
c.push(IMG('gradcam.png', 2400, 650));
c.push(CAP('Figure 3. Grad-CAM on held-out babies. The corner pattern repeats across babies, which is why Grad-CAM is a supporting check here.'));
c.push(P('**Patient explanation card** (explain.py patient): prediction per photo and overall, a 95% range for the blood value (from the Bland-Altman limits), risk class, the screening decision (Section 9), photo-only vs clinical-only predictions, how much each clinical value moved the prediction, the baby\'s own yellowness response, and Grad-CAM per photo.'));
c.push(IMG('patient_card_example.png', 2000, 800));
c.push(CAP('Figure 4. Example patient card (baby 0823, blood TSB 25.7). The prediction of 15.2 shows the under-estimation at high values, but the screening rule correctly recommends a blood test.'));

// 9. Calibration
c.push(H1('9. Recalibration and screening rule'));
c.push(P('**Problem:** predictions are compressed toward the middle (slope of predicted vs true 0.66–0.69). Babies above 18 mg/dL come out about 4.7 too low, babies below 5 about 1.2 too high, and with the 12/15 cut-offs only 39% of High-risk babies are called High.'));
c.push(P('**Method:** every option is cross-fitted. For each fold, the correction is learned only from the other folds\' babies, so no baby\'s own blood value is used to correct its prediction. Results are averaged over 3 seeds. Script: v3/calibrate.py.'));
c.push(T(['Option', 'R²', 'MAE', 'High called High', 'Low called Low', 'Error, TSB > 18'], [
  ['None (raw)', '0.70', '2.18', '39%', '79%', '−4.7'],
  ['Isotonic recalibration', '0.69', '2.21', '50%', '75%', '−4.2'],
  ['De-shrink (inverse regression)', '0.57', '2.74', '71%', '74%', '−2.6'],
  ['Raw + re-learned risk cut-offs', '0.70', '2.18', '55%', '72%', '−4.7'],
], [2.8, 1, 1, 1.4, 1.4, 1.4]));
c.push(CAP('Table 7. Recalibration options (cross-fitted, per baby, mean of 3 seeds).'));
c.push(P('**Decision and defence:** no correction fixes the extremes without hurting the estimate; de-shrinking costs 0.13 R². We keep the most accurate estimate and add a **referral rule**, the standard way skin bilirubin meters are used: refer for a blood test when the prediction passes a threshold chosen for high sensitivity.'));
c.push(T(['Referral rule (cross-fitted)', 'Sensitivity', 'Specificity', 'Babies referred', 'Missed'], [
  ['**TSB > 15, 90% target: refer if pred ≥ 11.8 (default)**', '**90%**', '**61%**', '52%', '20 of ~196'],
  ['TSB > 15, 95% target', '95%', '54%', '59%', '10 of ~196'],
  ['TSB > 12, 90% target', '90%', '70%', '58%', '37 of ~363'],
], [3.6, 1.3, 1.3, 1.4, 1.4], [0]));
c.push(CAP('Table 8. Screening rules. The highest missed TSB was about 19–20 mg/dL.'));
c.push(IMG('referral_curve.png', 770, 495));
c.push(CAP('Figure 5. Share of babies referred as the threshold moves (held-out babies, mean of 3 seeds).'));

// 10. Limitations
c.push(H1('10. Limitations and next steps'));
c.push(B('**High TSB is under-estimated:** the displayed value stays too low for very jaundiced babies. The referral rule compensates for the decision but not for the number.'));
c.push(B('**About 10% of babies above 15 are still missed**, some at 19–20 mg/dL. The tool supports screening; it does not replace the blood test.'));
c.push(B('**The Medium band (12–15) is narrow** compared with the ±6 mg/dL agreement limits, so the 3-class risk label is less reliable than the TSB estimate.'));
c.push(B('**One dataset, one card type, one population.** External validation is needed before any clinical claim.'));
c.push(P('**Next steps, ranked by expected gain:**'));
c.push(N('Full colour-card correction using all patches (a 3×3 matrix), not only the white paper.'));
c.push(N('An explicit colour-statistics branch, or a model that looks at all of a baby\'s photos together.'));
c.push(N('Larger backbones (EfficientNetV2-S, ConvNeXt-Tiny) at native resolution.'));
c.push(N('A loss that weights errors near the 12 and 15 cut-offs.'));

// 11. Reproducibility
c.push(H1('11. Compute and reproducibility'));
c.push(B('**Compute:** Trijya GPU workstations: RTX 3080 Ti (v3 training, seeds 0–2), RTX 4090 (architecture comparison), RTX 4070 (photo-only seeds). One 5-fold run takes about 20 minutes on one GPU. Each job capped its GPU memory to share the machines.'));
c.push(B('**Software:** Python 3.12, TensorFlow 2.22 / Keras 3.15, OpenCV 5.1, scikit-learn 1.9, pandas 3.1, NumPy 2.5, matplotlib 3.11 (v3/requirements.txt).'));
c.push(B('**Code:** v3/core.py (preprocessing, data, model), v3/train.py (cross-validation and final model), v3/explain.py (report and patient card), v3/calibrate.py (recalibration and screening rule); experiments/ (comparison scripts) and experiments/ops/ (GPU queue scripts).'));
c.push(B('**Results:** reports/results/ (all metrics), reports/runs/ (per-seed cross-validation metrics, held-out predictions, explainability outputs, patient cards, calibration), reports/logs/ (training logs). Trained model files (.keras) are not in git because of their size; they stay on the GPU machines.'));

// ---------- document ----------
const doc = new Document({
  creator: 'yash-aggarwal branch',
  title: 'Neonatal Jaundice Screening: v2 audit and v3 report',
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: 'Title', name: 'Title', basedOn: 'Normal', run: { font: FONT, size: 44, bold: true, color: '1F3864' }, paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 30, bold: true, color: '1F3864' }, paragraph: { spacing: { before: 320, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 24, bold: true, color: '2E5496' }, paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: 'bullets', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
                                     { level: 1, format: LevelFormat.BULLET, text: '–', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 270 } } } }] },
    { reference: 'numbers', levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
  ] },
  sections: [{
    properties: { page: { margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: ['Page ', PageNumber.CURRENT], size: 18, color: '777777' })] })] }) },
    children: c,
  }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(OUT, b); console.log('wrote', OUT, b.length, 'bytes'); });
