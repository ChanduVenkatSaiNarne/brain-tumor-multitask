# Research log

Each entry records the question, what was run, what came out and what it changed. Raw outputs are in [results/](results/). The test patients never change between entries, so the numbers can be compared directly.

## 2026-11-13: v1 baseline, U-Net trained from scratch

**Question.** How well does a plain multi-task U-Net do when it is evaluated honestly, with patients kept apart?

**Setup.** Four-level U-Net with a shared encoder, a mask head and a type head; 7.83 M parameters. Adam at 1e-4, batch size 8, flips and brightness/contrast augmentation, early stopping on validation loss. Split 70/15/15 by patient (seed 42). Colab T4, about 27 s per epoch; early stopping fired at epoch 82.

**Result** ([raw output](results/2026-11-13_v1_test.txt)). On 35 test patients (454 slices): Dice 0.740 ± 0.294 (meningioma 0.858, glioma 0.590, pituitary 0.875), accuracy 93.8%, macro-F1 0.923.

**What it showed.** Pituitary tumours were almost always recognised. Most typing errors were meningioma and glioma mistaken for each other (25 of 28). Glioma outlines were weak. Training Dice reached 0.94 while test Dice stayed at 0.74, so the model was memorising the roughly 2,150 training slices.

**Next.** Reduce overfitting: a pretrained encoder, stronger augmentation, and a Dice loss computed per slice.

## 2026-11-14: v2, U-Net++ on a pretrained EfficientNet-B3

**Question.** Does a pretrained encoder with stronger augmentation close the gap between training and test?

**Changes from v1.** U-Net++ decoder on an ImageNet-pretrained EfficientNet-B3 (13.63 M parameters). Rotation, zoom, shift, gamma and noise augmentation. Per-slice Dice loss. Class-weighted cross-entropy with label smoothing. AdamW with a one-cycle learning rate, batch size 16. Flip averaging and largest-region clean-up at prediction. Model chosen on the average of validation Dice and accuracy. Same split and test patients as v1.

**Result** ([raw output](results/2026-11-14_v2_test.txt)). Dice 0.811 ± 0.232 (meningioma 0.913, glioma 0.707, pituitary 0.895), accuracy 95.2%, macro-F1 0.938. In the 2-epoch smoke test, v2 already reached a validation Dice of 0.63, which v1 needed about 28 epochs to reach.

**What it showed.** Glioma outlines improved most (+0.12 Dice), and the spread of per-slice Dice narrowed. All 161 pituitary slices were typed correctly. Meningioma and glioma confusions remain the main error (19 of 22). On one shared test slice, a large temporal glioma that v1 called a meningioma was correctly typed by v2, though v2 still missed the back of the tumour. The training curves are in [docs/figure2_training_curves.png](docs/figure2_training_curves.png).

**Next.** One split of 35 patients is too small to trust differences of a point or two, so move to 5-fold cross-validation.

## 2026-11-26: cross-validation and the leakage experiment (built, not yet run)

**Questions.** Is v2's result stable across five patient-level folds? And how much does splitting by slice, the protocol many published papers use, inflate the scores?

**Design.** `cv_tumor.py`, with folds balanced by tumour type. The patient-level runs keep every patient in one fold. The slice-level runs shuffle slices one by one; in a check on simulated patients, almost every test patient also had slices in training, which is the leakage being measured. Each fold uses 40 epochs.

**Expectation.** Patient-level folds should land near v2's single-split result, with a standard deviation of a few points. Slice-level folds should score clearly higher because the model has seen neighbouring slices of the test patients.

**Status.** Waiting for the Colab runs (notebook section 10).

## Planned experiments

Each one waits for the result before it.

| Order | Question | Plan |
|---|---|---|
| 1 | Do newer encoders beat EfficientNet-B3 under honest evaluation? | ConvNeXt encoder through the same pipeline; cite *nnU-Net Revisited* (Isensee et al., 2024) |
| 2 | Does a medical foundation model help? | Fine-tune MedSAM on the same folds |
| 3 | Can interpretable features fix the meningioma/glioma confusion? | Encoder features and radiomics into XGBoost, explained with SHAP |
| 4 | Which cases fail, and why? | Error analysis by tumour size, view (axial, coronal, sagittal) and patient |
| 5 | Can the model flag its own mistakes? | Uncertainty from test-time augmentation and small ensembles |
| 6 | Do small tumours benefit from higher resolution? | Retrain at 384 px |
