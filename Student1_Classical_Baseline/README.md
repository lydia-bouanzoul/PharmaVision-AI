# Student 1 - Classical baseline (FINAL)

HOG, LBP and Color descriptors, balanced fusion, SVM, grouped nested cross-validation on train + validation (440 images, folds v2). **The test set was not used.**

Status: **final**, executed in Google Colab on 2026-12-01 (`run_info.json`: folds MD5 `1022a5a7880ad82ac9143ffc904397e1`, `test_set_used: false`). The same notebook run on a second computer gave the same predictions, confusion matrices and hyperparameters (largest numeric difference 0.001).

## Results on folds v2

Mean ± standard deviation over the five outer folds, threshold 0.5.

| Combination | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| HOG+LBP+Color (selected) | 0.617 | 0.527 | 0.651 ± 0.095 |
| HOG | 0.612 | 0.618 | 0.651 ± 0.121 |
| HOG+Color | 0.613 | 0.528 | 0.648 ± 0.104 |
| LBP+Color | 0.642 | 0.427 | 0.645 ± 0.162 |
| HOG+LBP | 0.614 | 0.614 | 0.636 ± 0.131 |
| Color | 0.619 | 0.534 | 0.614 ± 0.140 |
| LBP | 0.607 | 0.597 | 0.598 ± 0.124 |
| **AutoSelect** (choice of the combination included) | 0.613 | 0.517 | **0.645 ± 0.108** |

- AutoSelect is the honest estimate of the whole recipe. Pooled out-of-fold ROC-AUC 0.657, 95% tablet-level bootstrap CI [0.516, 0.739].
- No combination is distinguishable from HOG (tablet-level bootstrap of the AUC difference). The first place is not reliable.
- LBP+Color has the highest accuracy but detects only 41% of the defective photos (recall 0.414, mean of folds): accuracy alone is misleading here.
- The F2 threshold rule is degenerate for 5 of the 8 models (more than 90% of the photos get the same decision). Do not use it as an operating point.
- Full interpretation: `results/interpretation.md`.

## What changed since the DRAFT (2026-11-30)

The Platt calibration was fitted on raw SVM scores pooled from the inner folds. Their level depends on the training prevalence, so 5 of 35 fits reversed the probabilities, and some outer folds received a single class at threshold 0.5. Calibration now uses the **relative score** (score minus the mean of the training scores, divided by their standard deviation). It was chosen with the inner folds only: 5 failures became 0. ROC-AUC values are unchanged; accuracy, F1 and recall changed. Results obtained with folds v0 (before 2026-11-30) must not be mixed with these.

## For the other students

- **Student 4 (stacking):** use `results/predictions/oof_predictions_classical.csv` from this version only (`svm_score`, `p_defective`, `fold`). Earlier predictions are invalid.
- **Students 4, 5, 6:** the seven trained models are in `results/Student1_artifacts_FINAL_20261201_2300.zip` (`models/`). Load them with `pv_model.py`.
- Every model of the team must use `Student2_Data_Protocol/final_folds_v2/folds.csv`.

## Files

| File | Role |
|---|---|
| `01_Classical_Baseline_FINAL.ipynb` | Notebook executed in Colab, with all outputs |
| `pv_features.py`, `pv_model.py`, `pv_eval.py` | Descriptors, model with corrected calibration, evaluation |
| `config.json`, `requirements.txt` | Settings, libraries |
| `results/metrics/`, `results/predictions/`, `results/config/` | Tables of the run (CSV and JSON) |
| `results/Student1_artifacts_FINAL_20261201_2300.zip` | Everything above plus the 7 models and the figures |

The dataset is not on GitHub.

## Run in Google Colab

1. Put this folder in `My Drive/PharmaVision-AI/`.
2. In its `data/` folder, put `PharmaVision.zip` and `folds.csv` (from `Student2_Data_Protocol/final_folds_v2/`).
3. Open the notebook and choose **Runtime > Run all** (French: **Exécution > Tout exécuter**). About 30 minutes.
4. Check: `MD5 of folds.csv: correct (v2)`, `Calibration failures: none`, `Folds that received a single class at threshold 0.5: none`.

PharmaVision dataset: T. Mahmood et al., *Pharmaceutics* 2026, 18(10), 1287, https://doi.org/10.3390/pharmaceutics18101287, license CC BY-SA 4.0. The figures in the notebook and in the ZIP show images of this dataset.
