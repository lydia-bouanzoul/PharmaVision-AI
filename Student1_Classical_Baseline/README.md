# Student 1 - Classical baseline (DRAFT)

HOG, LBP and Color descriptors, balanced fusion, SVM, grouped nested cross-validation on train + validation (440 images). The test set was not used.

**Status: DRAFT, calibration fix pending.** Read the notice at the top of `01_Classical_Baseline.ipynb` before using any number.

## Results on folds v2

ROC-AUC, mean and standard deviation over the five outer folds. These values do not depend on the calibration problem.

| Combination | ROC-AUC |
|---|---:|
| HOG+LBP+Color | 0.651 ± 0.095 |
| HOG | 0.651 ± 0.121 |
| HOG+Color | 0.648 ± 0.104 |
| LBP+Color | 0.645 ± 0.162 |
| HOG+LBP | 0.636 ± 0.131 |
| Color | 0.614 ± 0.140 |
| LBP | 0.598 ± 0.124 |
| **AutoSelect** (choice of the combination included) | **0.645 ± 0.108** |

- The first seven values are compared with each other, so the best one is slightly optimistic. AutoSelect is the honest estimate.
- The differences are much smaller than the variation between folds: no combination can be declared the best.
- Results obtained before 2026-11-30 used other folds (v0) and must not be mixed with these.

**Student 4:** do not use the predictions yet. Wait for the corrected version.

## Files

| File | Role |
|---|---|
| `01_Classical_Baseline.ipynb` | Executed notebook |
| `pv_features.py`, `pv_model.py`, `pv_eval.py` | Descriptors, model, evaluation |
| `config.json`, `requirements.txt` | Settings, libraries |

Models, predictions and the dataset are in Drive, not on GitHub.

## Run in Google Colab

1. Put this folder in `My Drive/PharmaVision-AI/`.
2. Put `PharmaVision.zip` and `folds.csv` (from `Student2_Data_Protocol/outputs/final_folds_v2/`) in its `data/` folder.
3. Open the notebook and choose **Runtime > Run all**.

PharmaVision dataset: T. Mahmood et al., *Pharmaceutics* 2026, 18(10), 1287, https://doi.org/10.3390/pharmaceutics18101287, license CC BY-SA 4.0. The figures in the notebook show images of this dataset.
