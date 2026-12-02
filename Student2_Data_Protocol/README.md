# Student 2 - Data protocol (FINAL)

**Use only `final_folds_v2/folds.csv`** (MD5 `1022a5a7880ad82ac9143ffc904397e1`).

It covers the 440 train + validation images in 5 folds. Every model of the team must use these folds, so that results can be compared.

| Column | Meaning |
|---|---|
| `image_id`, `split`, `label` | Image, official split, 0 = normal, 1 = defective |
| `fold` | 0 to 4 |
| `group_id` | Photos that show, or may show, the same tablet |
| `tablet_id` | Photos with evidence of one physical tablet |
| `fold_block` | Groups kept in the same fold |
| `status` | `APPROVED_V2` |

| Fold | Normal | Defective |
|---|---:|---:|
| 0 | 36 | 61 |
| 1 | 48 | 37 |
| 2 | 58 | 36 |
| 3 | 36 | 48 |
| 4 | 42 | 38 |

## Why these folds

The dataset contains several photos of the same scene. Ordinary random 5-fold splits put the two photos of a same-scene pair in different folds for 96.2 of 119 pairs on average (81%, 200 seeds). Folds v2 separate 0 of 119.

## The notebook

`00_Data_Protocol_FINAL.ipynb` (executed in Google Colab on 2026-12-01) only **reads** and checks. It writes only in `outputs_00/` and never replaces `folds.csv`. Its run shows:

- 640 images, official splits 380 / 60 / 200 and labels unchanged;
- the folds rebuilt from the groups are identical to the approved `folds.csv`;
- 10 of 10 checks passed (no tablet, group, fold block, same-scene pair or doubtful case in two folds; no test image);
- the `folds.csv` used by Student 1 is the approved one.

To run it: put this folder in `My Drive/PharmaVision-AI/` (with `final_folds_v2/` inside it), and `PharmaVision.zip` in `data/` here or in `../Student1_Classical_Baseline/data/`. Then **Runtime > Run all** (about 2 minutes).

## What to know

- Read `final_folds_v2/APPROVAL_RECORD.md`: who decided, what is guaranteed and what is not. Tablet identities are **not** confirmed.
- **Student 6:** five test images are suspected overlaps with train or validation. Report scores on 200 and 195 images (`test_evaluation_subsets.csv`). A sixth (`test/normal/90`) and 15 other possible links are unresolved.
- Official labels and splits are unchanged. Suspicious labels are listed in `label_review.csv`.
- Only 134 of 640 images were viewed at native resolution in the audit (156 after verification).
- The earlier notebook `00_Data_Protocol.ipynb` was removed from this branch: it produced the first folds (v0). It stays in the history of the branch.

PharmaVision dataset: T. Mahmood et al., *Pharmaceutics* 2026, 18(10), 1287, https://doi.org/10.3390/pharmaceutics18101287, license CC BY-SA 4.0.
