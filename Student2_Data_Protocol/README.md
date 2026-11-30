# Student 2 - Data protocol

**Use only `outputs/final_folds_v2/folds.csv`** (MD5 `1022a5a7880ad82ac9143ffc904397e1`).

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

## What to know

- Read `outputs/final_folds_v2/APPROVAL_RECORD.md`: who decided, what is guaranteed and what is not. Tablet identities are **not** confirmed.
- **Do not run `00_Data_Protocol.ipynb` to produce folds.** It creates the first version (v0).
- **Student 6:** five test images are suspected overlaps with train or validation. Report scores on 200 and 195 images (`test_evaluation_subsets.csv`). Other possible overlaps are unresolved.
- Official labels and splits are unchanged. Suspicious labels are listed in `label_review.csv`.
- Only 134 of 640 images were viewed at native resolution in the audit (156 after verification).

PharmaVision dataset: T. Mahmood et al., *Pharmaceutics* 2026, 18(10), 1287, https://doi.org/10.3390/pharmaceutics18101287, license CC BY-SA 4.0.
