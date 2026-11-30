# Approval record - folds v2

Date: 2026-11-30. File: `folds.csv`. MD5: `1022a5a7880ad82ac9143ffc904397e1`.

## Who decided what

- **Reviewer 1** holds the roles Student 1 and Student 2 (one person) and approved the use of folds v2 on 2026-11-30.
- **Reviewer 2** answered C to all nine cases. The answers were transmitted by reviewer 1. The name or role of reviewer 2, and whether the first answers were given alone, **were not stated**. Until they are, the review must not be described as "two independent reviewers".
- An AI assistant (Claude) proposed the groups and folds. It is not counted as a reviewer.

| Case | Reviewer 1 | Reviewer 2 | Final |
|---|:---:|:---:|---|
| H24, H36, H37, H41, H42 | C | C | Not merged, same fold |
| H38, H39 | C | C | Split kept, unconfirmed |
| H40 | A | C | **C** after discussion between the reviewers. Split kept, unconfirmed |
| H35 | C | C | Open. Test scores on 200 and 195 images |

Decided earlier by reviewer 1: H01-H06 not merged, H07-H10 accepted as suspected overlaps, H32 (D01 and D02 kept whole), H34 (official labels kept).

## What "approved" means

The team uses this fold assignment. It does **not** mean that the tablet identities are confirmed. C means that the photos neither prove nor exclude that it is the same tablet. Twenty-one other cases are still open (`review_decisions.csv`): they concern possible dev/test links (15) or photos inside one group (6), so they cannot join two folds.

## Guarantees and limits

- 30 of 30 checks passed. No tablet, group or fold block is in two folds. No listed case joins two folds.
- The fold of every image is the same as in the proposed v2 (MD5 `5309998f2b14706abd0e6fbe5ef81c89`). Only the text of the `status` column changed, which changes the MD5.
- Identities that nobody noticed cannot be excluded. Only 134 of 640 images were viewed at native resolution in the audit (156 after verification).
- Five test images are suspected overlaps with train or validation: report scores on 200 and 195 images. A sixth (`test/normal/90`, H35) and 15 other possible links are unresolved.
- No label, image, official split or earlier file was changed. No model was trained.

## Ready-to-use sentence for the report

> Tablet groups were proposed with an AI assistant from a visual and computational audit and reviewed by team members. Nine doubtful cases remained undecidable; the development groups concerned were kept in the same fold, so that they cannot cause leakage between folds.
