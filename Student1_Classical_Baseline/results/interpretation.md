# Interpretation of the classical baseline

1. **Selected combination:** HOG+LBP+Color, ROC-AUC 0.651 ± 0.095 across 5 grouped folds. This value is slightly optimistic, because it is the best of seven.
2. **Honest estimate of the whole recipe (AutoSelect):** fold mean ROC-AUC 0.645; pooled OOF 0.657, 95% CI [0.516, 0.739]. The interval is above 0.5: the baseline ranks tablets better than chance.
3. **Ranking by ROC-AUC:** HOG+LBP+Color (0.651), HOG (0.651), HOG+Color (0.648), LBP+Color (0.645), HOG+LBP (0.636), Color (0.614), LBP (0.598).
4. **Reliability of the ranking:** the gap between first and second is 0.001, the fold standard deviation of the first is 0.095. The gap is smaller than the spread, so the first place is not reliable.
   - LBP vs HOG: difference -0.030 [-0.124, +0.049] → not distinguishable.
   - Color vs HOG: difference -0.022 [-0.177, +0.087] → not distinguishable.
   - HOG+LBP vs HOG: difference -0.011 [-0.088, +0.059] → not distinguishable.
   - HOG+Color vs HOG: difference +0.007 [-0.122, +0.112] → not distinguishable.
   - LBP+Color vs HOG: difference +0.019 [-0.155, +0.121] → not distinguishable.
   - HOG+LBP+Color vs HOG: difference +0.026 [-0.089, +0.106] → not distinguishable.
5. **Threshold (HOG+LBP+Color):** at 0.5, 85 photos of defective tablets are missed and 83 photos of normal tablets are rejected. With the F2 rule: 3 missed and 194 rejected. **The F2 rule is degenerate here: do not use it as an operating point.**
   - Degenerate decision rules: LBP (F2), Color (F2), HOG+Color (F2), LBP+Color (F2), HOG+LBP+Color (F2).
6. **Tuning stability for HOG+LBP+Color:** kernels {'linear': 3, 'rbf': 2}, HOG PCA {'none': 3, '95% variance': 2}; C is at the edge of the grid in 1 of 5 folds.
7. **Sensitivity study** (AUC difference vs the balanced HOG+LBP+Color reference):
   - naive_fusion: -0.025 [-0.110, +0.078] → not distinguishable.
   - letterbox: -0.021 [-0.056, +0.008] → not distinguishable.
   - tablet_mask: +0.011 [-0.052, +0.125] → not distinguishable.
8. **To complete by hand after looking at Section 11:** which defect types are missed? What do the false alarms have in common? Which tablets are always wrong?
