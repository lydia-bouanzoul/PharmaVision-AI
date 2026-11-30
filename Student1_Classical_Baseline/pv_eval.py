"""pv_eval.py - validation of folds.csv, metrics and tablet-level bootstrap (Student 1)."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

METRICS = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "ROC_AUC", "PR_AUC"]


class FoldsError(ValueError):
    """folds.csv exists but cannot be used safely."""


def load_folds(path, dev, n_folds):
    """Read folds.csv, check every rule, and return a table aligned with `dev` (same row order)."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw.columns = [c.strip().lower() for c in raw.columns]
    missing = {"image_id", "group_id", "fold"} - set(raw.columns)
    if missing:
        raise FoldsError(f"Missing column(s): {sorted(missing)}. Required: image_id, group_id, fold.")
    raw = raw.apply(lambda col: col.str.strip())
    # Tolerate Windows separators and the short name 'val/'.
    raw["image_id"] = (raw["image_id"].str.replace("\\", "/", regex=False)
                       .str.replace(r"^val/", "validation/", regex=True))

    if raw["image_id"].str.startswith("test/").any():
        raise FoldsError("folds.csv contains TEST images. Only train + validation images are allowed.")
    if raw["image_id"].duplicated().any():
        raise FoldsError(f"Duplicated image_id: {raw.loc[raw.image_id.duplicated(), 'image_id'].tolist()[:5]}")
    unknown, absent = set(raw.image_id) - set(dev.image_id), set(dev.image_id) - set(raw.image_id)
    if unknown or absent:
        raise FoldsError(f"image_id mismatch. Unknown: {sorted(unknown)[:5]} ({len(unknown)}). "
                         f"Absent: {sorted(absent)[:5]} ({len(absent)}).")
    if raw["group_id"].eq("").any() or raw["fold"].eq("").any():
        raise FoldsError("Empty group_id or fold. The template must be completed by Student 2 first.")
    fold = pd.to_numeric(raw["fold"], errors="coerce")
    if fold.isna().any() or (fold != fold.round()).any():
        raise FoldsError("The 'fold' column must contain whole numbers.")
    raw["fold"] = fold.astype(int)
    if raw["fold"].nunique() != n_folds:
        raise FoldsError(f"Expected {n_folds} folds, found {sorted(raw['fold'].unique())}.")

    # THE key rule: one physical tablet -> one fold.
    crossing = raw.groupby("group_id")["fold"].nunique()
    crossing = crossing[crossing > 1]
    if len(crossing):
        raise FoldsError(f"LEAKAGE: {len(crossing)} tablet group(s) appear in several folds, "
                         f"e.g. {crossing.index.tolist()[:5]}.")
    if raw["group_id"].nunique() == len(raw):
        raise FoldsError("Every image has its own group_id, so nothing is grouped. The audit showed that "
                         "the same tablet appears in several photos: these groups cannot be correct.")

    table = dev[["image_id", "split", "label"]].merge(raw[["image_id", "group_id", "fold"]], on="image_id",
                                                      how="left", validate="one_to_one")
    assert (table["image_id"].values == dev["image_id"].values).all()
    if "label" in raw.columns:
        given = raw.set_index("image_id").loc[table["image_id"], "label"].str.lower()
        expected = np.where(table["label"] == 1, "defective", "normal")
        given_num = np.where(given.isin(["1", "1.0", "defective"]), "defective",
                             np.where(given.isin(["0", "0.0", "normal"]), "normal", "?"))
        if (given_num != expected).any():
            raise FoldsError("The labels in folds.csv disagree with the dataset folders "
                             "(expected 0 = normal, 1 = defective).")
    per_fold = table.groupby("fold")["label"].agg(["size", "mean"])
    if ((per_fold["mean"] == 0) | (per_fold["mean"] == 1)).any():
        raise FoldsError("At least one fold contains a single class, so ROC-AUC cannot be computed.")
    return table


def folds_summary(table):
    s = table.groupby("fold").agg(images=("image_id", "size"), tablets=("group_id", "nunique"),
                                  defective=("label", "sum"))
    s["normal"] = s["images"] - s["defective"]
    s["defective_rate"] = (s["defective"] / s["images"]).round(3)
    return s


def compute_metrics(y, p, pred):
    """pred = decisions (0/1) ; p = probability or score used to RANK tablets. Positive = defective."""
    two = len(np.unique(y)) == 2
    return dict(Accuracy=accuracy_score(y, pred), Precision=precision_score(y, pred, zero_division=0),
                Recall=recall_score(y, pred, zero_division=0),
                Specificity=recall_score(y, pred, pos_label=0, zero_division=0), F1=f1_score(y, pred, zero_division=0),
                ROC_AUC=roc_auc_score(y, p) if two else np.nan,
                PR_AUC=average_precision_score(y, p) if two else np.nan)


def decisions(res, rule):
    """The two threshold rules, applied identically to every model."""
    return (res["p"] >= (0.5 if rule == "0.5" else res["thr_f2"])).astype(int)


def fold_metrics(y, fold_ids, res, rule):
    """Inside one fold, AUC uses the raw SVM score: it is the ranking of the SVM itself, before any
    calibration. (With a positive Platt slope, score and probability give the same ranking.)"""
    pred = decisions(res, rule)
    return pd.DataFrame([dict(fold=int(f), **compute_metrics(y[fold_ids == f], res["score"][fold_ids == f],
                                                             pred[fold_ids == f]))
                         for f in np.unique(fold_ids)])


def group_bootstrap_indices(groups, n, seed):
    """Resample whole TABLETS (not images): photos of one tablet are not independent."""
    rng = np.random.RandomState(seed)
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    return [np.concatenate([members[i] for i in rng.randint(0, len(members), len(members))])
            for _ in range(n)]


def bootstrap_ci(y, res, rule, boots):
    pred = decisions(res, rule)
    vals = pd.DataFrame([compute_metrics(y[i], res["p"][i], pred[i]) for i in boots
                         if len(np.unique(y[i])) == 2])
    return vals.quantile([0.025, 0.975])


def bootstrap_auc_difference(y, res_a, res_b, boots):
    """Paired difference AUC(a) - AUC(b) on the same resampled tablets."""
    d = [roc_auc_score(y[i], res_a["p"][i]) - roc_auc_score(y[i], res_b["p"][i]) for i in boots
         if len(np.unique(y[i])) == 2]
    point = roc_auc_score(y, res_a["p"]) - roc_auc_score(y, res_b["p"])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(point), float(lo), float(hi)
