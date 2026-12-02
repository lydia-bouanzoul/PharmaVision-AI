"""pv_model.py - balanced fusion, grouped nested cross-validation and the saved model (Student 1).

Students 4 and 6 need this file (and pv_features.py) to reload the saved .joblib models.
"""
import time

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pv_features import block_layout, concatenate, extract_descriptors, load_images


# ----------------------------------------------------------------------------------------------
# 1. Fusion
# ----------------------------------------------------------------------------------------------
class BlockScaler(TransformerMixin, BaseEstimator):
    """Multiply a whole block of features by ONE number so that its total variance equals
    `total_variance`. Relations between the features inside the block do not change."""

    def __init__(self, total_variance=1.0):
        self.total_variance = total_variance

    def fit(self, X, y=None):
        current = float(np.var(X, axis=0).sum())
        self.weight_ = float(np.sqrt(self.total_variance / current)) if current > 0 else 1.0
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X) * self.weight_


def build_pipeline(layout, fusion="balanced", memory=None):
    """Create the full model: scaling -> (PCA on HOG) -> block balancing -> SVM.

    layout : [(descriptor name, first column, last column + 1), ...]
    fusion : 'balanced' = every descriptor has the same total variance (our correction)
             'naive'    = V2 behaviour: scale all columns together, no balancing
    """
    if fusion == "balanced":
        branches = []
        for name, start, stop in layout:
            steps = [("scaler", StandardScaler())]
            if name == "HOG":
                steps.append(("pca", "passthrough"))      # replaced by PCA during the grid search
            steps.append(("balance", BlockScaler(1.0)))
            branches.append((name, Pipeline(steps), slice(start, stop)))
        fusion_step = ColumnTransformer(branches, remainder="drop")
    elif fusion == "naive":
        # The final BlockScaler only changes the GLOBAL scale (so that C and gamma have the same
        # meaning in both modes). HOG still owns almost all of the variance.
        fusion_step = Pipeline([("scaler", StandardScaler()),
                                ("global_scale", BlockScaler(float(len(layout))))])
    else:
        raise ValueError(fusion)
    return Pipeline([("fusion", fusion_step), ("svm", SVC())], memory=memory)


def build_grid(layout, cfg, fusion="balanced"):
    """Hyperparameter values tried by GridSearchCV (see the explanation in the notebook)."""
    grid = cfg["grid"]
    base = {}
    if fusion == "balanced" and any(name == "HOG" for name, _, _ in layout):
        base["fusion__HOG__pca"] = ["passthrough" if v is None else
                                    PCA(n_components=v, svd_solver="full", random_state=cfg["seed"])
                                    for v in grid["hog_pca_variance"]]
    return [{**base, "svm__kernel": ["linear"], "svm__C": grid["linear_C"]},
            {**base, "svm__kernel": ["rbf"], "svm__C": grid["rbf_C"], "svm__gamma": grid["rbf_gamma"]}]


def readable_params(params):
    """Turn GridSearchCV parameters into simple values that can be shown and saved as JSON."""
    pca = params.get("fusion__HOG__pca", None)
    return dict(kernel=params["svm__kernel"], C=params["svm__C"],
                gamma=params.get("svm__gamma", "not used") if params["svm__kernel"] == "rbf" else "not used",
                hog_pca="none" if pca is None or isinstance(pca, str) else f"{pca.n_components:.0%} variance")


# ----------------------------------------------------------------------------------------------
# 2. Grouped splits
# ----------------------------------------------------------------------------------------------
def inner_splits(fold_ids):
    """Inner CV = leave one SHARED fold out. Because a tablet never crosses shared folds,
    the inner CV is automatically grouped as well."""
    return [(np.where(fold_ids != f)[0], np.where(fold_ids == f)[0]) for f in np.unique(fold_ids)]


# ----------------------------------------------------------------------------------------------
# 3. Calibrated SVM: SVM score -> probability -> decision threshold
# ----------------------------------------------------------------------------------------------
def best_f2_threshold(y, p):
    """Threshold maximising F2 (recall counts more than precision). Ties -> highest threshold,
    which means fewer false alarms for the same F2."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    scores = np.array([fbeta_score(y, p >= t, beta=2, zero_division=0) for t in grid])
    return float(grid[np.where(scores >= scores.max() - 1e-12)[0][-1]])


class PlattCalibrator:
    """Platt calibration = 1-D logistic regression: SVM score -> probability.

    A NEGATIVE slope means that, on inner predictions, higher scores were given to normal tablets.
    Using it would silently reverse the ranking and could make a below-chance model look good.
    In that case we return the defective rate of the training images for every image.
    This says 'the calibration failed'. It does NOT prove that the ranking of the SVM is useless."""

    def fit(self, scores, y):
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.asarray(scores).reshape(-1, 1), y)
        self.slope_, self.intercept_ = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        self.usable_, self.base_rate_ = self.slope_ > 0, float(np.mean(y))
        return self

    def predict(self, scores):
        scores = np.asarray(scores, dtype=float)
        if not self.usable_:
            return np.full(len(scores), getattr(self, "base_rate_", 0.5))
        return 1.0 / (1.0 + np.exp(-np.clip(self.slope_ * scores + self.intercept_, -500, 500)))


class CalibratedSVM:
    """Tuned SVM pipeline + Platt calibration + F2 threshold, all learned with grouped inner folds.

    RELATIVE SCORE. The level of SVM scores depends on the defective rate of the images used to train
    that SVM. When the scores of several inner folds are pooled, this level can hide or reverse the
    ranking that exists inside every fold (Simpson's paradox). Before calibration, each score is
    therefore measured relative to the scores that the SAME SVM gives to its OWN training images:
        relative = (score - mean of training scores) / standard deviation of training scores
    No label and no information of the predicted images is used."""

    def __init__(self, names, layout, cfg, fusion="balanced", memory=None, n_jobs=-1):
        self.names, self.layout, self.cfg = list(names), list(layout), cfg
        self.fusion, self.memory, self.n_jobs = fusion, memory, n_jobs

    def fit(self, X, y, fold_ids):
        splits = inner_splits(np.asarray(fold_ids))
        search = GridSearchCV(build_pipeline(self.layout, self.fusion, self.memory),
                              build_grid(self.layout, self.cfg, self.fusion),
                              cv=splits, scoring="roc_auc", n_jobs=self.n_jobs, refit=True,
                              error_score="raise")
        search.fit(X, y)
        self.inner_auc_ = float(search.best_score_)
        self.params_ = readable_params(search.best_params_)
        # Relative scores of images NOT used to fit the SVM that scores them (grouped).
        scores = np.full(len(y), np.nan)
        for a, b in splits:
            inner = clone(search.best_estimator_).fit(X[a], y[a])
            mean, sd = self.score_level(inner.decision_function(X[a]))
            scores[b] = (inner.decision_function(X[b]) - mean) / sd
        assert np.isfinite(scores).all(), "Some images did not receive an inner prediction."
        self.platt_ = PlattCalibrator().fit(scores, y)
        self.thr_f2_ = best_f2_threshold(y, self.platt_.predict(scores))
        self.pipeline_ = search.best_estimator_
        self.mean_, self.sd_ = self.score_level(self.pipeline_.decision_function(X))
        self.pipeline_.set_params(memory=None)             # do not store a temporary cache path
        self.memory = None
        return self

    @staticmethod
    def score_level(training_scores):
        """Mean and standard deviation of the scores an SVM gives to its own training images."""
        return float(np.mean(training_scores)), max(float(np.std(training_scores)), 1e-9)

    def decision_function(self, X):
        """Raw SVM score (used for the AUC inside a fold)."""
        return self.pipeline_.decision_function(X)

    def relative_score(self, X):
        # Models saved before this correction have no mean_ / sd_: they keep their old behaviour.
        return (self.decision_function(X) - getattr(self, "mean_", 0.0)) / getattr(self, "sd_", 1.0)

    def predict_proba_defective(self, X):
        return self.platt_.predict(self.relative_score(X))

    # Shared team interface: images / files -> P(defective)
    def predict_proba(self, images):
        """`images`: uint8 RGB array (n, 224, 224, 3) prepared with pv_features.load_images."""
        feats = extract_descriptors(images)
        return self.predict_proba_defective(concatenate(feats, self.names))

    def predict_proba_files(self, paths):
        return self.predict_proba(load_images(paths, self.cfg["image_size"], self.cfg["resize_mode"]))


# ----------------------------------------------------------------------------------------------
# 4. Nested, grouped cross-validation
# ----------------------------------------------------------------------------------------------
def nested_cv(names, features, y, fold_ids, cfg, fusion="balanced", memory=None, n_jobs=-1, verbose=True):
    """OUTER loop: each shared fold is held out once for an honest score.
    INNER loop: all learning decisions (scaling, PCA, C, gamma, kernel, calibration, threshold)
    use only the other folds."""
    X, layout = concatenate(features, names), block_layout(features, names)
    n = len(y)
    out = dict(names=list(names), fusion=fusion, score=np.full(n, np.nan), p=np.full(n, np.nan),
               thr_f2=np.full(n, np.nan), fold_info=[])
    for f in np.unique(fold_ids):
        t0 = time.time()
        tr, te = np.where(fold_ids != f)[0], np.where(fold_ids == f)[0]
        model = CalibratedSVM(names, layout, cfg, fusion, memory, n_jobs).fit(X[tr], y[tr], fold_ids[tr])
        out["score"][te] = model.decision_function(X[te])
        out["p"][te] = model.predict_proba_defective(X[te])
        out["thr_f2"][te] = model.thr_f2_
        out["fold_info"].append(dict(fold=int(f), n_train=len(tr), n_held_out=len(te),
                                     inner_auc=model.inner_auc_, thr_f2=model.thr_f2_,
                                     calibration_usable=model.platt_.usable_,
                                     one_class_05=len(np.unique(out["p"][te] >= 0.5)) == 1,
                                     one_class_f2=len(np.unique(out["p"][te] >= model.thr_f2_)) == 1, **model.params_))
        if verbose:
            print(f"   fold {f}: held-out AUC {roc_auc_score(y[te], out['score'][te]):.3f} | "
                  f"{model.params_} | {time.time() - t0:.0f}s")
    assert np.isfinite(out["p"]).all(), "Some images did not receive an out-of-fold prediction."
    return out


def auto_select(cv_results, fold_ids):
    """Honest estimate of the whole recipe 'choose the best descriptor combination, then train it'.

    In every outer fold the combination is chosen by its INNER AUC only, so the held-out fold
    never influences the choice. (Equal AUC -> the combination with fewer descriptors.)"""
    first = next(iter(cv_results.values()))
    out = dict(names=["chosen inside each fold"], fusion="balanced", fold_info=[],
               **{key: np.full(len(fold_ids), np.nan) for key in ("score", "p", "thr_f2")})
    for k, info in enumerate(first["fold_info"]):
        inner = {name: res["fold_info"][k]["inner_auc"] for name, res in cv_results.items()}
        chosen = max(inner, key=lambda n: (inner[n], -len(cv_results[n]["names"])))
        te = np.where(fold_ids == info["fold"])[0]
        for key in ("score", "p", "thr_f2"):
            out[key][te] = cv_results[chosen][key][te]
        out["fold_info"].append({**cv_results[chosen]["fold_info"][k], "chosen": chosen})
    return out
