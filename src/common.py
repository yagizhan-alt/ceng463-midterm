"""Shared utilities for the CENG 463 take-home midterm.

Everything that must be identical across Questions 1, 2, 4 and 5 lives here:
data loading, the fixed train/validation/test split, the preprocessing
pipelines and the metric helpers. Every script imports from this module so the
split and preprocessing can never silently diverge between questions.
"""
from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, KBinsDiscretizer,
                                   OneHotEncoder, OrdinalEncoder,
                                   StandardScaler)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 463
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"
TAB = RES / "tables"
FIG = RES / "figures"
for p in (TAB, FIG):
    p.mkdir(parents=True, exist_ok=True)

ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education-num",
              "marital-status", "occupation", "relationship", "race", "sex",
              "capital-gain", "capital-loss", "hours-per-week",
              "native-country", "income"]
# Columns removed before modelling (justified in Q1a / report Sec. 2):
#  fnlwgt     - census sampling weight, describes the survey design, not the person
#  education  - one-to-one duplicate of education-num (ordinal years of schooling)
DROP_COLS = ["fnlwgt", "education"]
NUM_COLS = ["age", "education-num", "capital-gain", "capital-loss",
            "hours-per-week"]
CAT_COLS = ["workclass", "marital-status", "occupation", "relationship",
            "race", "sex", "native-country"]
SKEWED = ["capital-gain", "capital-loss"]
TARGET = "income"
CLASS_NAMES = ["<=50K", ">50K"]


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_adult_raw() -> pd.DataFrame:
    """Raw UCI Adult file (48,842 rows), '?' converted to NaN."""
    df = pd.read_csv(DATA / "adult.data", header=None, names=ADULT_COLS,
                     skipinitialspace=True, na_values="?")
    df[TARGET] = df[TARGET].str.strip().str.rstrip(".")
    return df


def load_adult() -> tuple[pd.DataFrame, pd.Series]:
    """Adult after the two *row-wise, label-free* cleaning steps that are safe
    to do before splitting: exact-duplicate removal and dropping two columns.
    Neither step looks at the label or at any statistic of other rows."""
    df = load_adult_raw()
    df = df.drop_duplicates().reset_index(drop=True)
    y = (df[TARGET] == ">50K").astype(int)
    X = df.drop(columns=[TARGET] + DROP_COLS)
    return X, y


def get_split(X: pd.DataFrame, y: pd.Series, seed: int = SEED):
    """Fixed stratified 60/20/20 split; identical for Q1, Q2, Q4, Q5."""
    X_tmp, X_te, y_tmp, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def adult_split():
    X, y = load_adult()
    return get_split(X, y)


# ----------------------------------------------------------------------------
# Preprocessing (everything is fitted inside a Pipeline -> training data only)
# ----------------------------------------------------------------------------
def _cat_pipe():
    return Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=20, sparse_output=False)),
    ])


def make_linear_preprocessor() -> ColumnTransformer:
    """For distance/gradient based models (LR, k-NN, GaussianNB):
    median imputation, log1p for the two zero-inflated money columns,
    standardisation, one-hot for categoricals (rare levels pooled,
    unseen levels -> 'infrequent')."""
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    num_plain = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    plain = [c for c in NUM_COLS if c not in SKEWED]
    return ColumnTransformer([
        ("num_skewed", num, SKEWED),
        ("num", num_plain, plain),
        ("cat", _cat_pipe(), CAT_COLS),
    ], verbose_feature_names_out=False)


def make_tree_preprocessor() -> ColumnTransformer:
    """For tree models: no scaling (trees are invariant to monotone
    transforms), median imputation, the same one-hot encoding."""
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_COLS),
        ("cat", _cat_pipe(), CAT_COLS),
    ], verbose_feature_names_out=False)


class UnseenSafeOrdinal(BaseEstimator, TransformerMixin):
    """Ordinal-encode categoricals for CategoricalNB. Levels never seen in the
    training data are mapped to one reserved extra code per column, so the
    model gives them a smoothing-only likelihood instead of crashing."""

    def __init__(self, min_frequency=20):
        self.min_frequency = min_frequency

    def fit(self, X, y=None):
        self.enc_ = OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=-1,
                                   min_frequency=self.min_frequency)
        self.enc_.fit(X)
        Z = self.enc_.transform(X)
        self.n_codes_ = Z.max(axis=0).astype(int) + 1
        return self

    def transform(self, X):
        Z = self.enc_.transform(X)
        for j in range(Z.shape[1]):
            Z[Z[:, j] < 0, j] = self.n_codes_[j]
        return Z.astype(int)


class UnseenAwareCategoricalNB(CategoricalNB):
    """CategoricalNB that reserves one extra category per feature (the
    'unseen' code produced by UnseenSafeOrdinal / out-of-range bins)."""

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X)
        self.min_categories = (X.max(axis=0) + 2).astype(int)
        return super().fit(X, y, sample_weight=sample_weight)


def make_nb_preprocessor(n_bins: int = 10) -> ColumnTransformer:
    """Discrete representation for CategoricalNB: numeric columns are
    quantile-binned (bin edges learned on training data only), categoricals
    are ordinal codes. Missing categoricals become their own level."""
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal",
                                 strategy="quantile",
                                 quantile_method="averaged_inverted_cdf")),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ord", UnseenSafeOrdinal(min_frequency=20)),
    ])
    return ColumnTransformer([("num", num, NUM_COLS), ("cat", cat, CAT_COLS)])


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def scores_of(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def clf_metrics(y_true, y_pred, y_score=None) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred,
                                                 labels=[0, 1],
                                                 zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_0": p[0], "recall_0": r[0], "f1_0": f[0],
        "precision_1": p[1], "recall_1": r[1], "f1_1": f[1],
    }
    if y_score is not None and len(np.unique(y_score)) > 1:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    else:
        out["roc_auc"] = np.nan
        out["pr_auc"] = average_precision_score(y_true, np.zeros(len(y_true))) if y_score is None else np.nan
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    out.update({"tn": cm[0, 0], "fp": cm[0, 1], "fn": cm[1, 0], "tp": cm[1, 1]})
    return out


def timed_fit(model, X, y):
    t0 = time.perf_counter()
    model.fit(X, y)
    return time.perf_counter() - t0


def timed_predict(model, X):
    t0 = time.perf_counter()
    pred = model.predict(X)
    return pred, time.perf_counter() - t0


# ----------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------
def save_table(df: pd.DataFrame, name: str, float_fmt: str = "%.4f",
               index: bool = False, caption: str | None = None):
    """Save a table both as CSV (machine readable) and as a LaTeX tabular."""
    df.to_csv(TAB / f"{name}.csv", index=index)
    tex = df.to_latex(index=index, float_format=lambda v: float_fmt % v,
                      escape=True)
    (TAB / f"{name}.tex").write_text(tex)


def save_json(obj, name: str):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=conv))


def load_json(name: str):
    return json.loads((RES / f"{name}.json").read_text())


def env_summary() -> dict:
    import platform
    import sklearn, scipy, matplotlib
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
    }
