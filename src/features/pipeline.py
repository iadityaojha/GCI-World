"""Feature transformations and reproducible development folds."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import yaml

from src.data.audit import CONFIG, LOCAL, ROOT

RATIO_FEATURES = {
    "combined_failure_per_attempt": ("drop_blk_Mean", "attempt_Mean", True),
    "voice_drops_per_attempt": ("drop_vce_Mean", "plcd_vce_Mean", True),
    "voice_blocks_per_attempt": ("blck_vce_Mean", "plcd_vce_Mean", True),
    "usage_vs_3m_ratio": ("mou_Mean", "avg3mou", False),
    "usage_vs_6m_ratio": ("mou_Mean", "avg6mou", False),
    "revenue_vs_3m_ratio": ("rev_Mean", "avg3rev", False),
}


def safe_ratio(numerator, denominator, unit_interval=False):
    result = numerator.where(numerator.ge(0)) / denominator.where(denominator.gt(0))
    result = result.where(np.isfinite(result))
    return result.where(result.le(1)) if unit_interval else result


def engineer(data):
    derived = {}
    for name, (numerator, denominator, bounded) in RATIO_FEATURES.items():
        derived[name] = safe_ratio(data[numerator], data[denominator], bounded)
    derived["long_tenure_old_equipment"] = (
        data.months.gt(24) & data.eqpdays.gt(365)
    ).astype(float).where(data[["months", "eqpdays"]].notna().all(axis=1))
    return data.assign(**derived)


def development():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    data = pd.read_pickle(LOCAL / "development.pkl")
    audit = pd.read_csv(ROOT / "outputs/tables/feature_audit.csv")
    columns = audit.query("treatment == 'candidate'").feature.tolist()
    return data[columns].replace([np.inf, -np.inf], np.nan), data[cfg["schema"]["target"]]


def get_folds(y):
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    path = LOCAL / "cv_folds.npy"
    fold_ids = np.full(len(y), -1, dtype=np.int8)
    splitter = StratifiedKFold(n_splits=cfg["validation"]["development_folds"],
                              shuffle=True, random_state=cfg["random_seed"])
    for fold, (_, validation) in enumerate(splitter.split(np.zeros(len(y)), y)):
        fold_ids[validation] = fold
    if np.any(fold_ids < 0):
        raise ValueError("Incomplete fold assignment")
    if path.exists() and not np.array_equal(np.load(path, allow_pickle=False), fold_ids):
        raise ValueError("Existing development folds differ")
    if not path.exists():
        np.save(path, fold_ids, allow_pickle=False)
    return fold_ids


def preprocess(data, linear):
    numeric = data.select_dtypes(include="number").columns.tolist()
    categorical = data.columns.difference(numeric, sort=False).tolist()
    steps = [SimpleImputer(strategy="median", add_indicator=True)]
    if linear:
        steps.append(StandardScaler())
    return ColumnTransformer([
        ("numeric", make_pipeline(*steps), numeric),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="__missing__"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=True),
        ), categorical),
    ], sparse_threshold=1.0)


if __name__ == "__main__":
    base, target = development()
    print(json.dumps({"baseline_features": len(base.columns), "engineered_features": len(engineer(base).columns),
                      "fold_sizes": np.bincount(get_folds(target)).tolist()}))
