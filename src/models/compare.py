"""Run fixed, sequential development-only model comparisons."""
import argparse
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, log_loss, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from src.data.audit import ROOT
from src.data.eda import save
from src.features.pipeline import development, engineer, get_folds, preprocess

METRICS = {"roc_auc": roc_auc_score, "average_precision": average_precision_score,
           "log_loss": log_loss, "brier": brier_score_loss}
THRESHOLD_METRICS = {"accuracy": accuracy_score, "precision": precision_score,
                     "recall": recall_score, "f1": f1_score}
OUTPUT = ROOT / "outputs"


def models(phase):
    if phase == "baseline":
        return {"dummy": (lambda: DummyClassifier(strategy="prior"), ["baseline"]),
                "logistic": (lambda: LogisticRegression(max_iter=500, random_state=42),
                             ["baseline", "engineered"])}
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier

    return {
        "xgboost": (lambda: XGBClassifier(n_estimators=240, max_depth=4, learning_rate=.05,
                     n_jobs=2, random_state=42, tree_method="hist", eval_metric="logloss"),
                     ["baseline", "engineered"]),
        "lightgbm": (lambda: LGBMClassifier(n_estimators=240, num_leaves=24, max_depth=6,
                      learning_rate=.05, n_jobs=2, random_state=42, verbosity=-1,
                      deterministic=True, force_col_wise=True), ["baseline", "engineered"]),
        "catboost": (lambda: CatBoostClassifier(iterations=260, depth=5, learning_rate=.08,
                      thread_count=2, random_seed=42, verbose=False, allow_writing_files=False),
                      ["engineered"]),
    }


def rss_mib():
    return psutil.Process().memory_info().rss / 2**20


def run_candidate(factory, label, features, data, target, folds):
    results = []
    oof = np.full(len(target), np.nan)
    for fold in np.unique(folds):
        train, validation = folds != fold, folds == fold
        available = psutil.virtual_memory().available / 2**30
        if available < 1.0:
            raise MemoryError(f"Only {available:.2f} GiB available before fitting")
        estimator = factory()
        pipeline = make_pipeline(preprocess(data, linear=label == "logistic"), estimator)
        before = rss_mib()
        started = perf_counter()
        pipeline.fit(data.loc[train], target.loc[train])
        fit_s = perf_counter() - started
        after_fit = rss_mib()
        started = perf_counter()
        probability = pipeline.predict_proba(data.loc[validation])[:, 1]
        predict_s = perf_counter() - started
        oof[validation] = probability
        y = target.loc[validation]
        preds = probability >= .5
        row = {"model": label, "features": features, "fold": int(fold), "fit_s": fit_s,
               "predict_s": predict_s, "available_before_gib": available,
               "rss_before_mib": before, "rss_after_fit_mib": after_fit,
               "rss_after_predict_mib": rss_mib()}
        row.update({name: metric(y, probability) for name, metric in METRICS.items()})
        for name, metric in THRESHOLD_METRICS.items():
            kwargs = {} if name == "accuracy" else {"zero_division": 0}
            row[name] = metric(y, preds, **kwargs)
        results.append(row)
        print(f"{label}/{features} fold {fold}: AUC {row['roc_auc']:.4f}, fit {fit_s:.2f}s", flush=True)
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete or invalid OOF predictions")
    return pd.DataFrame(results), oof


def charts(predictions, phase):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    roc, pr, reliability, gains = axes.ravel()
    target = predictions.pop("target").to_numpy()
    roc.plot([0, 1], [0, 1], "--", color="gray")
    pr.axhline(target.mean(), linestyle="--", color="gray")
    reliability.plot([0, 1], [0, 1], "--", color="gray")
    gains.plot([0, 1], [0, 1], "--", color="gray")
    for label, scores in predictions.items():
        if label.startswith("dummy"):
            continue
        fpr, tpr, _ = roc_curve(target, scores)
        roc.plot(fpr, tpr, label=label)
        precision, recall, _ = precision_recall_curve(target, scores)
        pr.plot(recall, precision)
        fraction_positive, mean_predicted = calibration_curve(target, scores, n_bins=10, strategy="quantile")
        reliability.plot(mean_predicted, fraction_positive, marker=".", linewidth=1)
        # Ties receive their expected cumulative capture under random tie-breaking.
        grouped = pd.DataFrame({"y": target, "score": scores}).groupby("score").y.agg(["size", "sum"])
        grouped = grouped.sort_index(ascending=False)
        gains.plot(np.r_[0, grouped["size"].cumsum()/len(target)],
                   np.r_[0, grouped["sum"].cumsum()/target.sum()])
    roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    pr.set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    reliability.set(xlabel="Mean predicted probability", ylabel="Observed churn fraction", title="Reliability (quantile bins)")
    gains.set(xlabel="Share of customers ranked", ylabel="Share of observed churn captured", title="Cumulative gains")
    roc.legend(fontsize=8)
    save(fig, f"models_{phase}")


def main(phase):
    base, target = development()
    folds = get_folds(target)
    engineered = engineer(base)
    predictions = pd.DataFrame({"target": target})
    rows = []
    with threadpool_limits(limits=2):
        for label, (factory, feature_sets) in models(phase).items():
            for features in feature_sets:
                data = base if features == "baseline" else engineered
                result, oof = run_candidate(factory, label, features, data, target, folds)
                rows.append(result)
                predictions[f"{label}/{features}"] = oof
    fold_results = pd.concat(rows, ignore_index=True)
    fold_results.to_csv(OUTPUT / "metrics" / f"{phase}_folds.csv", index=False)
    predictions.to_csv(OUTPUT / "metrics" / f"{phase}_oof.csv", index=False)
    if phase == "advanced":
        baseline_oof = pd.read_csv(OUTPUT / "metrics/baseline_oof.csv")
        if not np.array_equal(predictions.target, baseline_oof.target):
            raise ValueError("Development OOF rows do not align")
        baseline_folds = pd.read_csv(OUTPUT / "metrics/baseline_folds.csv")
        fold_results = pd.concat([baseline_folds, fold_results], ignore_index=True)
        predictions = pd.concat([baseline_oof, predictions.drop(columns="target")], axis=1)
    columns = [*METRICS, *THRESHOLD_METRICS, "fit_s", "predict_s"]
    summary = fold_results.groupby(["model", "features"])[columns].agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.to_csv(OUTPUT / "tables" / f"{phase}_comparison.csv")
    charts(predictions, phase)
    print(summary[["roc_auc_mean", "average_precision_mean", "brier_mean"]].round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["baseline", "advanced"])
    args = parser.parse_args()
    main(args.phase)
