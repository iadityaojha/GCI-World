"""Run the fixed Prompt 10B.3 development comparisons without opening the holdout."""
import os
from itertools import combinations
from time import perf_counter

import psutil

from src.evaluation import controlled_improvement as shared


ROOT, OUTPUT = shared.ROOT, shared.OUTPUT
RUN = OUTPUT / "prompt10b3"
PROTOCOL_HASH = "04f72cb9d28418160e37e189d25443a7e4ec920c65e3469d2b9c274cf06bd13f"
LGBM, CATBOOST, BLEND, BEHAVIOR = "LightGBM", "CatBoost", "50:50 blend", "LightGBM + historical call intensity"


def verify_inputs(protocol, earlier, local, latest):
    shared.protection(earlier)
    for name, expected in protocol["input_hashes"].items():
        shared.ensure(shared.digest(ROOT / name) == expected, f"Input fingerprint mismatch: {name}")
    shared.ensure(shared.existing_checkpoint("learning_curve") is not None, "Missing verified learning reference.")
    saved = shared.read_json(shared.RUN / "provenance_verification.json")
    shared.ensure(saved["strict_tail_holdout"] and saved["source_notebook_sha256"] ==
                  shared.digest(shared.COLAB_NOTEBOOK), "Prompt 09D provenance mismatch.")
    for name, expected in saved["saved_table_sha256"].items():
        shared.ensure(shared.digest(OUTPUT / "tables" / name) == expected, f"Prompt 09D output mismatch: {name}")
    historical = shared.source_map(shared.RUN / "provenance/Final_Analysis.ipynb")
    shared.ensure(all(local.get(k) == v for k, v in historical.items()) and
                  all(local.get(k) == v for k, v in latest.items() if k.startswith("review-")),
                  "Primary notebook source provenance mismatch.")


def fit_component(label, config, frame, y, fit, cal, evaluation):
    import numpy as np
    from scipy.special import logit
    from sklearn.linear_model import LogisticRegression

    from src.features.pipeline import preprocess

    joined = np.r_[fit, cal, evaluation]
    shared.ensure(len(joined) == len(y) and np.array_equal(np.sort(joined), np.arange(len(y))),
                  "Invalid or overlapping component membership.")
    available = shared.guard()
    if label == CATBOOST:
        from catboost import CatBoostClassifier

        model = CatBoostClassifier(**config["parameters"], iterations=config["trees"], thread_count=2,
                                   random_seed=42, bootstrap_type="Bernoulli", verbose=False,
                                   allow_writing_files=False)
        predict = lambda matrix: model.predict_proba(matrix, thread_count=2)[:, 1]
    else:
        model = shared.fit_estimator(config["parameters"], config["trees"])
        predict = lambda matrix: model.booster_.predict(matrix, num_threads=2)
    start = perf_counter()
    processor = preprocess(frame, linear=False)
    matrix = processor.fit_transform(frame.iloc[fit]).astype(np.float32)
    model.fit(matrix, y[fit])
    fit_s = perf_counter() - start
    to_logits = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    train_logits = to_logits(predict(matrix))
    del matrix
    start = perf_counter()
    raw_cal = predict(processor.transform(frame.iloc[cal]).astype(np.float32))
    calibrator = LogisticRegression(C=1e6, max_iter=300).fit(to_logits(raw_cal), y[cal])
    cal_s = perf_counter() - start
    start = perf_counter()
    raw_eval = predict(processor.transform(frame.iloc[evaluation]).astype(np.float32))
    probability = calibrator.predict_proba(to_logits(raw_eval))[:, 1]
    predict_s = perf_counter() - start
    fitted = calibrator.predict_proba(train_logits)[:, 1]
    shared.ensure(np.isfinite(probability).all() and np.isfinite(fitted).all(), "Nonfinite model probabilities.")
    return probability, fitted, raw_eval, dict(fit_s=fit_s, calibration_s=cal_s,
                                               predict_s=predict_s, available_gib=available,
                                               sampled_rss_mib=psutil.Process().memory_info().rss / 2**20)


def classification(y, p):
    import numpy as np
    from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                                 f1_score, log_loss, precision_score, recall_score, roc_auc_score)

    positive = p >= .5
    bins = np.minimum((10 * p).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=y - p, minlength=10)).sum() / len(y)
    return dict(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                accuracy=accuracy_score(y, positive), precision=precision_score(y, positive, zero_division=0),
                recall=recall_score(y, positive, zero_division=0), f1=f1_score(y, positive, zero_division=0),
                brier=brier_score_loss(y, p), log_loss=log_loss(y, p), ece10=ece, mean_probability=p.mean())


def queue_weights(scores, count):
    import numpy as np

    cutoff = np.partition(scores, len(scores) - count)[-count]
    above, tied = scores > cutoff, scores == cutoff
    result = above.astype(float) + tied * (count - above.sum()) / tied.sum()
    shared.ensure(np.isclose(result.sum(), count), "Unmatched contact capacity.")
    return result


def targeting(y, revenue, predictions, capacities, scope):
    import numpy as np

    eligible = np.isfinite(revenue) & (revenue > 0)
    value = revenue[eligible]
    amount = value * y[eligible]
    scores = {name: p[eligible] * value for name, p in predictions.items()}
    total = amount.sum()
    rows, overlap = [], []
    for reach in capacities:
        n = int(reach * len(value))
        baseline = 100 * (queue_weights(value, n) * amount).sum() / total
        queues = {name: queue_weights(score, n) for name, score in scores.items()}
        for name, weight in queues.items():
            captured = (weight * amount).sum()
            ratio = 100 * captured / total
            rows.append(dict(scope=scope, model=name, capacity=reach, eligible=len(value), contacts=n,
                             captured_mu=captured, coverage_pct=ratio, revenue_only_pct=baseline,
                             increment_pp=ratio-baseline))
        for left, right in combinations(queues, 2):
            # Products give expected shared selections for independent random selection within boundary ties.
            common = (queues[left] * queues[right]).sum()
            overlap.append(dict(scope=scope, capacity=reach, left=left, right=right, contacts=n,
                                expected_shared_contacts=common, overlap_pct=100*common/n))
    return rows, overlap


def error_overlap(y, predictions, scope):
    import numpy as np

    rows = []
    for (left, a), (right, b) in combinations(predictions.items(), 2):
        error_a, error_b = (a >= .5) != y, (b >= .5) != y
        rows.append(dict(scope=scope, left=left, right=right, rows=len(y), score_r=np.corrcoef(a,b)[0,1],
                         both_wrong=int((error_a & error_b).sum()), left_only_wrong=int((error_a & ~error_b).sum()),
                         right_only_wrong=int((~error_a & error_b).sum())))
    return rows


def paired(y, revenue, folds, predictions, contrasts, protocol):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score

    reaches = protocol["capacities"]
    eligible = np.isfinite(revenue) & (revenue > 0)
    value, amount = revenue[eligible], revenue[eligible] * y[eligible]
    ranks = {k: (shared.Ranking(p, y), shared.Ranking(p[eligible]*value, amount), (p-y)**2)
             for k, p in predictions.items()}

    def measure(scores, weights):
        auc_rank, value_rank, loss = scores
        count, pos = auc_rank.groups(weights)
        neg = count - pos
        tp, total = np.cumsum(pos), np.cumsum(count)
        auc = np.sum(neg * (tp - pos/2)) / (pos.sum()*neg.sum())
        precision = np.divide(tp,total,out=np.zeros_like(tp),where=total>0)
        ap = np.sum(pos*precision) / pos.sum()
        eligible_weights = weights[eligible]
        return np.array([auc, ap, np.sum(weights*loss)/weights.sum(),
                         *(value_rank.coverage(eligible_weights, reach) for reach in reaches)])

    def deltas(weights):
        data = {k: measure(v, weights) for k, v in ranks.items()}
        return np.stack([data[a]-data[b] for a,b in contrasts])

    unit = np.ones(len(y))
    for k,p in predictions.items():
        np.testing.assert_allclose(measure(ranks[k],unit)[:2],
                                   [roc_auc_score(y,p),average_precision_score(y,p)], atol=1e-12, rtol=0)
    point = deltas(unit)
    pieces = [np.flatnonzero(folds==i) for i in np.unique(folds)]
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    shared.guard()
    samples = np.stack([
        deltas(np.bincount(np.concatenate([rng.choice(k,len(k),replace=True) for k in pieces]),
                          minlength=len(y)).astype(float))
        for _ in range(protocol["bootstrap_replicates"])
    ])
    low, high = np.quantile(samples,[.025,.975],axis=0)
    names = ["roc_auc","average_precision","brier",*(f"coverage_pp_{int(100*k)}" for k in reaches)]
    return pd.DataFrame([dict(model=a, comparator=b, metric=metric, delta=point[i,j],
                              lower95=low[i,j], upper95=high[i,j], replicates=len(samples))
                         for i,(a,b) in enumerate(contrasts) for j,metric in enumerate(names)])


def saved_reference(y, earlier, folds):
    import numpy as np
    import pandas as pd

    scores = np.load(shared.RUN / "private_reference_oof.npy", allow_pickle=False)
    shared.ensure(scores.shape == y.shape and np.isfinite(scores).all(), "Invalid prior reference scores.")
    table = pd.read_csv(OUTPUT / "tables/notebook_prompt10b1_learning_folds.csv")
    table = table.loc[table.subset_seed.eq("full")].set_index("fold")
    for fold, fit, cal, evaluation in shared.outer_memberships(folds,y,earlier):
        actual = tuple(shared.membership_digest(rows) for rows in (fit,cal,evaluation))
        expected = tuple(table.loc[fold, key] for key in ("fit_sha256","calibration_sha256","evaluation_sha256"))
        shared.ensure(actual == expected, "Prior reference partition fingerprint mismatch.")
        np.testing.assert_allclose(table.loc[fold, ["roc_auc","average_precision","brier"]].to_numpy(dtype=float),
                                   [classification(y[evaluation],scores[evaluation])[k]
                                    for k in ("roc_auc","average_precision","brier")],atol=1e-10,rtol=1e-8)
    return scores, table


def add_behavior(data, protocol):
    import numpy as np

    from src.features.pipeline import safe_ratio

    derived, audit = {}, []
    for name,(minutes,calls) in protocol["behaviors"].items():
        n, d = data[minutes], data[calls]
        shared.ensure(name not in data and n.dtype.kind in "fiu" and d.dtype.kind in "fiu",
                     "Behavioral feature schema or unit encoding mismatch.")
        derived[name] = safe_ratio(n.where(np.isfinite(n)), d.where(np.isfinite(d)))
        audit.append(dict(feature=name, available=int(derived[name].notna().sum()),
                          missing=int(derived[name].isna().sum()), nonpositive_calls=int(d.le(0).sum())))
        shared.ensure(derived[name].nunique() > 1, f"No usable development variation: {name}")
    return data.assign(**derived), audit


def run_comparison(experiment, data, y, folds, earlier, protocol, reference):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    start = perf_counter()
    revenue = data.rev_Mean.to_numpy()
    reference_scores, reference_table = reference
    is_ensemble = experiment == "ensemble"
    benchmark = pd.read_csv(OUTPUT / "tables/notebook_nested_fold_metrics.csv")
    behavior, audit = (None, []) if is_ensemble else add_behavior(data, protocol)
    models = [LGBM, CATBOOST, BLEND] if is_ensemble else [LGBM, BEHAVIOR]
    oof = {k: np.full(len(y), np.nan) for k in models}
    metrics, targets, queues, errors, costs = [], [], [], [], []
    for fold, fit, cal, evaluation in shared.outer_memberships(folds,y,earlier):
        predictions, train_auc = {}, {}
        family = [(LGBM,protocol["lightgbm"],data),
                  (CATBOOST,protocol["catboost"][fold],data)] if is_ensemble else [(BEHAVIOR,protocol["lightgbm"],behavior)]
        trains, cost = {}, {}
        if not is_ensemble:
            predictions[LGBM] = reference_scores[evaluation]
            train_auc[LGBM] = reference_table.loc[fold,"train_auc"]
        for label, config, frame in family:
            predictions[label], trains[label], raw, cost[label] = fit_component(label, config, frame, y, fit, cal, evaluation)
            costs.append(dict(fold=fold, model=label, **cost[label]))
            train_auc[label] = roc_auc_score(y[fit],trains[label])
            if label == LGBM:
                np.testing.assert_allclose(predictions[label], reference_scores[evaluation], rtol=1e-8, atol=1e-10)
            if label == CATBOOST:
                historical = benchmark.query("family == 'catboost' and configuration == 'tuned' and fold == @fold").iloc[0]
                current = classification(y[evaluation],raw)
                np.testing.assert_allclose([current[k] for k in ("roc_auc","average_precision","brier","log_loss")],
                                           historical[["roc_auc","average_precision","brier","log_loss"]].to_numpy(dtype=float),
                                           rtol=1e-8, atol=1e-10)
            print(f"{experiment}: fold {fold+1} {label} fit {cost[label]['fit_s']:.2f}s", flush=True)
        if is_ensemble:
            predictions[BLEND] = (predictions[LGBM]+predictions[CATBOOST])/2
            train_auc[BLEND] = roc_auc_score(y[fit], ((trains[LGBM]+trains[CATBOOST])/2))
            costs.append(dict(fold=fold,model=BLEND,
                              **{key: cost[LGBM][key]+cost[CATBOOST][key]
                                 for key in ("fit_s","calibration_s","predict_s")},
                              available_gib=min(v["available_gib"] for v in cost.values()),
                              sampled_rss_mib=max(v["sampled_rss_mib"] for v in cost.values())))
            errors.extend(error_overlap(y[evaluation],predictions,f"fold_{fold+1}"))
        del trains
        for name,p in predictions.items():
            result = classification(y[evaluation],p)
            oof[name][evaluation] = p
            metrics.append(dict(scope=f"fold_{fold+1}",model=name,rows=len(evaluation),train_auc=train_auc[name],
                                auc_gap=train_auc[name]-result["roc_auc"],**result))
        a,b = targeting(y[evaluation],revenue[evaluation],predictions,protocol["capacities"],f"fold_{fold+1}")
        targets.extend(a)
        if is_ensemble:
            queues.extend(b)
    shared.ensure(all(np.isfinite(p).all() for p in oof.values()), "Incomplete OOF scores.")
    for name,p in oof.items():
        train_auc = np.mean([k["train_auc"] for k in metrics if k["model"] == name])
        result = classification(y,p)
        metrics.append(dict(scope="pooled",model=name,rows=len(y),train_auc=train_auc,
                            auc_gap=train_auc-result["roc_auc"],**result))
    a,b = targeting(y,revenue,oof,protocol["capacities"],"pooled")
    targets.extend(a)
    if is_ensemble:
        queues.extend(b)
        errors.extend(error_overlap(y,oof,"pooled"))
        saved = pd.read_csv(OUTPUT / "tables/notebook_calibration.csv").query("family == 'catboost' and method == 'sigmoid'").iloc[0]
        for metric in ("roc_auc","average_precision","brier","log_loss"):
            mean = np.mean([row[metric] for row in metrics if row["scope"]!="pooled" and row["model"]==CATBOOST])
            np.testing.assert_allclose(mean,float(saved[metric]),atol=1e-10,rtol=1e-8)
    contrasts = [(BLEND,LGBM),(BLEND,CATBOOST)] if is_ensemble else [(BEHAVIOR,LGBM)]
    intervals = paired(y,revenue,folds,oof,contrasts,protocol)
    return dict(metrics=pd.DataFrame(metrics),targeting=pd.DataFrame(targets),intervals=intervals,
                resources=pd.DataFrame(costs),**({"errors":pd.DataFrame(errors),"overlap":pd.DataFrame(queues)}
                                               if is_ensemble else {"feature_audit":pd.DataFrame(audit)})), perf_counter()-start


def main():
    shared.guard(wait_seconds=0)
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name] = "2"
    from threadpoolctl import threadpool_limits

    protocol_path = RUN / "protocol.json"
    shared.ensure(shared.digest(protocol_path) == PROTOCOL_HASH, "Predeclared protocol fingerprint mismatch.")
    protocol = shared.read_json(protocol_path)
    earlier = shared.read_json(shared.RUN / "protocol.json")
    shared.ensure(protocol["fold_calibration_seeds"] == earlier["outer_calibration_seeds"] and
                  protocol["calibration_fraction"] == earlier["calibration_fraction"], "Partition protocol mismatch.")
    local, latest = map(shared.source_map, (shared.LOCAL_NOTEBOOK, shared.COLAB_NOTEBOOK))
    frozen = shared.read_json(shared.POLICY)
    shared.ensure(frozen["config"] == protocol["lightgbm"], "Frozen reference configuration mismatch.")
    verify_inputs(protocol, earlier, local, latest)
    _, labels, folds, data, _ = shared.development_inputs(frozen,local)
    y = labels.to_numpy()
    reference = saved_reference(y,earlier,folds)
    with threadpool_limits(limits=2):
        for stage in ("ensemble","behavior"):
            checkpoint = RUN / f"checkpoint_{stage}.json"
            if checkpoint.is_file():
                saved = shared.read_json(checkpoint)
                shared.ensure(saved["protocol_sha256"] == PROTOCOL_HASH and all(
                    shared.digest(ROOT / p) == h for p,h in saved["tables"].items()), "Checkpoint fingerprint mismatch.")
                print(f"Verified completed {stage} checkpoint.",flush=True)
                continue
            tables, duration = run_comparison(stage,data,y,folds,earlier,protocol,reference)
            verify_inputs(protocol,earlier,local,latest)
            files = {}
            for name, frame in tables.items():
                path = OUTPUT / "tables" / f"notebook_prompt10b3_{stage}_{name}.csv"
                temp = path.with_suffix(".tmp")
                frame.to_csv(temp,index=False)
                temp.replace(path)
                files[path.relative_to(ROOT).as_posix()] = shared.digest(path)
            shared.write_json(checkpoint,dict(protocol_sha256=PROTOCOL_HASH,seconds=duration,tables=files,
                                             minimum_available_gib=float(tables["resources"].available_gib.min()),
                                             maximum_sampled_rss_mib=float(tables["resources"].sampled_rss_mib.max())))
            del tables
            print(f"Checkpoint {stage}: {duration:.2f}s",flush=True)


if __name__ == "__main__":
    main()
