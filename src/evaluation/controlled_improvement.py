"""Run the predeclared Prompt 10B.1 development comparisons and Prompt 09D checks."""
import ast
import gc
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, sleep

import psutil


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs"
RUN = OUTPUT / "prompt10b1"
PRIVATE = ROOT / "data/processed"
LOCAL_NOTEBOOK = ROOT / "notebooks/Final_Analysis.ipynb"
COLAB_NOTEBOOK = ROOT / "notebooks/Final_Analysis_Colab.ipynb"
POLICY = OUTPUT / "models/notebook_final_freeze.json"
MODEL = OUTPUT / "models/notebook_final_model.joblib"
PROTOCOL_SHA256 = "a6ae90dc0ccb64902ced0ba312a3183773072492cc6e924c440d06f741a7237c"
TARGET, KEY = "churn", "Customer_ID"
REFERENCE, NATIVE, REGULARIZED = "Reference", "Native missing", "Stronger regularization"
PLOT = "notebook_prompt10b1_learning_curve"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def source_map(path):
    return {cell["id"]: "".join(cell["source"]) for cell in read_json(path)["cells"]}


def ensure(condition, message):
    if not condition:
        raise RuntimeError(message)


def guard(minimum=1.0, wait_seconds=75):
    """Use the notebook's 1 GiB threshold and transient-memory wait."""
    gc.collect()
    deadline = perf_counter() + wait_seconds
    while True:
        available = psutil.virtual_memory().available / 2**30
        if available >= minimum:
            return available
        if perf_counter() >= deadline:
            raise MemoryError(f"Only {available:.3f} GiB available; the existing 1 GiB guard stopped this stage.")
        sleep(5)


def protection(protocol):
    for path, expected in protocol["protected_sha256"].items():
        ensure(digest(ROOT / path) == expected, f"Protected fingerprint mismatch: {path}")


def membership_digest(rows):
    return hashlib.sha256(json.dumps(rows.tolist(), separators=(",", ":")).encode()).hexdigest()


def source_function(source, name, namespace):
    tree = ast.parse(source)
    definition = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[definition], type_ignores=[]), name, "exec"), namespace)
    return namespace[name]


def development_inputs(frozen, local):
    import numpy as np
    import pandas as pd

    from src.features.pipeline import RATIO_FEATURES, engineer, get_folds

    manifest = read_json(PRIVATE / "split.json")
    positions = np.array(manifest["development_positions"], dtype=int)
    protected = np.array(manifest["holdout_positions"], dtype=int)
    ensure(len(positions) == 80_000 and len(protected) == 20_000
           and np.array_equal(np.sort(np.r_[positions, protected]), np.arange(100_000))
           and np.all(np.diff(positions) > 0), "Invalid or overlapping source membership.")
    for key, rows in (("development", positions), ("holdout", protected)):
        ensure(membership_digest(rows) == frozen[f"{key}_membership_sha256"], f"{key} membership mismatch.")
    ensure(manifest["source_sha256"] == frozen["source_sha256"], "Manifest source hash mismatch.")
    telecom = ROOT / "05. Final Assignment (due Nov 28)/Final Assignment/telecom"
    paths = {name: telecom / f"{name.title()}.csv" for name in ("client", "record")}
    for name, path in paths.items():
        ensure(digest(path) == frozen["source_sha256"][name], f"{path.name} fingerprint mismatch.")
    excluded = {"long_tenure_old_equipment", *RATIO_FEATURES}
    raw_columns = [f for f in frozen["feature_set"] if f not in excluded]
    raw_set = set(raw_columns)
    guard(wait_seconds=0)
    record = pd.read_csv(paths["record"], usecols=lambda c: c in raw_set | {TARGET, KEY},
                         skiprows=set((protected + 1).tolist()))
    client = pd.read_csv(paths["client"], usecols=lambda c: c in raw_set | {KEY})
    ensure(record[KEY].is_unique and client[KEY].is_unique and len(record) == len(positions)
           and record[KEY].notna().all() and client[KEY].notna().all(), "Invalid development join keys.")
    joined = record.merge(client, on=KEY, how="left", sort=False, validate="one_to_one", indicator=True)
    ensure(joined["_merge"].eq("both").all() and np.array_equal(joined[KEY], record[KEY]), "Development join mismatch.")
    del record, client
    target = joined.pop(TARGET)
    ensure(target.notna().all() and target.isin([0, 1]).all() and target.sum() == 39_650, "Development target mismatch.")
    folds = get_folds(target)
    tree = ast.parse(local["analysis-7"])
    assignments = {node.targets[0].id: node.value for node in tree.body if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}
    nonnegative = set(ast.literal_eval(assignments["NONNEGATIVE"].args[0].func.value).split())
    sensitive = set(ast.literal_eval(assignments["SENSITIVE"].args[0].func.value).split())
    undocumented = ast.literal_eval(assignments["UNDOCUMENTED"])
    ensure(not (raw_set & (sensitive | undocumented | {KEY, TARGET, "source_position"})), "Forbidden predictor.")
    raw = joined[raw_columns].replace([np.inf, -np.inf], np.nan)
    del joined
    for col in nonnegative & raw_set:
        raw[col] = raw[col].where(raw[col].ge(0))
    engineered = engineer(raw)
    ensure(list(engineered.columns) == frozen["feature_set"], "Frozen predictor order mismatch.")
    return positions, target, folds, engineered, sensitive


def fit_estimator(parameters, trees):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(**parameters, n_estimators=trees, n_jobs=2, random_state=42,
                          verbosity=-1, deterministic=True, force_col_wise=True, subsample_freq=1)


def verify_prompt09d(local, latest, frozen, inputs):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from joblib import load
    from scipy.special import logit
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from sklearn.model_selection import train_test_split
    from threadpoolctl import threadpool_limits

    from src.features.pipeline import preprocess

    start = perf_counter()
    positions, target, folds, engineered, sensitive = inputs
    scratch = RUN / "replay_tables"
    scratch.mkdir(exist_ok=True)
    lowest_ram = []
    fit_rows, cal_rows = train_test_split(np.arange(len(target)), test_size=.20, stratify=target,
                                          random_state=frozen["split_seeds"]["fit"])
    def build(family, parameters, trees):
        ensure(family == "lightgbm", "Unexpected estimator in provenance replay.")
        lowest_ram.append(guard())
        print(f"Prompt 09D replay fit {len(lowest_ram)}/26, RAM {lowest_ram[-1]:.3f} GiB", flush=True)
        return fit_estimator(parameters, trees)

    namespace = dict(np=np, pd=pd, plt=plt, hashlib=hashlib, json=json,
                     TABLES=scratch, THREADS=2, SEED=42, KEY=KEY, TARGET=TARGET,
                     development_source_positions=positions, development=engineered, engineered=engineered,
                     target=target, folds=folds, SENSITIVE=sensitive, frozen=frozen, preprocess=preprocess,
                     build_estimator=build, model_path=MODEL, fit_rows=fit_rows, cal_rows=cal_rows,
                     threadpool_limits=threadpool_limits,
                     sha256=digest, logit=logit, display=lambda _: None, save=lambda figure, _: plt.close(figure),
                     predict_booster=lambda model, x: model.booster_.predict(x, num_threads=2),
                     train_test_split=train_test_split, LogisticRegression=LogisticRegression,
                     roc_auc_score=roc_auc_score, average_precision_score=average_precision_score,
                     brier_score_loss=brier_score_loss)
    source_function(local["phase11-finance"], "queue_weights", namespace)
    source_function(local["phase8-shap"], "feature_groups", namespace)
    cell_id = "review-robustness"
    exec(compile(latest[cell_id], cell_id, "exec"), namespace)
    guard()
    prep, booster, _ = load(MODEL)
    namespace.update(prep=prep, booster=booster)
    cell_id = "review-lightgbm"
    with threadpool_limits(limits=2):
        exec(compile(latest[cell_id], cell_id, "exec"), namespace)
    del namespace["booster"], namespace["prep"], booster, prep, _

    financial = pd.read_csv(OUTPUT / "tables/notebook_financial_scenarios.csv")
    break_even = pd.read_csv(OUTPUT / "tables/notebook_break_even.csv")
    central = financial.loc[financial.scenario.eq("Central")].set_index("policy")
    scenario = next(item for item in frozen["scenarios"] if item["name"] == "Central")
    contacts = int(central.loc["revenue only", "contacts"])
    ensure(contacts == int(.20 * 19_934) and central.loc["risk × revenue", "contacts"] == contacts,
           "Inconsistent saved frontier capacity.")
    # Re-evaluate the actual frontier cell downstream of queue exposure. The scenario
    # ledger contains the same two contribution slopes, without any held-out records.
    frontier_code = latest["review-frontier"]
    imports = "\n".join(line for line in frontier_code.splitlines() if line.startswith("from matplotlib"))
    suffix = frontier_code[frontier_code.index("slope_delta ="):]
    namespace.update(financial=financial, break_even=break_even, frontier_central=pd.Series(scenario),
                     frontier_contact_count=contacts,
                     shared_cost=contacts * scenario["cost_mu"] + scenario["campaign_fixed_mu"],
                     rev_slope=central.loc["revenue only", "incremental_contribution_mu"] / scenario["effectiveness"],
                     ml_slope=central.loc["risk × revenue", "incremental_contribution_mu"] / scenario["effectiveness"])
    exec(compile(imports + "\n" + suffix, "review-frontier: aggregate portion", "exec"), namespace)
    compared = {}
    files = ("notebook_robustness_ablations.csv", "notebook_robustness_fold_metrics.csv",
             "notebook_robustness_source_block.csv", "notebook_final_lightgbm_attribution.csv",
             "notebook_final_lightgbm_equipment_tenure.csv", "notebook_joint_profitability_frontier.csv")
    for filename in files:
        path = scratch / filename
        original, replayed = (pd.read_csv(file) for file in (OUTPUT / "tables" / path.name, path))
        pd.testing.assert_frame_equal(original, replayed, check_dtype=False, rtol=1e-8, atol=1e-10)
        compared[path.name] = len(replayed)
    ensure(np.all(positions[namespace["stress_fit"]] < 90_000)
           and np.all(positions[namespace["stress_cal"]] < 90_000)
           and np.all(positions[namespace["test_rows"]] >= 90_000), "Prompt 09D stress exclusion mismatch.")
    return dict(seconds=perf_counter() - start, lowest_pre_fit_gib=min(lowest_ram),
                reexecuted_code_cells=["review-robustness", "review-lightgbm"],
                frontier="Saved scenario contributions used to re-evaluate the cell after its queue-exposure equations.",
                strict_tail_holdout=True, tables=compared, shap_additivity=namespace["max_additivity"],
                source_notebook_sha256=digest(COLAB_NOTEBOOK),
                saved_table_sha256={file: digest(OUTPUT / "tables" / file) for file in files})


def fit_and_score(data, target, fit, calibration, evaluation, config, variant):
    import numpy as np
    from scipy.sparse import issparse
    from scipy.special import logit
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    from src.features.pipeline import preprocess

    membership = np.r_[fit, calibration, evaluation]
    ensure(membership.min() >= 0 and membership.max() < len(target)
           and len(np.unique(membership)) == len(membership), "Invalid or overlapping fit/calibration/evaluation rows.")
    available = guard()
    parameters = config["parameters"]
    pipeline = preprocess(data, linear=False)
    if variant == NATIVE:
        numeric, categorical = pipeline.transformers
        pipeline.set_params(transformers=[(numeric[0], "passthrough", numeric[2]), categorical])
    model = fit_estimator(parameters, config["trees"])
    start = perf_counter()
    train_matrix = pipeline.fit_transform(data.iloc[fit]).astype(np.float32, copy=False)
    values = train_matrix.data if issparse(train_matrix) else train_matrix
    ensure(not np.isinf(values).any() and (variant == NATIVE or not np.isnan(values).any()),
           "Unexpected nonfinite training values.")
    del values
    model.fit(train_matrix, target[fit])
    fit_seconds = perf_counter() - start
    train_auc = roc_auc_score(target[fit], model.booster_.predict(train_matrix, num_threads=2))
    del train_matrix

    def logits(rows):
        matrix = pipeline.transform(data.iloc[rows]).astype(np.float32, copy=False)
        raw = model.booster_.predict(matrix, num_threads=2)
        return logit(np.clip(raw, 1e-6, 1 - 1e-6)).reshape(-1, 1)

    start = perf_counter()
    sigmoid = LogisticRegression(C=1e6, max_iter=300).fit(logits(calibration), target[calibration])
    calibration_seconds = perf_counter() - start
    start = perf_counter()
    probability = sigmoid.predict_proba(logits(evaluation))[:, 1]
    ensure(np.all(np.isfinite(probability)), "Invalid evaluation probabilities.")
    return probability, dict(train_auc=train_auc, fit_rows=len(fit), calibration_rows=len(calibration),
                             fit_sha256=membership_digest(fit), calibration_sha256=membership_digest(calibration),
                             evaluation_sha256=membership_digest(evaluation),
                             fit_s=fit_seconds, calibration_s=calibration_seconds,
                             predict_s=perf_counter() - start, available_before_gib=available,
                             rss_after_mib=psutil.Process().memory_info().rss / 2**20)


class Ranking:
    """Group ties once and reuse the ordering in paired bootstrap replicates."""

    def __init__(self, scores, amounts):
        import numpy as np

        self.order = np.argsort(-scores, kind="stable")
        self.start = np.r_[0, 1 + np.flatnonzero(np.diff(scores[self.order]) != 0)]
        self.amounts = amounts[self.order]

    def groups(self, weights):
        import numpy as np

        ordered = weights[self.order]
        return np.add.reduceat(ordered, self.start), np.add.reduceat(ordered * self.amounts, self.start)

    def coverage(self, weights, reach):
        import numpy as np

        count, amount = self.groups(weights)
        contacts = int(reach * count.sum())
        cumulative = np.cumsum(count)
        boundary = np.searchsorted(cumulative, contacts, side="left")
        fraction = (contacts - cumulative[boundary] + count[boundary]) / count[boundary]
        return 100 * (amount[:boundary].sum() + amount[boundary] * fraction) / amount.sum()


def business_scores(y, revenue, probability):
    import numpy as np
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

    mask = np.isfinite(revenue) & (revenue > 0)
    r = revenue[mask]
    amount = r * y[mask]
    weights = np.ones(len(r))
    coverage = Ranking(r * probability[mask], amount).coverage(weights, .20)
    value = Ranking(r, amount).coverage(weights, .20)
    # Matches the existing ten equal-width calibration bins.
    bins = np.minimum((10 * probability).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=y-probability, minlength=10)).sum() / len(y)
    return dict(rows=len(y), prevalence=y.mean(), eligible=len(r), contacts=int(.20 * len(r)),
                roc_auc=roc_auc_score(y, probability), average_precision=average_precision_score(y, probability),
                brier=brier_score_loss(y, probability), log_loss=log_loss(y, probability),
                ece_10=ece, mean_probability=probability.mean(),
                coverage_pct=coverage, revenue_only_pct=value, increment_pp=coverage-value,
                historical_churn_revenue_mu=amount.sum(), captured_revenue_mu=coverage * amount.sum() / 100)


def paired_intervals(y, revenue, folds, scores, contrasts, protocol):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score

    eligible = np.isfinite(revenue) & (revenue > 0)
    amounts = y[eligible] * revenue[eligible]
    rankings = {name: (Ranking(p, y), Ranking(p[eligible] * revenue[eligible], amounts), (p-y)**2)
                for name, p in scores.items()}
    names = ["roc_auc", "average_precision", "brier", "coverage_pct"]

    def measures(risk_ranking, coverage_ranking, squared, weights):
        count, positive = risk_ranking.groups(weights)
        negative = count - positive
        accumulated_positive = np.cumsum(positive)
        accumulated_total = np.cumsum(count)
        auc = (negative * (accumulated_positive - positive / 2)).sum() / (positive.sum() * negative.sum())
        precision = np.divide(accumulated_positive, accumulated_total,
                              out=np.zeros_like(accumulated_positive), where=accumulated_total > 0)
        ap = (positive * precision).sum() / positive.sum()
        return np.array([auc, ap, (weights * squared).sum() / weights.sum(),
                         coverage_ranking.coverage(weights[eligible], .20)])

    def differences(results, pairs):
        return np.mean([results[new] - results[old] for new, old in pairs], axis=0)

    unit = np.ones(len(y))
    point = {name: measures(*ranking, unit) for name, ranking in rankings.items()}
    for name, score in scores.items():
        np.testing.assert_allclose(point[name][:2],
                                   [roc_auc_score(y, score), average_precision_score(y, score)], atol=1e-12)
    parts = [np.flatnonzero(folds == fold) for fold in np.unique(folds)]
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    count = protocol["paired_fold_stratified_bootstrap_replicates"]
    samples = np.empty((count, len(contrasts), len(names)))
    guard()
    for replicate in range(count):
        weights = np.bincount(np.concatenate([rng.choice(part, len(part), replace=True) for part in parts]),
                              minlength=len(y)).astype(float)
        resamples = {name: measures(*ranking, weights) for name, ranking in rankings.items()}
        samples[replicate] = [differences(resamples, pairs) for pairs in contrasts.values()]
    lower, upper = np.quantile(samples, [.025, .975], axis=0)
    return pd.DataFrame([
        dict(comparison=contrast, metric=metric, delta=differences(point, pairs)[m],
             lower95=lower[c, m], upper95=upper[c, m], paired_replicates=count)
        for c, (contrast, pairs) in enumerate(contrasts.items()) for m, metric in enumerate(names)
    ])


def learn_plot(points, figures):
    import matplotlib.pyplot as plt

    plot = points.groupby("training_fraction", as_index=False).mean(numeric_only=True)
    x = plot.training_fraction.to_numpy() * 100
    color = "#17696B"
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained")
    axes[0].plot(x, plot.train_auc, "o-", color="#9C5A2D", label="Training")
    axes[0].plot(x, plot.roc_auc, "o-", color=color, label="Development OOF")
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("ROC-AUC")
    axes[1].plot(x, plot.brier, "o-", color=color)
    axes[1].set_ylabel("Development Brier score")
    axes[2].plot(x, plot.increment_pp, "o-", color=color)
    axes[2].axhline(0, color="grey", linestyle="--", linewidth=.8)
    axes[2].set_ylabel("Coverage gain over revenue-only (pp)")
    for ax, field in zip(axes, ("roc_auc", "brier", "increment_pp")):
        ax.scatter(points.training_fraction * 100, points[field], color=color, s=27, zorder=3, alpha=.46)
        ax.set(xlabel="Fraction of available fitting rows (%)", xticks=x)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Development learning curve at fixed configuration and 20% contact reach", fontsize=12)
    for kind in ("png", "svg"):
        fig.savefig(figures / f"{PLOT}.{kind}", dpi=220)
    plt.close(fig)


def checkpoint(name, protocol, tables, summary, artifacts=()):
    protection(protocol)
    paths = list(artifacts)
    counts = {}
    for label, frame in tables.items():
        path = OUTPUT / "tables" / f"notebook_prompt10b1_{label}.csv"
        temp = path.with_suffix(".tmp")
        frame.to_csv(temp, index=False)
        temp.replace(path)
        paths.append(path)
        counts[label] = len(frame)
    record = dict(summary, tables=counts, protocol_sha256=digest(RUN / "protocol.json"),
                  runner_sha256=digest(Path(__file__)),
                  artifacts={path.relative_to(ROOT).as_posix(): digest(path) for path in paths})
    write_json(RUN / f"checkpoint_{name}.json", record)
    print(f"Checkpoint {name}: {summary['fits']} fits in {summary['seconds']:.1f}s", flush=True)
    return record


def existing_checkpoint(name):
    path = RUN / f"checkpoint_{name}.json"
    if not path.is_file():
        return None
    status = read_json(path)
    ensure(status["protocol_sha256"] == digest(RUN / "protocol.json"), f"{name} protocol fingerprint mismatch.")
    for artifact, expected in status["artifacts"].items():
        ensure(digest(ROOT / artifact) == expected, f"{name} checkpoint fingerprint mismatch: {artifact}")
    return status


def with_auc_gap(frame):
    return frame.assign(auc_gap=frame.train_auc - frame.roc_auc)


def source_cohorts(protocol, latest, reference, inputs):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    start = perf_counter()
    positions, y_series, _, engineered, _ = inputs
    y = y_series.to_numpy()
    revenue = engineered.rev_Mean.to_numpy()
    review = ast.parse(latest["review-robustness"])
    definitions = [node for node in review.body[:6] if isinstance(node, ast.Assign)]
    ensure(len(definitions) == 6 and definitions[-1].targets[0].id == "ablation_groups",
           "Unexpected layout for the verified Prompt 09D timing groups.")
    groups = {}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), "Prompt 09D timing groups", "exec"), groups)
    removed = groups["ablation_groups"]["Omit combined timing groups"]
    reduced = engineered.drop(columns=sorted(removed))
    cohort = []
    edges = protocol["source_block_edges"]
    for block, (left, right, seed) in enumerate(zip(edges[:-1], edges[1:], protocol["source_block_seeds"]), 1):
        in_block = (left <= positions) & (positions < right)
        evaluation = np.flatnonzero(in_block)
        pool = np.flatnonzero(~in_block)
        fit, calibration = train_test_split(pool, test_size=protocol["calibration_fraction"],
                                            stratify=y[pool], random_state=seed)
        ensure(np.array_equal(np.sort(np.r_[fit, calibration]), pool),
               "Source-block sample entered fitting or calibration, or pool membership changed.")
        for name, frame in ((REFERENCE, engineered), ("Combined timing removal", reduced)):
            p, runtime = fit_and_score(frame, y, fit, calibration, evaluation, reference, name)
            measures = business_scores(y[evaluation], revenue[evaluation], p)
            cohort.append(dict(block=block, start_position=left, end_exclusive=right,
                               variant=name, **runtime, **measures))
            print(f"Block {block} {name}: AUC {measures['roc_auc']:.5f}", flush=True)
    cohort = with_auc_gap(pd.DataFrame(cohort))
    ensure(len(cohort) == 10 and cohort.rows.sum() == 2 * len(y), "Incomplete source-block results.")
    ensure(cohort.groupby("block").contacts.nunique().eq(1).all(), "Source-block reach is unmatched.")
    return checkpoint("source_cohorts", protocol, {"source_blocks": cohort},
                      dict(seconds=perf_counter()-start, fits=len(cohort), holds_out_entire_source_blocks=True,
                           lowest_pre_fit_gib=cohort.available_before_gib.min()))


def outer_memberships(folds, y, protocol):
    import numpy as np
    from sklearn.model_selection import train_test_split

    for fold, seed in enumerate(protocol["outer_calibration_seeds"]):
        evaluation = np.flatnonzero(folds == fold)
        pool = np.flatnonzero(folds != fold)
        fit, calibration = train_test_split(pool, test_size=protocol["calibration_fraction"],
                                            stratify=y[pool], random_state=seed)
        ensure(np.array_equal(np.sort(np.r_[fit, calibration]), pool), "Outer fitting pool mismatch.")
        yield fold, fit, calibration, evaluation


def learning_curve(protocol, reference, inputs):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    start = perf_counter()
    _, y_series, folds, engineered, _ = inputs
    y = y_series.to_numpy()
    revenue = engineered.rev_Mean.to_numpy()
    learning = []
    scores = {}
    fractions = protocol["learning_fractions"]
    seeds = protocol["learning_subset_seeds"]
    full = (1.0, None)
    def record(fold, fraction, seed, fit, calibration, evaluation):
        probability, runtime = fit_and_score(engineered, y, fit, calibration, evaluation, reference, REFERENCE)
        metrics = business_scores(y[evaluation], revenue[evaluation], probability)
        scores.setdefault((fraction, seed), np.full(len(y), np.nan))[evaluation] = probability
        learning.append(dict(fold=fold, training_fraction=fraction, subset_seed="full" if seed is None else str(seed),
                             **runtime, **metrics))
        print(f"Learning fold {fold + 1}, {fraction:.0%}, seed {seed}: AUC {metrics['roc_auc']:.5f}", flush=True)

    for fold, fit, calibration, evaluation in outer_memberships(folds, y, protocol):
        for subset_seed in seeds:
            rng = np.random.SeedSequence([subset_seed, fold])
            subset = fit
            for fraction, random_state in zip(reversed(fractions[:-1]), rng.generate_state(len(fractions)-1)):
                subset, _ = train_test_split(subset, train_size=int(len(fit) * fraction),
                                             stratify=y[subset], random_state=int(random_state))
                record(fold, fraction, subset_seed, subset, calibration, evaluation)
        record(fold, 1.0, None, fit, calibration, evaluation)
    ensure(all(np.isfinite(p).all() for p in scores.values()), "Incomplete OOF membership.")
    ref_metrics = business_scores(y, revenue, scores[full])
    saved_09d = pd.read_csv(OUTPUT / "tables/notebook_robustness_ablations.csv").set_index("variant").loc["All 77"]
    keys = ["roc_auc", "average_precision", "brier", "coverage_pct", "increment_pp"]
    np.testing.assert_allclose([ref_metrics[k] for k in keys], saved_09d[keys].astype(float), atol=1e-10, rtol=1e-8)
    learning = with_auc_gap(pd.DataFrame(learning))
    ensure(len(learning) == 21, "Unexpected learning-curve fit count.")
    learn_pooled = pd.DataFrame([
        dict(training_fraction=fraction, subset_seed="full" if seed is None else str(seed),
             train_auc=learning.loc[learning.training_fraction.eq(fraction) &
                                    learning.subset_seed.eq("full" if seed is None else str(seed)), "train_auc"].mean(),
             **business_scores(y, revenue, scores[(fraction, seed)]))
        for fraction in fractions for seed in (seeds if fraction < 1 else [None])
    ])
    learn_pooled["auc_gap"] = learn_pooled.train_auc - learn_pooled.roc_auc
    contrasts = {
        "50% minus 25%": [((.50, seed), (.25, seed)) for seed in seeds],
        "75% minus 50%": [((.75, seed), (.50, seed)) for seed in seeds],
        "100% minus 75%": [(full, (.75, seed)) for seed in seeds],
        "100% minus 25%": [(full, (.25, seed)) for seed in seeds],
    }
    intervals = paired_intervals(y, revenue, folds, scores, contrasts, protocol)
    learn_plot(learn_pooled, OUTPUT / "figures")
    # Store only the anonymous reference scores in ignored run storage so a later
    # challenger can resume paired comparisons without repeating the reference.
    reference_path = RUN / "private_reference_oof.npy"
    with reference_path.with_suffix(".tmp").open("wb") as handle:
        np.save(handle, scores[full], allow_pickle=False)
    reference_path.with_suffix(".tmp").replace(reference_path)
    figures = tuple(OUTPUT / "figures" / f"{PLOT}.{suffix}" for suffix in ("png", "svg"))
    return checkpoint("learning_curve", protocol, {"learning_folds": learning, "learning_curve": learn_pooled,
                                                    "paired_intervals": intervals},
                      dict(seconds=perf_counter()-start, fits=len(learning), reference_matches_prompt09d=True,
                           lowest_pre_fit_gib=learning.available_before_gib.min()), (reference_path, *figures))


def challenger(protocol, name, variant, configuration, inputs):
    import numpy as np
    import pandas as pd

    start = perf_counter()
    _, y_series, folds, engineered, _ = inputs
    y = y_series.to_numpy()
    revenue = engineered.rev_Mean.to_numpy()
    reference_oof = np.load(RUN / "private_reference_oof.npy", allow_pickle=False)
    ensure(reference_oof.shape == y.shape and np.isfinite(reference_oof).all(), "Invalid reference checkpoint.")
    reference_folds = pd.read_csv(OUTPUT / "tables/notebook_prompt10b1_learning_folds.csv")
    reference_folds = reference_folds.loc[reference_folds.training_fraction.eq(1.0)].set_index("fold")
    scores = np.full(len(y), np.nan)
    rows = []
    for fold, fit, calibration, evaluation in outer_memberships(folds, y, protocol):
        previous = reference_folds.loc[fold]
        ensure((membership_digest(fit), membership_digest(calibration), membership_digest(evaluation)) ==
               (previous.fit_sha256, previous.calibration_sha256, previous.evaluation_sha256),
               "Challenger membership fingerprints differ from the reference.")
        p, runtime = fit_and_score(engineered, y, fit, calibration, evaluation, configuration, variant)
        scores[evaluation] = p
        metrics = business_scores(y[evaluation], revenue[evaluation], p)
        ensure(metrics["contacts"] == previous.contacts, "Challenger contact capacity differs.")
        changes = {f"delta_{key}": metrics[key] - previous[key] for key in
                   ("roc_auc", "average_precision", "brier", "log_loss", "ece_10", "coverage_pct")}
        rows.append(dict(fold=fold, variant=variant, **runtime, **metrics, **changes))
        print(f"{variant} fold {fold + 1}: AUC {metrics['roc_auc']:.5f}", flush=True)
    ensure(np.isfinite(scores).all(), "Incomplete challenger OOF membership.")
    folds_table = with_auc_gap(pd.DataFrame(rows))
    pooled = pd.DataFrame([dict(variant=variant, mean_fit_s=folds_table.fit_s.mean(),
                                mean_predict_s=folds_table.predict_s.mean(),
                                **business_scores(y, revenue, scores))])
    intervals = paired_intervals(y, revenue, folds, {REFERENCE: reference_oof, variant: scores},
                                 {f"{variant} minus reference": [(variant, REFERENCE)]}, protocol)
    return checkpoint(name, protocol, {name: pooled, f"{name}_folds": folds_table,
                                       f"{name}_intervals": intervals},
                      dict(seconds=perf_counter()-start, fits=len(folds_table),
                           lowest_pre_fit_gib=folds_table.available_before_gib.min()))


def run_experiments(protocol, latest, frozen, inputs):
    from threadpoolctl import threadpool_limits

    reference = frozen["config"]
    regularized = dict(reference, parameters=reference["parameters"] | protocol["regularization_overrides"])
    stages = (
        ("source_cohorts", lambda: source_cohorts(protocol, latest, reference, inputs)),
        ("learning_curve", lambda: learning_curve(protocol, reference, inputs)),
        ("native_missing", lambda: challenger(protocol, "native_missing", NATIVE, reference, inputs)),
        ("stronger_regularization",
         lambda: challenger(protocol, "stronger_regularization", REGULARIZED, regularized, inputs)),
    )
    completed = {}
    with threadpool_limits(limits=2):
        for name, execute in stages:
            previous = existing_checkpoint(name)
            if previous is None:
                guard()
                completed[name] = execute()
                gc.collect()
            else:
                print(f"Verified checkpoint {name}; skipping completed fits.", flush=True)
                completed[name] = previous
    protection(protocol)
    summary = {name: {key: status[key] for key in ("fits", "seconds", "lowest_pre_fit_gib", "tables")}
               for name, status in completed.items()}
    write_json(RUN / "experiment_verification.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("provenance", "experiments"))
    stage = parser.parse_args().stage
    protocol_path = RUN / "protocol.json"
    ensure(digest(protocol_path) == PROTOCOL_SHA256, "Predeclared protocol fingerprint mismatch.")
    protocol = read_json(protocol_path)
    protection(protocol)
    ensure(digest(COLAB_NOTEBOOK) == protocol["pre_edit_sha256"]["notebooks/Final_Analysis_Colab.ipynb"],
           "Prompt 09D source notebook fingerprint mismatch.")
    guard(wait_seconds=0)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(RUN / "matplotlib"))
    # Apply limits before numerical libraries initialize their thread pools.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "2"
    local, latest = source_map(LOCAL_NOTEBOOK), source_map(COLAB_NOTEBOOK)
    frozen = read_json(POLICY)
    ensure(frozen["config"] == protocol["fixed_reference"], "Predeclared reference configuration mismatch.")
    if stage == "experiments":
        status = read_json(RUN / "provenance_verification.json")
        ensure(status["strict_tail_holdout"] and status["source_notebook_sha256"] == digest(COLAB_NOTEBOOK),
               "Prompt 09D provenance fingerprint mismatch.")
        for file, expected in status["saved_table_sha256"].items():
            ensure(digest(OUTPUT / "tables" / file) == expected, f"Prompt 09D table fingerprint mismatch: {file}")
        ensure(all(local.get(k) == v for k, v in latest.items() if k.startswith("review-")),
               "Restore and verify the Prompt 09D cells in the primary notebook first.")
    inputs = development_inputs(frozen, local)
    if stage == "provenance":
        status = verify_prompt09d(local, latest, frozen, inputs)
        protection(protocol)
        write_json(RUN / "provenance_verification.json", status)
        print(json.dumps(status, indent=2), flush=True)
    else:
        run_experiments(protocol, latest, frozen, inputs)
        protection(protocol)


if __name__ == "__main__":
    main()
