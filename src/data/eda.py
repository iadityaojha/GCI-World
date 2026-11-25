"""Generate aggregate EDA and presentation-ready charts from development only."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from src.data.audit import LOCAL, ROOT


def grouped_rates(y, groups):
    stats = y.groupby(groups, observed=True).agg(["size", "sum"])
    stats = stats.loc[stats["size"] >= 100].copy()
    n, p = stats["size"], stats["sum"] / stats["size"]
    z = norm.ppf(.975)
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return pd.DataFrame(dict(n=n, rate=p, lower=center-half, upper=center+half))


def quantile_groups(values):
    return pd.qcut(values, 4, duplicates="drop").cat.rename_categories(
        lambda i: f"{i.left:g} to {i.right:g}")


def save(fig, name):
    for extension in ("png", "svg"):
        fig.savefig(ROOT / "outputs/figures" / f"{name}.{extension}", dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    d = pd.read_pickle(LOCAL / "development.pkl")
    y = d.churn
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 11, "axes.titleweight": "bold"})
    tenure = pd.cut(d.months, [0, 12, 24, np.inf], labels=["≤12 months", "13–24 months", "25+ months"])
    eta = pd.cut(d.eqpdays, [-1, 180, 365, np.inf], labels=["≤180", "181–365", "366+"])
    tables = {}
    charts = [
        ("tenure", "Churn by months in service", tenure),
        ("monthly_revenue", "Churn by mean monthly revenue quartile", quantile_groups(d.rev_Mean)),
        ("recurring_charge", "Churn by recurring charge quartile", quantile_groups(d.totmrc_Mean)),
        ("usage", "Churn by monthly usage quartile (minutes)", quantile_groups(d.mou_Mean)),
        ("usage_change", "Churn by direction of reported usage change", d.change_mou.lt(0).map({True:"Negative",False:"Nonnegative"}).where(d.change_mou.notna())),
        ("revenue_change", "Churn by direction of reported revenue change", d.change_rev.lt(0).map({True:"Negative",False:"Nonnegative"}).where(d.change_rev.notna())),
        ("call_quality", "Churn by dropped or blocked calls per attempt", quantile_groups(d.drop_blk_Mean / d.attempt_Mean.where(d.attempt_Mean.gt(0)))),
        ("customer_care", "Churn by mean customer care calls", pd.cut(d.custcare_Mean, [-1,0,1,3,np.inf], labels=["0",">0–1",">1–3",">3"])),
        ("equipment_age", "Churn by equipment age within tenure", tenure.astype("string") + " / " + eta.astype("string")),
        ("billing_missingness", "Churn by availability of monthly billing", d.rev_Mean.isna().map({True:"Missing",False:"Available"})),
    ]
    for name, title, group in charts:
        rate = grouped_rates(y, group)
        if name == "equipment_age":
            order = [f"{t} / {a}" for t in tenure.cat.categories for a in eta.cat.categories]
            rate = rate.reindex([g for g in order if g in rate.index])
        tables[name] = rate.reset_index(names="group").to_dict("records")
        fig, ax = plt.subplots(figsize=(9, max(3.2, .43*len(rate)+1.8)), layout="constrained")
        p = rate.rate.to_numpy()
        ax.errorbar(100*p, np.arange(len(rate)), xerr=[100*(p-rate.lower),100*(rate.upper-p)],
                    fmt="o", color="#126373", capsize=4)
        ax.set_yticks(range(len(rate)), [f"{g}  (n={n:,})" for g,n in zip(rate.index,rate.n)])
        ax.invert_yaxis()
        ax.axvline(100*y.mean(), color="#8b6048", linestyle="--", alpha=.75)
        ax.set(xlabel="Churn rate (%) · 95% Wilson intervals", title=title)
        ax.grid(axis="x", alpha=.18)
        save(fig, "eda_"+name)
    eligible = d.rev_Mean[d.rev_Mean.gt(0)].sort_values(ascending=False)
    top_n = int(np.ceil(.1*len(eligible)))
    mask = d.attempt_Mean.gt(0)
    activity = pd.qcut(d.attempt_Mean[mask], 4, duplicates="drop")
    for feature in ("drop_vce_Mean", "blck_vce_Mean"):
        by_volume = {}
        for interval in activity.cat.categories:
            index = activity.index[activity.eq(interval)]
            rate = d.loc[index, feature] / d.loc[index, "attempt_Mean"]
            by_volume[str(interval)] = grouped_rates(y.loc[index], rate.gt(rate.median())).reset_index(names="above_median").to_dict("records")
        tables[feature+"_within_volume"] = by_volume
    for feature, baseline in [("mou_Mean","avg3mou"),("rev_Mean","avg3rev"),("mou_Mean","avg6mou"),("rev_Mean","avg6rev")]:
        gap = d[feature] - d[baseline]
        group = gap.ge(0).map({True:"At or above historical mean", False:"Below historical mean"}).where(gap.notna())
        tables[f"{feature}_vs_{baseline}"] = grouped_rates(y,group).reset_index(names="group").to_dict("records")
    for feature in ("totmrc_Mean", "mou_Mean", "custcare_Mean"):
        strata = {}
        for group in tenure.cat.categories:
            idx = tenure.index[tenure.eq(group)]
            values = d.loc[idx,feature]
            groups = quantile_groups(values)
            if groups.nunique() > 1:
                strata[group] = grouped_rates(y.loc[idx],groups).reset_index(names="group").to_dict("records")
        tables[feature+"_within_tenure"] = strata
    tables["quality"] = {"positive_revenue_n": len(eligible), "top_decile_revenue_share": float(eligible.iloc[:top_n].sum()/eligible.sum()),
                         "nonpositive_revenue_n": int(d.rev_Mean.le(0).sum()),
                         "call_failure_rate_above_one": int((d.drop_blk_Mean[mask] > d.attempt_Mean[mask]).sum()),
                         "zero_attempts": int(d.attempt_Mean.eq(0).sum())}
    (ROOT / "outputs/metrics/eda.json").write_text(json.dumps(tables, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
