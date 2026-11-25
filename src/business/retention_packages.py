"""Illustrative incremental package contribution for two frozen, matched queues."""
import math

import numpy as np
import pandas as pd


REACH = .20
SHARED_IMPLEMENTATION_MU = 2000
ML_IMPLEMENTATION_MU = 1500
PACKAGES = {
    "Competitive price credit": (1, .08, 0),
    "Three-month package": (3, .10, 500),
    "Six-month package": (6, .15, 1000),
}
# Margin and cost/contact, then (would-churn acceptance, would-stay
# acceptance, conditional save probability, extra retained months) in package order.
SCENARIOS = {
    "Downside": (.30, 8, ((.20, .35, .04, 1), (.23, .38, .06, 2), (.23, .41, .08, 3))),
    "Central": (.45, 7, ((.30, .30, .18, 3), (.35, .36, .24, 5), (.40, .42, .30, 8))),
    "Upside": (.60, 6, ((.45, .25, .30, 5), (.50, .30, .38, 8), (.55, .35, .42, 12))),
}
PRE_EXIT_CREDIT_MONTHS = 1


def queue_moments(monthly, probability):
    """Summarize finite positive billing and frozen probability at fixed 20% reach."""
    r, p = np.asarray(monthly, dtype=float), np.asarray(probability, dtype=float)
    if (r.shape != p.shape or r.ndim != 1 or not np.all(np.isfinite(r) & (r > 0))
            or not np.all(np.isfinite(p) & (p >= 0) & (p <= 1))):
        raise ValueError("Package inputs must be the common positive-revenue, finite-risk population.")
    n = int(REACH * len(r))
    if not 0 < n < len(r):
        raise ValueError("Insufficient eligible support at 20% reach.")
    rows = []
    for name, score in (("Revenue-only", r), ("Frozen risk × revenue", p*r)):
        cutoff = np.partition(score, len(score)-n)[-n]
        above, tied = score > cutoff, score == cutoff
        w = above.astype(float) + (n-above.sum()) / tied.sum() * tied
        if not np.isclose(w.sum(), n):
            raise ValueError("Matched contact-capacity check failed.")
        rows.append(dict(targeting=name, eligible=len(r), contacts=n,
                         expected_churn_contacts=(w*p).sum(), monthly_billing_mu=(w*r).sum(),
                         probability_weighted_billing_mu=(w*p*r).sum(),
                         would_stay_billing_mu=(w*(1-p)*r).sum(),
                         common_fixed_mu=SHARED_IMPLEMENTATION_MU,
                         ml_fixed_mu=0 if name == "Revenue-only" else ML_IMPLEMENTATION_MU))
    return pd.DataFrame(rows)


def package_value(queue, *, term, discount, margin, accepted_churn, accepted_stay,
                  effectiveness, retained_months, contact_cost, package_fixed, pre_exit_months):
    """Value vs standard care using expected cohort counts and billing, in MU."""
    for rate in (discount, margin, accepted_churn, accepted_stay, effectiveness):
        if not math.isfinite(rate) or not 0 <= rate <= 1:
            raise ValueError("Rates must lie in [0, 1].")
    if not 0 <= pre_exit_months <= term or term <= 0 or retained_months <= 0 or discount >= margin:
        raise ValueError("Invalid service horizons or contribution at discounted price.")
    if not all(math.isfinite(x) and x >= 0 for x in (contact_cost, package_fixed)):
        raise ValueError("Costs must be finite and nonnegative.")
    at_risk = queue["probability_weighted_billing_mu"]
    stays = queue["would_stay_billing_mu"]
    eligible_churn = queue["expected_churn_contacts"]
    contacts = queue["contacts"]
    retained = accepted_churn * effectiveness
    post_exit_credit = min(retained_months, term-pre_exit_months)
    gross_incremental_revenue = at_risk * retained * retained_months
    prediscount_contribution = margin * gross_incremental_revenue
    discount_stays = discount * stays * accepted_stay * term
    discount_churn_existing = discount * at_risk * accepted_churn * pre_exit_months
    discount_retained = discount * at_risk * retained * post_exit_credit
    total_discount = discount_stays + discount_churn_existing + discount_retained
    fixed = queue["common_fixed_mu"] + queue["ml_fixed_mu"] + package_fixed
    cost = contacts * contact_cost + fixed
    net = prediscount_contribution - total_discount - cost
    unit_savings = at_risk * accepted_churn * (margin*retained_months - discount*post_exit_credit)
    break_even = (discount_stays + discount_churn_existing + cost) / unit_savings if unit_savings > 0 else math.inf
    discounted_base = stays*accepted_stay*term + at_risk*accepted_churn*pre_exit_months + at_risk*retained*post_exit_credit
    max_discount = (prediscount_contribution-cost)/discounted_base if discounted_base > 0 else math.nan
    required_per_saved_mu = ((discount_stays + discount_churn_existing + cost)/(at_risk*retained)
                             if at_risk*retained > 0 else math.inf)
    payback = required_per_saved_mu/(margin-discount)
    if payback > term-pre_exit_months:
        payback = (required_per_saved_mu + discount*(term-pre_exit_months))/margin
    return dict(expected_acceptances=eligible_churn*accepted_churn+(contacts-eligible_churn)*accepted_stay,
                expected_saved=eligible_churn*retained, incremental_revenue_gross_mu=gross_incremental_revenue,
                contribution_before_discount_mu=prediscount_contribution,
                would_stay_discount_mu=discount_stays, pre_exit_discount_mu=discount_churn_existing,
                incremental_month_discount_mu=discount_retained, total_discount_mu=total_discount,
                contact_cost_mu=contacts*contact_cost, fixed_cost_mu=fixed, total_campaign_cost_mu=cost,
                net_vs_bau_mu=net, break_even_effectiveness=break_even,
                break_even_max_discount=max_discount, break_even_retained_months=payback)


def package_analysis(queues):
    """Produce scenario ledgers, a no-program benchmark and central sensitivity."""
    rows, sensitivity = [], []
    for scenario, (margin, cost, cases) in SCENARIOS.items():
        for queue in queues.to_dict("records"):
            for (name, (term, discount, fixed)), (a_c, a_s, effect, months) in zip(PACKAGES.items(), cases):
                inputs = dict(term=term, discount=discount, margin=margin, accepted_churn=a_c, accepted_stay=a_s,
                              effectiveness=effect, retained_months=months, contact_cost=cost,
                              package_fixed=fixed, pre_exit_months=PRE_EXIT_CREDIT_MONTHS)
                values = package_value(queue, **inputs)
                rows.append(dict(scenario=scenario, targeting=queue["targeting"], package=name,
                                 contacts=queue["contacts"], **inputs, **values))
                if scenario == "Central":
                    sensitivity.extend(dict(targeting=queue["targeting"], package=name, effectiveness=e,
                                            net_vs_bau_mu=package_value(queue, **(inputs | {"effectiveness": e}))["net_vs_bau_mu"])
                                       for e in np.linspace(0, 1, 21))
    ledger = pd.DataFrame(rows)
    comparator = ledger.loc[ledger.targeting.eq("Revenue-only")].set_index(["scenario","package"]).net_vs_bau_mu
    ledger["delta_vs_revenue_same_offer_mu"] = [
        row.net_vs_bau_mu - comparator.loc[(row.scenario,row.package)] for row in ledger.itertuples()
    ]
    controls = pd.DataFrame(dict(scenario=list(SCENARIOS), targeting="BAU – no additional intervention",
                                 contacts=0, incremental_revenue_gross_mu=0, total_discount_mu=0,
                                 total_campaign_cost_mu=0, net_vs_bau_mu=0))
    return ledger, controls, pd.DataFrame(sensitivity)
