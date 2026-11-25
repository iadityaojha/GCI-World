"""Check the contribution ledger using directly specified aggregate amounts."""
import math

from src.business.retention_packages import package_value


QUEUE = dict(probability_weighted_billing_mu=100, would_stay_billing_mu=200,
             expected_churn_contacts=4, contacts=10, common_fixed_mu=2, ml_fixed_mu=1)
OFFER = dict(term=3, discount=.10, margin=.50, accepted_churn=.50, accepted_stay=.25,
             effectiveness=.30, retained_months=4, contact_cost=1, package_fixed=5, pre_exit_months=1)


def test_incremental_contribution_deducts_each_credit_once():
    result = package_value(QUEUE, **OFFER)
    assert math.isclose(result["expected_acceptances"], 3.5)
    assert math.isclose(result["expected_saved"], .6)
    assert math.isclose(result["incremental_revenue_gross_mu"], 60)
    assert math.isclose(result["would_stay_discount_mu"], 15)
    assert math.isclose(result["pre_exit_discount_mu"], 5)
    assert math.isclose(result["incremental_month_discount_mu"], 3)
    assert math.isclose(result["net_vs_bau_mu"], -11)


def test_package_break_even_and_zero_save_case():
    result = package_value(QUEUE, **OFFER)
    for change, threshold in (("effectiveness", "break_even_effectiveness"),
                              ("discount", "break_even_max_discount"),
                              ("retained_months", "break_even_retained_months")):
        at_threshold = package_value(QUEUE, **(OFFER | {change: result[threshold]}))
        assert math.isclose(at_threshold["net_vs_bau_mu"], 0, abs_tol=1e-10)
    no_saves = package_value(QUEUE, **(OFFER | {"effectiveness": 0}))
    assert no_saves["incremental_revenue_gross_mu"] == 0
    assert math.isclose(no_saves["net_vs_bau_mu"], -38)
