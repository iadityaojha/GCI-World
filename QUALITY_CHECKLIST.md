# Quality Checklist

Record evidence, status, and an owner for each applicable check before phase exit. Use PASS, WARNING, FAIL, or NOT VERIFIED. Mark an inapplicable check with a rationale. This is an internal checklist. Verify official requirements against original documents and use them to resolve conflicts.

- [ ] **Official assignment compliance** — Every applicable requirement maps to a source page or section, a deliverable, and verification evidence.
- [ ] **Data integrity** — Record schema, grain, key uniqueness, duplicate and missingness counts, invalid values, join cardinality and unmatched counts, and reconciled units.
- [ ] **Leakage prevention** — Document availability for every feature, exclude post-outcome fields and identifiers, verify split boundaries and group isolation where applicable, and audit all fit and selection steps.
- [ ] **Statistical validity** — Define the evaluation population, report sample sizes and denominators, use uncertainty estimates where appropriate, and qualify comparisons with sparse support.
- [ ] **Model evaluation** — Compare a dummy and justified candidates on identical development splits. Report applicable discrimination, threshold and capacity metrics with explicit definitions. Verify the holdout evaluation uses frozen choices.
- [ ] **Probability calibration** — Verify separation of fitting and evaluation data. Report Brier score, log loss, and a reliability assessment with supporting counts where appropriate.
- [ ] **Explainability** — Record method, sample selection and size, and reproducibility details. Verify claims describe associations and that illustrative outputs protect identity.
- [ ] **Financial correctness** — Trace revenue, units, currency if verified, costs, margins, and horizons. Test exposure, net benefit and break-even arithmetic. Distinguish observed capture from simulated benefit.
- [ ] **Business feasibility** — Compare targeting at equal contact capacities, verify budget and eligibility constraints, document sensitivity and ranking equivalences, and specify how a randomized pilot would measure incremental impact.
- [ ] **Fairness and privacy** — Document sensitive fields, subgroup support and applicable metrics, suppress disclosure-prone cells, and scan logs, notebooks, staged paths, and package contents for customer-level information.
- [ ] **Reproducibility** — Record interpreter, dependencies, configuration, seeds, split provenance, and commands. Reproduce key aggregate outputs and verify relevant tests.
- [ ] **Visualization quality** — Verify labels, units, denominators, scales, uncertainty where needed, and readability at final presentation size.
- [ ] **Presentation quality** — Verify executive audience, decision, evidence, recommendations, assumptions, and limitations. Match every quantitative claim to a verified result.
- [ ] **Citation integrity** — Confirm each citation supports its claim and records source, date where available, and location. Verify required AI disclosure and review for copied material.
- [ ] **Final submission readiness** — Open all rendered artifacts and verify exact contents, names, formats, deadline, official delivery constraints, and confidentiality before handoff.
