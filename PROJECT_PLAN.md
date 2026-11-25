# Project Roadmap

Each phase requires explicit authorization. Verify the official requirements before committing analytical scope. Use simple baselines, bounded compute, reusable artifacts, and evidence-based candidate selection. Freeze the final holdout boundary before inspecting data for exploratory or development decisions. Finalize the development split design in Phase 4. Use development data for decisions and coordinate any final held-out evaluation across Phases 9–10 so it cannot drive retuning.

## Phase 0 — Secure initialization and governance

- **Objective** — Protect materials and establish engineering rules.
- **Dependencies** — Local workspace, Python, and project authorization.
- **Required tasks** — Verify ignore coverage and original file preservation. Isolate and pin dependencies. Record governance.
- **Deliverables** — Protected layout, environment, governance policies, roadmap, checklist.
- **Completion criteria** — Git, imports, dependencies, config, and document consistency verified.
- **Principal risks** — Accidental staging, global environment changes, low RAM.

## Phase 1 — Official assignment requirements and market research

- **Objective** — Translate official constraints and credible market evidence into scope.
- **Dependencies** — Phase 0 and separate authorization.
- **Required tasks** — Read original instructions, verify deadlines and deliverables, map evidence needs, and review credible telecom research.
- **Deliverables** — Requirements traceability matrix, citation register, and market brief.
- **Completion criteria** — Each confirmed requirement traces to an official source. Conflicts and evidence gaps are recorded.
- **Principal risks** — Unofficial guidance, outdated market data, scope creep.

## Phase 2 — Data integrity, schema and leakage audit

- **Objective** — Establish whether the data support the intended prediction and decisions.
- **Dependencies** — Phase 1, original data, and official dictionary.
- **Required tasks** — Verify grain, keys, joins, duplicates, missingness, invalid values, units, target, timing, and feature availability.
- **Deliverables** — Data audit, feature availability register, join checks, and schema decisions.
- **Completion criteria** — Grain, target, and join rules verified or explicitly blocked. Leakage candidates quarantined.
- **Principal risks** — Unreliable timestamps, many-to-many joins, ambiguous churn, customer exposure.

## Phase 3 — Advanced exploratory data analysis

- **Objective** — Identify decision-relevant patterns and quality issues.
- **Dependencies** — Phase 2 and a development-data view that protects the final holdout.
- **Required tasks** — Inspect development distributions, missingness, associations, revenue patterns where verified, and subgroup support.
- **Deliverables** — Reproducible aggregate tables, charts, and business hypotheses.
- **Completion criteria** — Findings trace to code, show denominators, and distinguish association from causation.
- **Principal risks** — Holdout contamination, sparse groups, overinterpretation.

## Phase 4 — Feature engineering and validation design

- **Objective** — Establish leakage-safe features and fair comparisons.
- **Dependencies** — Phases 2–3 and verified grain and availability.
- **Required tasks** — Finalize and freeze split rules. Build train-fitted transformations and test key constraints.
- **Deliverables** — Feature specification, preprocessing pipeline, split manifest, and tests.
- **Completion criteria** — Split isolation, feature availability, and transformation checks pass.
- **Principal risks** — Group overlap, temporal leakage, unstable features.

## Phase 5 — Baseline machine learning

- **Objective** — Set a performance and operational reference.
- **Dependencies** — Phase 4 and frozen validation rules.
- **Required tasks** — Run dummy and justified simple models. Record discrimination, calibration, and capacity metrics where inputs permit.
- **Deliverables** — Baseline results and experiment records.
- **Completion criteria** — Comparable validation results are reproducible and include weaknesses.
- **Principal risks** — Class imbalance, optimistic thresholds, unstable estimates.

## Phase 6 — Advanced machine learning and model comparison

- **Objective** — Determine whether added complexity improves decisions.
- **Dependencies** — Phase 5 and memory budget.
- **Required tasks** — Shortlist justified candidates, compare on common splits, and record runtime and material failures.
- **Deliverables** — Candidate comparison and shortlist rationale.
- **Completion criteria** — Evidence supports the shortlist across metrics and resource limits.
- **Principal risks** — Excessive trials, noisy rankings, memory pressure.

## Phase 7 — Controlled optimization and probability calibration

- **Objective** — Select a tuned and calibrated model.
- **Dependencies** — Phase 6 and development-only tuning and calibration data.
- **Required tasks** — Bound search, compare calibration methods, and select model and operating rules without final test information.
- **Deliverables** — Frozen model specification, calibration results, and operating rules.
- **Completion criteria** — Tuning and calibration are isolated. Discrimination and probability quality are documented.
- **Principal risks** — Calibration leakage, overfitting, insufficient calibration data.

## Phase 8 — Explainability and error analysis

- **Objective** — Explain model behavior and identify failure modes.
- **Dependencies** — Phase 7 and suitable development or validation data.
- **Required tasks** — Use appropriate importance, SHAP, error, and subgroup methods. Sample when needed.
- **Deliverables** — Aggregate explanations, failure cases in aggregate, and subgroup notes.
- **Completion criteria** — Methods, samples, and caveats are reproducible. Claims remain associational.
- **Principal risks** — Correlated features, unstable attributions, tiny subgroups.

## Phase 9 — Revenue exposure intelligence

- **Objective** — Connect churn probability with verified revenue.
- **Dependencies** — Phases 2 and 7–8, with verified revenue meaning and units.
- **Required tasks** — Define exposure and eligible population. Check score arithmetic and summarize concentration.
- **Deliverables** — Exposure specification and aggregate exposure analysis.
- **Completion criteria** — Revenue inputs trace to evidence and exposure is distinguished from realized loss.
- **Principal risks** — Unknown currency, inconsistent units, double counting.

## Phase 10 — Retention targeting evaluation

- **Objective** — Compare policies at matched capacities.
- **Dependencies** — Phase 9 and frozen policy specifications.
- **Required tasks** — Evaluate random, churn-only, revenue-only, exposure, and justified net-benefit rankings. Compare capture and disclose ties or equivalent rankings.
- **Deliverables** — Policy comparison with contact limits and random baseline.
- **Completion criteria** — Policies use identical capacity and eligible population. Held-out comparison follows frozen rules.
- **Principal risks** — Unequal denominators, unequal capacities, test-driven selection.

## Phase 11 — Financial impact and sensitivity analysis

- **Objective** — Assess potential decision value under explicit assumptions.
- **Dependencies** — Phase 10 and documented economic inputs or scenario ranges.
- **Required tasks** — Calculate net benefit, break-even, and sensitivities. Check contact and budget constraints and design a randomized pilot.
- **Deliverables** — Scenario analysis, tested calculations, and pilot proposal.
- **Completion criteria** — Units and formulas reconcile. Simulated outcomes are labeled, and feasibility is documented.
- **Principal risks** — Unsupported success rates, overstated recoverability, revenue treated as profit.

## Phase 12 — Independent technical and business quality audit

- **Objective** — Review validity and decision usefulness independently of implementation.
- **Dependencies** — Phases 1–11 and reproducible evidence.
- **Required tasks** — Review requirements, leakage, methods, calculations, privacy, citations, and evidence. Resolve or log findings.
- **Deliverables** — Audit record, reproduction checks, and disposition of findings.
- **Completion criteria** — Material defects are addressed or explicitly disclosed and accepted before progression.
- **Principal risks** — Confirmation bias, unexplained discrepancies, late scope changes.

## Phase 13 — Executive presentation

- **Objective** — Communicate the evidence and recommended actions.
- **Dependencies** — Phase 12 and official presentation constraints.
- **Required tasks** — Build the executive narrative, verify charts and claims, include limitations, references, and AI disclosure as required.
- **Deliverables** — Executive proposal and supporting references.
- **Completion criteria** — Each material claim traces to evidence and presentation meets verified constraints.
- **Principal risks** — Overclaiming, unreadable charts, unnecessary detail.

## Phase 14 — Final submission verification

- **Objective** — Confirm the exact package satisfies official requirements.
- **Dependencies** — Phase 13 and verified submission instructions.
- **Required tasks** — Check filenames, formats, timing, required disclosures, rendered files, and confidentiality of the package.
- **Deliverables** — Verified local submission package and sign-off record.
- **Completion criteria** — All applicable official requirements and package checks pass before handoff.
- **Principal risks** — Late submission, broken assets, accidental disclosure.
