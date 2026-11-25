# Permanent Engineering Instructions

## Project and scope

AI-Powered Customer Churn Intelligence and Revenue Protection System for Company A, a telecommunications client. Rank 1 and top 1% are aspirations. Build one system that predicts churn, explains predictive indicators, quantifies revenue exposure, prioritizes interventions under financial and operational constraints, estimates potential benefits under explicit assumptions, and gives executives actionable recommendations.

Judge the work by how much defensible value it extracts from the university-provided resources. Use only `Client.csv` and `Record.csv` as predictive data, with the official dictionary and course materials as authoritative documentation. Literature can inform methods. Exclude external customer data, dataset matching, synthetic training records, pretrained predictive models and comparisons with incompatible industry benchmarks. Apply this principle in every future phase alongside the existing validation, confidentiality and business safeguards.

## A. Source of truth

- Official assignment instructions take precedence over project preferences. Verify requirements against the original documents and dataset definitions against the official data dictionary.
- Preserve original materials. Use previous student presentations only for benchmarking. Never copy previous submissions.
- Distinguish verified facts, measured results, assumptions, and hypotheses. Leave missing business and dataset information explicitly unresolved.

## B. Scientific integrity

- Never fabricate statistics, scores, charts, citations, or financial results. Report material weaknesses and relevant unsuccessful experiments.
- Distinguish association from causation. Predictive importance cannot establish causal churn drivers.
- Label simulated retention outcomes as simulations. Claim production readiness only after appropriate verification.
- Trace reported results to executable code, inputs, configuration, and evaluation artifacts.

## C. Data engineering

- Verify schemas, target definition, prediction horizon, and customer identifier uniqueness at the intended grain.
- Audit duplicates, missing values, join cardinality, unmatched records, invalid values, inconsistent units, and suspicious distributions.
- Preserve raw data and use reproducible preprocessing. Fit transformations on training data only and exclude identifiers from predictive features.
- Investigate sensitive demographic variables and fairness implications. Keep individual customer records out of logs, reports, and external services.

## D. Leakage prevention

- Audit each feature for leakage and availability at the observation date. Exclude post-outcome information.
- Prefer chronological validation when reliable timestamps permit it. Enforce customer-group separation when customers repeat. Use justified stratified validation when temporal ordering is unavailable, respecting groups where needed. Document how time and group constraints are reconciled.
- Establish an untouched final test set and record split rules and seeds. Exclude final test information from preprocessing, feature selection, tuning, calibration, and threshold selection. Avoid repeated final test evaluations that guide development.

## E. Machine learning

- Consider DummyClassifier, Logistic Regression, Random Forest, XGBoost, LightGBM, and CatBoost. Include candidates based on empirical value, feasibility, and assignment requirements.
- Compare candidates on common validation splits. Evaluate calibration and conduct controlled hyperparameter optimization.
- Use applicable metrics including ROC-AUC, average precision or clearly defined PR-AUC, accuracy, precision, recall, F1, log loss, Brier score, lift, and revenue capture at operational contact limits.
- Select the model using defensible evidence on predictive performance, calibration, operational usefulness, and financial value. Require evidence to justify added complexity.

## F. Explainability

- Use suitable permutation importance, global and local SHAP, feature effect analysis, error analysis, and subgroup analysis.
- Explain findings in business language and describe them as predictive associations. Use representative samples where explanation costs warrant sampling.

## G. Financial intelligence

- Use calibrated churn probabilities and verified revenue variables. The provisional monthly exposure score is churn probability × relevant monthly revenue.
- Verify revenue meaning and units. Leave currency unspecified until confirmed. Distinguish revenue, contribution, realized future losses, and recoverable value.
- Compare random, churn-only, revenue-only, churn probability × revenue, and expected net-benefit targeting where assumptions justify it. Use identical contact capacities such as 5%, 10%, 20%, and 30% where justified.
- On held-out data, compare historical churn-associated revenue captured. Use repeated random targeting or its analytical expectation. Disclose equivalent rankings under uniform assumptions.

## H. Retention economics

- Define expected net benefit as churn probability × conditional retention success probability × contribution value over the selected horizon − expected intervention cost.
- Document retention success assumptions, costs, margins, horizon, contact capacity, budget constraints, and break-even conditions. Use scenario and sensitivity analysis.
- Require suitable intervention and outcome evidence before claiming intervention effectiveness can be learned from the supplied data. Recommend a randomized controlled pilot to measure incremental retention effectiveness.

## I. Business presentation

- Define the executive audience. Ground the problem in credible market research and Company A evidence.
- Connect EDA findings to business decisions, explain ML methodology, report verified metrics, and demonstrate financial and operational usefulness.
- Give realistic implementation recommendations and disclose limitations and assumptions. Include required references and AI usage disclosures and follow official submission constraints.
- Include technical detail that supports the business proposal.

## J. Computational efficiency

- Workstation reference is the Intel Core i7-13650HX with 14 physical cores, 20 logical processors, approximately 16 GB RAM, and RTX 4060 Laptop GPU with 8 GB VRAM.
- Use the existing Python 3.10.11 virtual environment. Default to CPU with two model threads, one validation job, and one optimization trial at a time.
- Check available memory before intensive operations. Avoid unnecessary copies and use efficient types where safe.
- Use GPU acceleration only after verifying support and benefit. Avoid unnecessary deep learning, exhaustive grids, and excessive trials. Save reusable experiment artifacts in protected locations.

## K. Software engineering

- Use modular Python, configurable repository-relative paths, Windows-compatible path handling, and fixed seeds. Avoid hard-coded absolute paths and unnecessary abstractions.
- Use clear names, meaningful docstrings, and type hints where appropriate. Test critical transformations and financial calculations.
- Require separate authorization for web applications, APIs, or dashboards. Keep confidential data and artifacts outside Git. Require explicit permission to commit or push.

## L. Phase governance

- Work only on the authorized phase. At entry, read this file, PROGRESS.md, and relevant configuration and documentation. Identify dependencies, blockers, and deliverables.
- At exit, verify deliverables and run relevant tests. Update PROGRESS.md and DECISIONS.md. Update EXPERIMENT_LOG.md when experiments were performed.
- Report measured results, assumptions, limitations, and unresolved blockers. Stop and await authorization before the next phase.
