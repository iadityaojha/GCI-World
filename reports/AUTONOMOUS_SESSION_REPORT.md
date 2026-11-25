# Autonomous session report

## Phase 1 checkpoint

PASS. Reviewed the official README and 18-page tutorial PDF, the dataset overview, the tutorial notebook source, and both sample presentations. Recorded six research deliverables and 12 hypotheses. Verified public regulator and academic sources. No tutorial cells ran. No materials were uploaded.

The README establishes the deadline, required package, citation and AI disclosure rules. The tutorial PDF's Colab walkthrough is optional guidance in this local workflow. The student must independently review, reproduce, and author the final proposal. Authenticated portal state and account name remain unverified.

Phase 2 will establish and protect the final holdout before exploratory analysis.

## Phase 2 checkpoint

PASS. Validated a complete one-to-one 100,000-customer join and verified a binary label for days 31–60 after observation. Protected 20,000 final rows and derived an ID-free 80,000-row development artifact. Five tests passed. See the data audit, join validation and leakage review for aggregate checks and limitations. Phase 3 will consume development only.

## Phase 3 checkpoint

PASS. Executed development-only EDA and created ten PNG/SVG chart pairs. The largest reported equipment contrast was 22.62 percentage points among customers with 25+ months of tenure. Usage decline also showed separation, while revenue change showed little. See the EDA report for sample sizes, uncertainty, and limitations.

## Phase 4 checkpoint

PASS. Verified 70 baseline features and 77 in the engineered set, with three shared development folds of 26,667, 26,667 and 26,666. Seven tests passed, including invalid denominators and training-local preprocessing. Development EDA informed feature engineering, so comparison estimates remain exploratory.

## Phase 5 checkpoint

PASS. Dummy prior and both logistic variants completed on the three shared folds. Mean ROC-AUC was 0.50000, 0.61418, and 0.61901 for dummy, baseline logistic and engineered logistic. Mean Brier scores were 0.24998, 0.24065 and 0.23959. The 0.50 reporting threshold yields no positive dummy calls. Saved fold metrics, protected out-of-fold predictions and baseline diagnostic charts.

## Phase 6 checkpoint and final status

**PASS** — Completed all six authorized phases. Engineered LightGBM led the fixed comparisons at ROC-AUC 0.68713, average precision 0.67672 and Brier 0.22281. CatBoost was close at 0.68592 ROC-AUC and 0.22332 Brier. Recommend LightGBM first and CatBoost as the optional comparator. No final model selected.

**PASS** — Eight automated tests passed. Verified membership sizes and separation, fold counts and complete OOF scores, 12 PNG/SVG chart pairs, and hash preservation and Git ignore coverage for all eight originals. Staging is empty. Models used CPU, two threads and one experiment at a time. Baselines used 12.09 s fit time and advanced models used 34.15 s, excluding overhead. Lowest pre-fit available RAM was 1.69 GiB. Assessment used development only after the structural and target-integrity audit.

**WARNING** — Near-balanced sampled prevalence, unknown snapshot dates, unspecified currency and unverified intervention effects limit interpretation. The preliminary OOF calibration and gains diagnostics characterize the supplied development sample. No financial projection or revenue-capture policy evaluation was performed.

**NOT VERIFIED** — Future-time generalization, operating prevalence, live portal account details, and GPU acceleration. No unresolved blocker for Phases 1–6. Phase 7 awaits explicit authorization.

## Deliverables and recovery

- Read the six files in [research](../research) for official requirements, dictionary and sample benchmarking, public market evidence, hypotheses and differentiation.
- Read [data audit](DATA_AUDIT.md), [join validation](JOIN_VALIDATION.md), [leakage review](LEAKAGE_REVIEW.md), [EDA](EDA_FINDINGS.md), [features](FEATURE_SPECIFICATION.md) and [model comparison](MODEL_COMPARISON.md) for detailed results, metrics and executable commands.
- Implementation is in [src/data](../src/data), [src/features](../src/features), and [src/models](../src/models). Tests are in [tests](../tests). Continue using the protected split and saved development folds.
- PROGRESS.md, DECISIONS.md, PROJECT_CONTEXT.md, README.md and EXPERIMENT_LOG.md record status and handoff. The verified target window and split parameters are in configs/project.yaml. Customer-level artifacts and generated outputs are ignored locally.
