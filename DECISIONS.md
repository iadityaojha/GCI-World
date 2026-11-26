# Engineering Decisions

| Decision | Justification |
|---|---|
| Build one retention decision workflow | Churn probability and revenue exposure inform which customers to prioritize under budget and capacity constraints. |
| Reference the original CSVs in place | Repository-relative configuration avoids duplicate confidential datasets and supports Windows paths with spaces. |
| Ignore original materials and local artifacts | Reduces the risk of accidentally staging confidential data, course content, generated outputs, and submission files. |
| Isolate Python and pin dependency versions | Supports reproduction on Windows x64 with Python 3.10.11 and avoids changing the shared installation. |
| Start with CPU and bounded parallelism | Two model threads, one trial, and one validation job limit concurrent memory use. |
| Treat schema names as provisional | The data audit must verify the configured target and customer identifier. |
| Govern work through phase-specific authorization | Each phase has entry dependencies, deliverables, and verification criteria. Official requirements are verified before analytical work. |
| Protect the final holdout before exploratory decisions | Exploration, preprocessing, tuning, calibration, and policy selection must use development data to preserve an independent final evaluation. |
| Use internal evidence-based quality gates | The checklist supports verification and traceability while official documents determine assignment compliance. |
| Use the official README and tutorial to verify the package | Phase 1 confirmed the deadline, artifacts, citations, AI disclosure and originality requirements. The final proposal remains the student's work. |
| Use a seeded stratified 80/20 customer split | Each customer appears once and no reliable timestamp is available. Source hashes bind the frozen positional membership to the original files. |
| Exclude IDs, source order, undocumented fields and sensitive proxies | These inputs are unsuitable for the primary model. Calendar-time transportability and exact source cutoff remain unverified. |
| Treat EDA as exploratory and report sampled prevalence | Development comparisons are useful for hypotheses. Unknown sampling design and intervention effects limit operational interpretation. |
| Use three shared stratified development folds and fold-local preprocessing | Controls runtime and comparison variance. Fits imputation, encoding and scaling only on each training fold. |
| Compare a prior-only dummy and logistic ablation before boosting | Establishes one no-skill comparator and an interpretable learned reference. Use 0.50 for reproducible reporting and reserve policy threshold selection for later. |
| Shortlist engineered LightGBM and optionally CatBoost | LightGBM led discrimination and proper probability scores among fixed candidates. CatBoost offers a close comparator, and gains were nearly tied at 20% capacity. |
| Keep calibration findings descriptive in Phase 6 | Development OOF reliability evaluates the supplied sample. Fitting a calibrator and validating operating prevalence remain separate work. |
| Use one self-contained notebook as the analytical deliverable | Preserve validated modules and artifacts for reference. The notebook runs from the originals and verifies the existing split without relying on local custom modules. |
| Select sigmoid on disjoint development folds | CatBoost led sample probability quality by a small margin. Keep LightGBM as the much faster comparator. Use paired customer bootstrap intervals only for retrospective development coverage. |
| Freeze LightGBM with sigmoid as the primary model and retain CatBoost as a development challenger | The small development quality difference favored CatBoost while LightGBM fitted substantially faster and had slightly stronger coverage at three of four capacities. A common development-only comparison selected the LightGBM configuration. |
| Use the revenue-only policy as the active pilot comparator | It already covers substantial revenue exposure. Evaluate incremental net contribution at matched reach before expanding the ML campaign. |
| Require a clean replay to match the original final decision | Isolate replay artifacts, preserve the original freeze and receipt, and fail before scoring if the replay does not reproduce the frozen configuration or segment boundaries. |
| Keep a separate Colab copy | Preserve the audited notebook byte for byte. Rebuild from the two original CSVs in CPU runtime storage and leave Drive export off by default. |
| Treat feature ablations and the last Record source block as development diagnostics | Hold parameters, calibration procedure and policy comparisons fixed. Exclude source positions from predictors. Keep the final evaluated model and its receipt unchanged. |
| Require positive campaign value and incremental value before preferring ML | The illustrative campaign and incremental break-even thresholds answer different questions. The pilot decision uses realized intention-to-treat net contribution and prespecified guardrails. |

## Prompt 10B.1 decisions

- Keep the frozen LightGBM decision and evaluation receipt. The 10B.1 assessments are development-only. Interpret threshold results separately from commercial advancement and operational validation.
- Use the actual strict last-decile replay to interpret Prompt 09D. The new five-block results test robustness to source-cohort exclusion. Source ordering does not establish time ordering.
- Preserve the fit and independent calibration memberships when comparing modeling changes. Checkpoint aggregate tables per stage. Keep the minimally retained anonymous reference OOF scores in ignored local run storage for paired resumption.

## Prompt 10B.3 decision

Preserve the frozen LightGBM as the validated benchmark. The controlled comparisons provide insufficient evidence for replacement. Model assessment stays within the two supplied CSVs. As-of lineage, future-period validation and intervention economics remain unresolved.

## Final analytical decision

Retain the frozen sigmoid-calibrated LightGBM and independently verified historical results. Keep package offers hypothetical until Finance validates terms and separate targeting and offer trials establish incremental contribution. Model discount leakage and existing billing explicitly. Preserve the holdout evidence and use the sealed-model integrity replay for the submission package.

## Colab compatibility

Use the existing sealed analytical ZIP for the final Colab notebook. Default to its verified aggregates and run the optional frozen replay in a separate Python process with isolated binary wheels. Validate the replay against the original CSV and sealed table fingerprints. Keep the historical Colab notebook's verified source in the existing provenance backup so the earlier execution lineage remains auditable.
