# Experiment Log

Copy this template for each run. Phase 0 has no experiment results.

## Experiment ID

| Field | Entry |
|---|---|
| Run date and code revision | |
| Objective and hypothesis | |
| Model and library version | |
| Features and exclusions | |
| Validation strategy and leakage controls | |
| Hyperparameters | |
| Metrics and evaluation split | |
| Runtime and hardware | |
| Random seed | |
| Configuration and artifact paths | |
| Observations and next decision | |

Record aggregate results only. Keep customer-level artifacts in ignored local paths.

## Phase 5 — Development baselines

2026-11-25, local working tree, Python 3.10.11 and scikit-learn 1.7.2. Seed 42, three shared stratified folds, fold-local preprocessing and threshold ≥0.50. CPU, two threads, one candidate at a time. Dummy uses prior probability. Logistic regression uses default L2 regularization and 500 maximum iterations. The engineered set is the baseline plus seven features documented in the feature specification. Mean ROC-AUC was 0.50000 for dummy, 0.61418 for baseline logistic and 0.61901 for engineered logistic. Fold metrics, fit and prediction times, and OOF diagnostics are stored under ignored outputs. Continue with fixed-budget boosted models.

## Phase 6 — Fixed boosting comparisons

2026-11-25, same folds, seed, CPU and reporting threshold. Evaluated XGBoost and LightGBM on both feature sets and CatBoost on the engineered set. The [comparison](reports/MODEL_COMPARISON.md) records library versions, model settings, fold variation, timing, full metrics, reliability and gains. Engineered LightGBM led at ROC-AUC 0.68713 and Brier 0.22281. CatBoost was close. Advanced fitting took 34.15 s in aggregate. All eight tests passed. Defer calibrator fitting and any optimization until Phase 7 is authorized.

## Notebook consolidation and retrospective revenue coverage

Locally executed [Final_Analysis.ipynb](notebooks/Final_Analysis.ipynb) with the same fixed models and folds. All non-timing comparison metrics matched within floating-point precision. On 79,692 eligible development rows with positive finite mean monthly revenue, the 20% capacity captured 20.00% under random expectation, 27.15% with churn score, 42.16% with revenue, and 44.85% with score × revenue. This is historical coverage using LightGBM out-of-fold scores. It measures neither treatment effectiveness nor recoverable value. The completed notebook took 60.2 s, including 48.24 s model fitting and 3.62 s prediction.

## Phases 7–8 — Nested tuning, calibration, and robustness

Ran 15 Optuna trials per family in each of three existing outer folds with disjoint calibration and outer evaluation. Matched fixed-to-tuned AUC changed from 0.68654 to 0.68748 for LightGBM and 0.68541 to 0.68812 for CatBoost. Sigmoid yielded Brier scores of 0.22260 and 0.22250, respectively. At 20% capacity, CatBoost score × revenue captured 44.70% versus 42.16% for revenue-only, a 2.54-point increment (paired development bootstrap interval 2.22–2.85). Equipment age, tenure and three-month usage ratio led CatBoost TreeSHAP. Runtime was 17.26 minutes with sequential CPU trials. Full configurations, metrics and charts are in the notebook and its aggregate outputs.

## Final evaluation freeze

Frozen at 12:25:31 UTC on 25 November 2026 before opening final outcomes. Policy SHA-256 is `8a6793a9b2a07300382e803b491c8de53c73744af34a3e52cb3b55d395a74cee`. On one shared development selection partition, chose LightGBM with 281 trees, learning rate 0.0272789, depth 8, 33 leaves, 103 minimum child samples, feature fraction 0.790630, row fraction 0.825388, L1 0.120473 and L2 0.0103632. Refit on 64,000 development rows and fitted sigmoid on the other 16,000. Use the frozen 77 features, threshold 0.50 and original 20,000-row holdout. The primary endpoint is positive-revenue risk × revenue versus revenue-only coverage at 20% capacity, with 1,000 paired customer bootstrap replicates. The hash-verified policy artifact and notebook record the other endpoints, segments and illustrative scenario inputs. CatBoost remains a development challenger.

## Final holdout and financial decision analysis

The final holdout yielded ROC-AUC 0.68765, average precision 0.67947, Brier 0.22238 and log loss 0.63438. At 20% capacity on 19,934 eligible customers, risk × revenue captured 44.14% of historical churn-associated revenue versus 41.43% for revenue-only, a 2.71-point difference (95% paired interval 2.06–3.36). The primary evaluation receipt matches the frozen policy and model. Under central illustrative inputs, net benefit was 3,282 MU for risk × revenue and 2,442 MU for revenue-only. The modeled incremental ML advantage was 841 MU after 1,500 MU additional cost. Results are sample-based and conditional. The randomized pilot is the proposed mechanism for measuring real incremental effects.

## Targeted robustness, frozen LightGBM explanation and decision frontier

The 25-cell isolated historical replay matched 17 saved aggregate tables within numerical tolerance. Eight fixed-parameter ablations used existing development fold membership and disjoint sigmoid partitions. Pooled AUC was 0.68795 for all features, 0.68690 without reported changes, 0.68682 when suppressing billing flags, and 0.61979 for the combined timing ablation. The 8,019-row last-source-block stress test produced AUC 0.69405 and +2.995 pp revenue coverage over revenue-only with all features. Source order is not verified chronology and was excluded from predictors. Frozen LightGBM TreeSHAP on 1,200 development calibration rows passed raw-margin additivity with maximum error 6.33e-08. The central frontier independently verified campaign and incremental break-even at 9.05% and 6.41% conditional effectiveness. No new search or model-selection decision was made.

## Prompt 10B.1 — Controlled development improvement

The retained Prompt 09D source matched six saved tables. The robustness and SHAP cells replayed on development, with the frontier reconciled from saved contribution aggregates. Replay elapsed 141.04s. Prompt 10B.1 then used the predeclared protocol and two CPU threads. Checkpoint runtimes were source cohorts 75.9s, learning curve 172.5s, native missing 36.8s, stronger regularization 34.1s. Lowest sampled pre-fit RAM was 2.194 GiB.

The source-cohort variants were the full and combined-timing-removal fixed LightGBM models on five 20,000-position blocks, excluding each entire block from fitting and calibration. The learning curve used matching outer folds, 25/50/75/100% of fitting rows, and seeds 1420/1421 below full size. The native numeric challenger removed numeric imputation and flags and kept nominal processing fixed. The regularized challenger changed depth to 6, leaves to 20, minimum child samples to 160, L1 to 0.4 and L2 to 1.0. No searches ran.

Five strictly excluded 20,000-position blocks cover all 80,000 development rows. The full configuration had within-block ROC-AUC 0.64585–0.71289 and coverage gains 1.622–3.004 pp versus revenue-only. Removing the combined timing groups weakened both metrics in every block. Source position was used for grouping only; chronology is unknown. Mean 25%-fit OOF AUC 0.669350 to 0.687949 at 100%. Paired 100% minus 25% AUC +0.018599 (95% CI +0.017152 to +0.019945) and coverage +0.618494 (95% CI +0.447608 to +0.794661) pp. Paired 100% minus 75% AUC +0.003298 (95% CI +0.002485 to +0.004068) and coverage +0.058714 (95% CI -0.053263 to +0.201665) pp. Subset seeds were 1420 and 1421. Training metrics are fold means, and validation metrics pool the fixed out-of-fold scores within each seed. Distinct seed predictions were never averaged into one model. Ranking and Brier improved at each measured size, with diminishing AUC gains. Coverage gains flattened near full size; the 75%→100% coverage interval includes zero. These comparisons do not establish an accuracy ceiling.

- **Native missing.** OOF AUC 0.688548, AP 0.678903, Brier 0.222299, ECE 0.003514 and coverage 44.841635%. Versus reference, AUC +0.000599 (95% CI -0.000083 to +0.001207), coverage -0.017477 (95% CI -0.146206 to +0.108464) pp, and Brier -0.000195 (95% CI -0.000367 to -0.000023). Positive AUC deltas in 3/3 folds and coverage deltas in 1/3. Predictive screen missed, business screen missed, Brier guard met. Mean fit/evaluation time 5.48/1.05s per fold.
- **Stronger regularization.** OOF AUC 0.685852, AP 0.674431, Brier 0.223149, ECE 0.002370 and coverage 44.845333%. Versus reference, AUC -0.002097 (95% CI -0.002721 to -0.001424), coverage -0.013779 (95% CI -0.138246 to +0.109936) pp, and Brier +0.000656 (95% CI +0.000475 to +0.000826). Positive AUC deltas in 0/3 folds and coverage deltas in 1/3. Predictive screen missed, business screen missed, Brier guard met. Mean fit/evaluation time 5.13/0.96s per fold.

Intervals use 500 paired, fold-stratified development bootstraps conditional on the fitted scores. Artifacts are in `outputs/tables/notebook_prompt10b1_*.csv` and the learning plot is under `outputs/figures/`. Checkpoints and immutable protocol are under `outputs/prompt10b1/`. The historical frozen policy, model, fold, split and evaluation receipt hashes were verified before and after.

## Prompt 10B.3 — Fixed blend and historical call intensity

The components follow the existing three development folds, frozen 281-tree LightGBM configuration and the saved per-fold CatBoost configurations (433, 472 and 498 trees). Preprocessing and fit rows match across components, with disjoint sigmoid calibration at seeds 42–44. Each component supplies half the blended probability. Classification uses 0.50. The behavior challenger adds only `avg3mou / avg3qty` and `avg6mou / avg6qty`, each in its own documented trailing window. Nonfinite input, negative numerator or nonpositive denominator yields missing. These are minutes per reported call indexes. The exact extract cutoff and equivalence of call-event populations remain unverified. All settings are in `outputs/prompt10b3/protocol.json`.

- **50:50 blend.** Pooled OOF AUC 0.689397, AP 0.679683, Brier 0.222088, ECE 0.003502 and coverage 44.898545% at matched 20% reach.
  - Versus LightGBM, AUC +0.001448 (95% CI +0.000962 to +0.001931), Brier -0.000406 (95% CI -0.000534 to -0.000270) and coverage +0.039433 (95% CI -0.079550 to +0.138895) pp. AUC increased in 3/3 folds and coverage in 1/3. Predictive screen missed, commercial screen missed, Brier guard met.
  - Versus CatBoost, AUC +0.001352 (95% CI +0.000853 to +0.001871), Brier -0.000415 (95% CI -0.000552 to -0.000288) and coverage +0.194591 (95% CI +0.082094 to +0.303710) pp. AUC increased in 3/3 folds and coverage in 3/3. Predictive screen missed, commercial screen missed, Brier guard met.
- **LightGBM + historical call intensity.** Pooled OOF AUC 0.688758, AP 0.677986, Brier 0.222273, ECE 0.004004 and coverage 44.879302% at matched 20% reach.
  - Versus LightGBM, AUC +0.000808 (95% CI +0.000130 to +0.001597), Brier -0.000221 (95% CI -0.000414 to -0.000043) and coverage +0.020191 (95% CI -0.097245 to +0.146641) pp. AUC increased in 2/3 folds and coverage in 1/3. Predictive screen missed, commercial screen missed, Brier guard met.

LightGBM and CatBoost score correlation was 0.97041. They shared 26,309 classification errors, with 3,051 LightGBM-only and 3,064 CatBoost-only errors. Their 20% targeting queues overlapped 94.209%.

Coverage uses risk × positive finite revenue, identical eligible populations at 5%, 10%, 20%, and 30% capacity, floor-rounded contacts and expected fractional ties. Primary comparison is at 20%. Pooled contrasts use 500 paired fold-stratified resamples of fixed OOF scores, with pointwise intervals. The cohort/date and treatment-effect limitations remain. The final holdout was not opened or scored. Six component fits and three behavioral fits completed in 248.32s at two CPU threads. Minimum available RAM before fitting was 2.593 GiB, and maximum sampled process RSS was 299.0 MiB.

Preserve the frozen LightGBM as the validated benchmark. The controlled comparisons provide insufficient evidence for replacement. Tables and stage receipts are under `outputs/tables/` and `outputs/prompt10b3/`.

## Final integrity replay and package scenarios

Used a fresh local Python 3.10.11 kernel and two CPU threads. Matched 15 historical aggregate tables in 82.65 seconds. Verified development checkpoint provenance, split/fold reconstruction and the original frozen model, policy and receipt. This run conducted no new predictive search. New package ledgers are cost scenarios from two matched 20% queues using frozen scores and positive monthly billing. They include normally billed discounts to stayers, pre-exit credits and credits on incremental service. Competitive price credit (AI -23,760.13 MU, revenue-only -24,227.83 MU, AI break-even 40.83%). Three-month package (AI -18,799.57 MU, revenue-only -24,717.61 MU, AI break-even 34.20%). Six-month package (AI -37,465.40 MU, revenue-only -58,491.80 MU, AI break-even 42.79%). There were no observed treatment outcomes.
