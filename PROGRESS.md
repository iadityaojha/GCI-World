# Project Progress

## Phase 0 completed

- Protected all eight original assignment files with Git ignore rules and verified that none are tracked or staged.
- Created the requested directory layout and verified that the original paths, file sizes, and SHA-256 hashes matched the pre-setup inventory.
- Isolated Python 3.10.11 in `.venv`. Installed binary wheels, recorded 16 direct dependencies and 71 resolved packages, passed `pip check`, and imported every direct dependency.
- Validated the YAML configuration and resolved both original dataset paths without opening customer records.
- Documented VS Code interpreter and notebook kernel selection.
- Established permanent engineering policies, project context, a phased roadmap, and measurable quality gates.

## Pending work and blockers

- No Phase 0 blockers remain. VS Code kernel selection and GPU acceleration are unverified.
- Available RAM was 2.24 GiB at verification. Recheck before a memory-intensive workload.
- Phase 2 verified the previously provisional target and customer identifier.

## Next phase

Phases 1–6 passed under the autonomous authorization. The data audit verified the schema, join and churn horizon. The final holdout remains protected. Development EDA, preprocessing, baselines and fixed boosted comparisons are complete. Eight automated tests passed. Snapshot dates, representative prevalence, intervention economics and GPU acceleration remain unverified.

See the [autonomous session report](reports/AUTONOMOUS_SESSION_REPORT.md) and [model comparison](reports/MODEL_COMPARISON.md) for the initial fixed development comparison.

## Notebook-first consolidation

- [Final_Analysis.ipynb](notebooks/Final_Analysis.ipynb) is the primary analysis. All 11 code cells ran locally through Section 10 and the preliminary development revenue comparison. The notebook reproduced the existing non-timing model metrics and retained the exact holdout and fold memberships.
- Colab execution remains unverified.

## Phases 7–8 completed

- Executed all eight new notebook code cells. Completed 90 inner trials, disjoint outer-fold calibration, TreeSHAP, subgroup error analysis and the paired revenue coverage bootstrap. Eight existing tests passed. Independently recomputed calibration and targeting metrics.
- CatBoost with sigmoid is the current probability-quality candidate. LightGBM with sigmoid remains the faster comparator. The existing final membership and development folds are unchanged. No final holdout prediction or evaluation was performed.
- Operating prevalence, feature snapshot dates, and intervention economics remain unverified.

## Final analytical notebook completed

- Froze engineered LightGBM and sigmoid before opening the protected holdout. Verified unchanged membership and scored the frozen model. Completed revenue exposure, targeting, illustrative financial and sensitivity analyses, and randomized pilot design.
- All six new code cells executed. Verified the primary endpoint, matched capacities, break-even identities and ROI ledgers. Eight tests passed.
- The final presentation and submission packaging await authorization. Operating conditions and Colab execution remain unverified.

## Independent QA and reproducibility audit

- Independently reproduced the holdout metrics and intervals, targeting, all scenario ledgers, and break-even and budget calculations. A fresh Windows kernel rebuilt the split from the original CSVs and executed all 25 code cells in 17.4 minutes. Compared 19 aggregate tables and found no non-timing numerical differences. Eight existing tests passed.
- Clarified the source and model attribution of the SHAP charts, corrected subgroup labels, added verified market and method references, and made scratch replay refuse a changed final decision. The original frozen artifacts and outcome receipt are unchanged.
- Analytical evidence is ready for presentation development. The PDF, matched references and AI disclosure, final filenames, student contribution and review, and Omnicampus delivery remain pending.

## Standalone Colab notebook

- Created [Final_Analysis_Colab.ipynb](notebooks/Final_Analysis_Colab.ipynb). The audited source notebook's SHA-256 was unchanged before and after conversion.
- Locally verified the simulated Drive layout, standalone reconstruction, frozen LightGBM refit, holdout and financial reference checks, and aggregate-only export. No tuning trials were rerun during conversion. Actual Colab execution remains unverified.

## Targeted robustness and decision updates

- Backed up both notebooks under ignored outputs. Restored genuine execution evidence with a 25-cell historical replay and three separately executed analytical additions. Seventeen historical aggregate tables reconciled, and original materials, splits, model, policy and evaluation receipt retained their fingerprints.
- Completed development-only feature ablations and a fixed source-block stress test, frozen LightGBM TreeSHAP, a two-variable profitability frontier and a refined pilot decision rule. The analytical additions are synchronized to Colab. Actual Colab execution remains unverified.
- Ready for authorized presentation development. The submission PDF, final references and AI disclosure still need packaging.

## Prompt 10B.1 completed

- Restored the missing Prompt 09D cells from the retained Colab source. The separate development-only replay matched five fitted or attribution tables, and the frontier reconciled from saved central scenario aggregates. The historical last-decile test excluded its entire cohort from model fitting and calibration. The pre-restoration local notebook had the same 25 code cell sources as its earlier backup. The event that removed the local Prompt 09D cells is unresolved.
- Checkpointed 37 sequential fits across five source cohorts, the development learning curve and the two fixed challengers. Five strictly excluded 20,000-position blocks cover all 80,000 development rows. The full configuration had within-block ROC-AUC 0.64585–0.71289 and coverage gains 1.622–3.004 pp versus revenue-only. Removing the combined timing groups weakened both metrics in every block. Source position was used for grouping only; chronology is unknown.
- Mean 25%-fit OOF AUC 0.669350 to 0.687949 at 100%. Paired 100% minus 25% AUC +0.018599 (95% CI +0.017152 to +0.019945) and coverage +0.618494 (95% CI +0.447608 to +0.794661) pp. Paired 100% minus 75% AUC +0.003298 (95% CI +0.002485 to +0.004068) and coverage +0.058714 (95% CI -0.053263 to +0.201665) pp. Subset seeds were 1420 and 1421. Training metrics are fold means, and validation metrics pool the fixed out-of-fold scores within each seed. Distinct seed predictions were never averaged into one model. Ranking and Brier improved at each measured size, with diminishing AUC gains. Coverage gains flattened near full size; the 75%→100% coverage interval includes zero. These comparisons do not establish an accuracy ceiling.
- **Native missing.** OOF AUC 0.688548, AP 0.678903, Brier 0.222299, ECE 0.003514 and coverage 44.841635%. Versus reference, AUC +0.000599 (95% CI -0.000083 to +0.001207), coverage -0.017477 (95% CI -0.146206 to +0.108464) pp, and Brier -0.000195 (95% CI -0.000367 to -0.000023). Positive AUC deltas in 3/3 folds and coverage deltas in 1/3. Predictive screen missed, business screen missed, Brier guard met. Mean fit/evaluation time 5.48/1.05s per fold.
- **Stronger regularization.** OOF AUC 0.685852, AP 0.674431, Brier 0.223149, ECE 0.002370 and coverage 44.845333%. Versus reference, AUC -0.002097 (95% CI -0.002721 to -0.001424), coverage -0.013779 (95% CI -0.138246 to +0.109936) pp, and Brier +0.000656 (95% CI +0.000475 to +0.000826). Positive AUC deltas in 0/3 folds and coverage deltas in 1/3. Predictive screen missed, business screen missed, Brier guard met. Mean fit/evaluation time 5.13/0.96s per fold.
- Retain the frozen LightGBM. No new holdout evaluation or presentation edit was performed. As-of lineage, related-account dependence, future-period transfer and operational economics remain unresolved.

## Prompt 10B.3 completed

- Completed the fixed LightGBM–CatBoost blend and one historical call-intensity block on matched development partitions. Preserve the frozen LightGBM as the validated benchmark. The controlled comparisons provide insufficient evidence for replacement.
- Six component fits and three behavioral fits completed in 248.32s at two CPU threads. Minimum available RAM before fitting was 2.593 GiB, and maximum sampled process RSS was 299.0 MiB. Verified original frozen artifacts and retained the holdout boundary. Aggregate evidence is under `outputs/tables/notebook_prompt10b3_*.csv`.

## Final analytical completion

- Closed predictive development and retained the frozen sigmoid LightGBM. Verified saved Prompt 09D, 10B.1 and 10B.3 evidence and the protected hashes.
- Replayed the approved cells in a clean local Jupyter kernel, matching 15 historical tables without rerunning predictive searches. Added matched package economics, cost-leakage diagnostics, and separate randomized targeting and offer designs.
- Central modeled net contribution vs BAU remains hypothetical. Competitive price credit (AI -23,760.13 MU, revenue-only -24,227.83 MU, AI break-even 40.83%). Three-month package (AI -18,799.57 MU, revenue-only -24,717.61 MU, AI break-even 34.20%). Six-month package (AI -37,465.40 MU, revenue-only -58,491.80 MU, AI break-even 42.79%).
- The analytical ZIP uses a provisional name. Slide PDF review, account-name filenames, matched portal citations and AI history, student review and delivery remain pending.

## Final Colab compatibility update

- Updated `notebooks/Final_Analysis_Colab.ipynb` to display the final sealed aggregate evidence and optionally replay the frozen analysis in an isolated Python subprocess. The report-only mode needs the analytical ZIP and no customer CSVs or package installs.
- Both modes passed locally, including the aggregate-only export and numerical checks for 19 replayed tables. The repository provenance preflight and all 10 tests passed. The primary notebook, analytical ZIP and protected artifacts retained their fingerprints. Hosted Google Colab execution remains unverified.
