# Development-only model comparison

Three identical stratified validation folds shared by all candidates. Approval covers Phases 1–6. Reporting threshold is score ≥0.50 and does not define a retention contact policy. All results are arithmetic means across folds unless labeled pooled OOF.

| Model | Features | ROC-AUC ± fold SD | Average precision | Accuracy | Precision | Recall | F1 | Log loss | Brier | Fit s/fold | Predict s/fold |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prior dummy | Baseline | 0.50000 ± 0.00000 | 0.49562 | 0.50438 | 0.00000 | 0.00000 | 0.00000 | 0.69311 | 0.24998 | 0.36 | 0.09 |
| Logistic | Baseline | 0.61418 ± 0.00239 | 0.59097 | 0.58380 | 0.58338 | 0.56066 | 0.57179 | 0.67477 | 0.24065 | 1.78 | 0.11 |
| Logistic | Engineered | 0.61901 ± 0.00297 | 0.59986 | 0.58434 | 0.58510 | 0.55470 | 0.56949 | 0.67292 | 0.23959 | 1.89 | 0.12 |
| XGBoost | Baseline | 0.67711 ± 0.00113 | 0.66217 | 0.62526 | 0.61817 | 0.63801 | 0.62791 | 0.64265 | 0.22592 | 2.13 | 0.13 |
| XGBoost | Engineered | 0.68475 ± 0.00030 | 0.67501 | 0.63024 | 0.62705 | 0.62683 | 0.62691 | 0.63728 | 0.22359 | 1.68 | 0.14 |
| LightGBM | Baseline | 0.67990 ± 0.00118 | 0.66553 | 0.62781 | 0.62173 | 0.63612 | 0.62882 | 0.64042 | 0.22495 | 1.49 | 0.22 |
| LightGBM | Engineered | 0.68713 ± 0.00082 | 0.67672 | 0.63360 | 0.62956 | 0.63354 | 0.63153 | 0.63556 | 0.22281 | 1.58 | 0.23 |
| CatBoost | Engineered | 0.68592 ± 0.00179 | 0.67623 | 0.63189 | 0.62866 | 0.62868 | 0.62864 | 0.63676 | 0.22332 | 4.50 | 0.12 |

Fold SD describes dispersion; folds share overlapping training data. The dummy predicts no positives at 0.50. Sparse one-hot preparation is shared across boosting models, and these are comparisons of specific configurations. Configurations use XGBoost 3.2.0 hist (240 trees, depth 4, LR .05), LightGBM 4.7.0 (240 trees, 24 leaves, depth cap 6, LR .05), CatBoost 1.2.10 (260 iterations, depth 5, LR .08), and scikit-learn 1.7.2. CatBoost was run on engineered features only to limit redundant ablations. Random Forest was omitted to concentrate the fixed budget on three viable boosting implementations.

## Preliminary reliability and gains

Engineered LightGBM pooled OOF mean score was 49.58% against 49.56% observed in development. Its mean absolute gap across ten quantile reliability bins was 0.97 percentage points, versus 1.29 for engineered CatBoost and 1.38 for engineered XGBoost. These are unweighted descriptive bin gaps. The near agreement of overall means cannot establish local or operational calibration. No calibrator was fitted.

Engineered LightGBM ranked 16.06% of observed churners in the top 10% of development scores and 29.23% in the top 20%, compared with random expectations of 10% and 20%. CatBoost captured 15.96% and 29.30%. The analysis uses expected random tie-breaking at the capacity boundary. This diagnostic measures observed churn capture, with no revenue or incremental retention claim.

For a later authorized phase, advance engineered LightGBM and optionally engineered CatBoost. LightGBM has the strongest combined measured metrics and faster fits. CatBoost offers a close comparator. Small AUC differences are exploratory. Preserve the final holdout and investigate representative prevalence and calibration before operational probability use.

## Reproduction and resource observations

From the repository root, use the existing interpreter and run these commands sequentially. Run the audit to create the protected boundary before EDA. The audit verifies any existing split against the configured sources and seed.

```powershell
.\.venv\Scripts\python.exe -B -m src.data.audit
.\.venv\Scripts\python.exe -B -m src.data.eda
.\.venv\Scripts\python.exe -B -m src.features.pipeline
.\.venv\Scripts\python.exe -B -m src.models.compare baseline
.\.venv\Scripts\python.exe -B -m src.models.compare advanced
.\.venv\Scripts\python.exe -B -m src.models.diagnostics
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider
```

Baseline took 12.09 s of measured fit time and 0.95 s prediction time across nine folds. Advanced runs took 34.15 s of fit time and 2.52 s prediction time across fifteen folds, excluding imports, diagnostics and I/O. Models ran sequentially using CPU and two threads. Lowest pre-fit available system RAM was 1.69 GiB. Maximum sampled post-fit RSS was about 430 MiB, and RSS snapshots are not peak memory. Final available RAM was 2.03 GiB.

The ignored outputs contain fold tables, aggregate comparison CSVs, reliability and gains JSON, ROC/PR/calibration/gains chart pairs, and local confidential OOF predictions. Retain the OOF files under Git ignore.
