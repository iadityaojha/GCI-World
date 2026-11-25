# Project Context

## Identity and business problem

**AI-Powered Customer Churn Intelligence and Revenue Protection System** serves Company A in telecommunications. Rank 1 and top 1% are aspirations. Customer churn creates revenue exposure, while limited retention capacity and budget make intervention prioritization necessary. The project will predict churn, explain predictive indicators, estimate exposure and potential benefits under explicit assumptions, and recommend actions executives can evaluate and pilot.

The governing research question is how much defensible predictive and business value we can extract from the university-provided resources. Only `Client.csv` and `Record.csv` supply predictive data. The official dictionary and course materials govern interpretation. External literature can inform methods within this evidence base. External customer data, dataset matching, synthetic training records, pretrained predictive models and incompatible industry score benchmarks are outside scope.

## Integrated solution architecture

| Layer | Role and handoff |
|---|---|
| Customer intelligence | Audit source data and establish a reproducible customer observation grain, eligible features, and outcome definition for modeling. |
| Predictive intelligence | Estimate and validate calibrated churn probabilities, with uncertainty and performance measured on suitable held-out data. |
| Explainable intelligence | Explain predictive associations and assess errors and subgroup performance to help stakeholders interpret and use scores. |
| Financial intelligence | Combine validated revenue inputs with calibrated churn probabilities to estimate exposure. Supply contribution and cost scenarios for intervention decisions. |
| Retention intelligence | Compare targeting policies at common capacities and budgets, estimate scenario-based net benefit, and recommend a randomized pilot. |

## Confirmed engineering decisions and environment

The workflow uses original files in place, repository-relative configuration, default seed 42, and a local Windows x64 Python 3.10.11 environment at `.venv/Scripts/python.exe`. Phase 0 verified 16 direct imports, 71 resolved packages, and dependency consistency. Default execution is CPU with two model threads, one validation job, and one optimization trial at a time. The workstation has an i7-13650HX with 14 physical cores and 20 logical processors, approximately 16 GB RAM, and an RTX 4060 Laptop GPU with 8 GB VRAM. Available RAM was 2.24 GiB at initialization verification. Recheck it before intensive work.

## Dataset locations

- `05. Final Assignment (due Nov 28)/Final Assignment/telecom/Client.csv`
- `05. Final Assignment (due Nov 28)/Final Assignment/telecom/Record.csv`

Both paths are configured in `configs/project.yaml`. Keep originals, course materials, customer-level outputs, and other confidential artifacts local and outside Git, shared notebooks, and external services. Use aggregate reporting and review staged paths and notebook outputs.

## Current status and outstanding verification

Phases 0–6 are complete. `Customer_ID` is a unique shared key and `churn` measures churn on days 31–60 after observation. An untouched final holdout is protected from development, and LightGBM and CatBoost were shortlisted from development comparisons. Observation dates, operational prevalence, currency, VS Code kernel selection and GPU acceleration remain unverified. Intervention costs, contribution margins, and incremental treatment effects remain unknown. Phase 7 awaits authorization.
