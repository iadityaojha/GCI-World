# AI-Powered Customer Churn Intelligence and Revenue Protection System

Company A is a telecommunications client. The system will combine churn risk and revenue exposure to prioritize retention interventions within budget and operational capacity. The competitive target is the top 1%, with a Rank 1 ambition.

## Repository layout

| Path | Purpose |
|---|---|
| `05. Final Assignment (due Nov 28)/` | Original local assignment materials |
| `configs/` | Project settings and paths relative to the repository root |
| `data/{raw,processed}/` | Local storage for data artifacts if required |
| `notebooks/` | Analysis notebooks |
| `src/{data,features,models,evaluation,business,visualization}/` | Implementation modules |
| `tests/` | Automated checks |
| `research/`, `reports/` | Research notes and reports |
| `outputs/{figures,tables,models,metrics}/`, `submission/` | Local generated artifacts and submission files |

## Environment setup

From the repository root in PowerShell, use Windows x64 Python 3.10.11.

```powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
```

In VS Code, run **Python: Select Interpreter** and select `.venv\Scripts\python.exe`. In the notebook's **Select Kernel** menu, choose the same Python environment. Use the project as the workspace root.

## Data confidentiality

Keep the original files in their local assignment folder. The configured dataset paths reference those files in place. Treat source data, derived customer-level data, predictions, and course materials as confidential. Keep them out of commits, shared notebooks, and external services. Review staged paths and notebook outputs before committing future work.

## Reproducibility

`requirements.txt` lists direct dependencies. `requirements-lock.txt` pins the resolved environment for Windows x64 and Python 3.10.11. Resolve the paths in `configs/project.yaml` against the repository root with `pathlib` so spaces in paths work on Windows. Record configuration, seed, validation design, and runtime in `EXPERIMENT_LOG.md` for each future run.

### Reproduce the closed analysis

Extract the analytical ZIP and run from its root with the locked environment. Use the authorized original `Client.csv` and `Record.csv` in their local telecom directory.

```powershell
.\.venv\Scripts\python.exe -B -m src.evaluation.final_analytical_verification --data-dir "<authorized telecom folder>"
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider
```

The verification command checks fingerprints, regenerates the split and runs the approved integrity cells in a fresh local Jupyter kernel. It verifies prior development checkpoints and compares the frozen holdout, explanation and economic ledgers to the saved aggregates. Its 1 GiB memory guard and two CPU threads also apply to the packaged run. The command bypasses the historical model searches. The notebook archive copy has cleared outputs and includes the verified aggregate evidence, the frozen fitted artifact, its policy and evaluation receipt. The ZIP contains no original CSVs, private row-level predictions or split memberships. The historical development runner source is included for auditability. Its private working artifacts stay in the original local workspace.

### Use Google Colab

Open [Final_Analysis_Colab.ipynb](notebooks/Final_Analysis_Colab.ipynb) on a CPU runtime and put the original `submission/Company_A_reproducible_analysis.zip` in the configured input folder. **Run all** displays the saved aggregate results without installing packages or reading the customer CSVs. To repeat integrity checks, authorize cloud use of the original CSVs, place them beside the ZIP and enable `RUN_FROZEN_REPLAY`. Replay runs in an isolated Python process and keeps packages and outputs in runtime storage. Use the notebook's input and export instructions. Hosted Colab execution is unverified.

## Current status

Predictive optimization is closed. Use the frozen sigmoid-calibrated LightGBM, the final notebook and the presentation handoff for the approved analytical results. Package economics are hypothetical and the two proposed pilots require authorization and operational inputs. The course PDF, matched portal citations and AI-history disclosure, verified account-name filenames and portal submission remain separate tasks.

See [AGENTS.md](AGENTS.md) for engineering policies, [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for scope, [PROJECT_PLAN.md](PROJECT_PLAN.md) for phase gates, and [QUALITY_CHECKLIST.md](QUALITY_CHECKLIST.md) for verification criteria.
