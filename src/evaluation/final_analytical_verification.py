"""Verify the closed analysis in a fresh local kernel without rerunning model searches."""
import argparse
import ast
import json
import os
import sys
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from time import perf_counter

from src.evaluation import controlled_improvement as shared


ROOT, OUTPUT = shared.ROOT, shared.OUTPUT
LOCK = OUTPUT / "prompt10b1/protocol.json"
REPLAY_TABLES = (
    "final_holdout_metrics", "final_confusion", "final_revenue_exposure",
    "final_risk_value_segments", "final_targeting", "final_targeting_intervals",
    "financial_scenarios", "incremental_ml_value", "break_even", "budget_queue",
    "capacity_sensitivity", "one_way_sensitivity", "joint_profitability_frontier",
    "final_lightgbm_attribution", "final_lightgbm_equipment_tenure",
)
BUSINESS_TABLES = ("package_queue_moments", "package_scenarios", "package_bau", "package_sensitivity")


def path_hashes(paths, allow_missing=()):
    for name, digest in paths.items():
        path = ROOT / name
        if name in allow_missing and not path.exists():
            continue
        shared.ensure(shared.digest(path) == digest, f"Fingerprint mismatch: {name}")


def verify_saved_evidence(data_dir):
    from src.evaluation.final_predictive_comparison import PROTOCOL_HASH as final_protocol_hash

    shared.ensure(shared.digest(LOCK) == shared.PROTOCOL_SHA256, "10B.1 protocol mismatch.")
    protected = shared.read_json(LOCK)["protected_sha256"]
    path_hashes(protected, ("data/processed/split.json", "data/processed/cv_folds.npy"))
    policy = shared.read_json(shared.POLICY)
    for label, digest in policy["source_sha256"].items():
        shared.ensure(shared.digest(data_dir / f"{label.title()}.csv") == digest, f"{label} source mismatch.")
    receipt = shared.read_json(OUTPUT / "metrics/notebook_final_validation_receipt.json")
    shared.ensure(receipt["policy_sha256"] == shared.digest(shared.POLICY)
                  and receipt["model_sha256"] == policy["model_artifact_sha256"] == shared.digest(shared.MODEL),
                  "Frozen policy, model and receipt are inconsistent.")
    provenance = shared.read_json(OUTPUT / "prompt10b1/provenance_verification.json")
    shared.ensure(provenance["strict_tail_holdout"], "Missing verified strict source-tail exclusion.")
    path_hashes({f"outputs/tables/{name}": digest for name, digest in provenance["saved_table_sha256"].items()})
    local = shared.source_map(shared.LOCAL_NOTEBOOK)
    if shared.COLAB_NOTEBOOK.exists():
        historical_colab = shared.COLAB_NOTEBOOK
        if shared.digest(historical_colab) != provenance["source_notebook_sha256"]:
            historical_colab = shared.RUN / "provenance/Final_Analysis_Colab.ipynb"
        shared.ensure(historical_colab.is_file() and
                      shared.digest(historical_colab) == provenance["source_notebook_sha256"],
                      "Colab provenance digest mismatch.")
        latest = shared.source_map(historical_colab)
        shared.ensure(all(local.get(k) == value for k, value in latest.items() if k.startswith("review-")),
                      "The restored Prompt 09D cells differ from their verified source.")
        backup = shared.RUN / "provenance/Final_Analysis.ipynb"
        if backup.is_file():
            original = shared.source_map(backup)
            shared.ensure(all(local.get(k) == value for k, value in original.items()),
                          "Historical primary notebook cells differ from the restored baseline.")
    else:
        manifest = shared.read_json(ROOT / "submission_manifest.json")
        path_hashes(manifest["files"])
    learning_checkpoint = shared.read_json(OUTPUT / "prompt10b1/checkpoint_learning_curve.json")
    shared.ensure(learning_checkpoint["plot_renderer_sha256"] ==
                  shared.digest(ROOT/"src/evaluation/controlled_improvement.py"), "10B.1 source mismatch.")
    phase3 = OUTPUT / "prompt10b3/protocol.json"
    shared.ensure(shared.digest(phase3) == final_protocol_hash, "10B.3 predeclared protocol mismatch.")
    archived = ("notebooks/Final_Analysis_Colab.ipynb",
                "05. Final Assignment (due Nov 28)/Final Assignment/ENG_Company _A_ Dataset Overview.docx")
    input_hashes = shared.read_json(phase3)["input_hashes"].copy()
    if shared.COLAB_NOTEBOOK.exists():
        historical_digest = input_hashes.pop("notebooks/Final_Analysis_Colab.ipynb")
        shared.ensure(shared.digest(historical_colab) == historical_digest,
                      "Historical 10B.3 Colab source mismatch.")
    path_hashes(input_hashes, archived if not shared.COLAB_NOTEBOOK.exists() else ())
    stages = []
    for phase, names in (("10b1", ("source_cohorts","learning_curve","native_missing","stronger_regularization")),
                         ("10b3", ("ensemble","behavior"))):
        phase_root = OUTPUT / f"prompt{phase}"
        protocol_hash = shared.digest(phase_root / "protocol.json")
        for name in names:
            record = shared.read_json(phase_root / f"checkpoint_{name}.json")
            shared.ensure(record["protocol_sha256"] == protocol_hash, f"{phase} {name} protocol mismatch.")
            path_hashes(record.get("artifacts", record.get("tables")),
                        ("outputs/prompt10b1/private_reference_oof.npy",))
            stages.append(f"{phase}:{name}")
    shared.ensure("package-27-analysis" in local, "Primary notebook is missing the final financial analysis.")
    return protected, local, stages


def definitions(source, names):
    tree = ast.parse(source)
    wanted = [node for node in tree.body if
              (isinstance(node, ast.FunctionDef) and node.name in names) or
              (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets))]
    return "\n\n".join(ast.get_source_segment(source, node) for node in wanted)


def prepare_cells(sources):
    foundation = ["analysis-3","analysis-5","analysis-7","analysis-9","analysis-10","analysis-12","analysis-14"]
    helpers = "\n\n".join([
        "from datetime import datetime, timezone\nimport io\nimport joblib\nfrom scipy.special import expit, logit\n"
        "from sklearn.metrics import confusion_matrix\nfrom lightgbm import LGBMClassifier",
        definitions(sources["phase7-helpers"], {"METRIC_MAP","THRESHOLD_MAP","score_metrics","predict_booster"}),
        definitions(sources["phase7-calibration"], {"reliability"}),
        definitions(sources["phase8-stability"], {"ranked_groups","weighted_capture"}),
        definitions(sources["phase8-shap"], {"feature_groups"}),
        definitions(sources["phase9-freeze"], {"verify_final_boundary"}),
        """
freeze_path = OUTPUT / "models/notebook_final_freeze.json"
model_path = OUTPUT / "models/notebook_final_model.joblib"
holdout_receipt_path = OUTPUT / "metrics/notebook_final_validation_receipt.json"
frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
d_hash, h_hash = frozen["development_membership_sha256"], frozen["holdout_membership_sha256"]
bounds = frozen["split_seeds"]
variable_budget_mu = frozen["variable_budget_mu"]
fold_bytes = io.BytesIO()
np.save(fold_bytes, folds, allow_pickle=False)
frozen_hashes = json.loads((ROOT / "outputs/prompt10b1/protocol.json").read_text())["protected_sha256"]
assert hashlib.sha256(fold_bytes.getvalue()).hexdigest() == frozen_hashes["data/processed/cv_folds.npy"]
calibration_summary = pd.read_csv(ROOT / "outputs/tables/notebook_calibration.csv", index_col=["family","method"])
fit_rows, cal_rows = train_test_split(np.arange(len(target)), test_size=.20, stratify=target,
                                     random_state=bounds["fit"])
verify_final_boundary()
""",
    ])
    scoring = ["phase9-holdout","phase9-exposure","phase10-targeting","phase11-finance","phase11-sensitivity",
               "prompt09d-local-positions","review-lightgbm","review-frontier","package-27-analysis"]
    tasks = [(k,sources[k]) for k in foundation]
    tasks.insert(1, ("isolate", """
display = lambda *args, **kwargs: None
SAVE_PRIVATE_OOF = False
paths = {name: Path(os.environ["GCI_DATA_DIR"]) / f"{name.title()}.csv" for name in ("client","record")}
"""))
    return tasks + [("verified-frozen-state",helpers)] + [(k,sources[k]) for k in scoring]


def execute_kernel(tasks, data_dir, work):
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager

    kernels = work / "kernels"
    kernel = kernels / "gci-final"
    kernel.mkdir(parents=True)
    (kernel / "kernel.json").write_text(json.dumps(dict(display_name="GCI final local",
        language="python", argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"])), encoding="utf-8")
    env = dict(os.environ, GCI_DATA_DIR=str(data_dir), GCI_WORK_ROOT=str(work),
               MPLBACKEND="Agg", MPLCONFIGDIR=str(work/"matplotlib"), PYTHONDONTWRITEBYTECODE="1",
               IPYTHONDIR=str(work/"ipython"), JUPYTER_CONFIG_DIR=str(work/"jupyter"),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")
    manager = KernelManager(kernel_name="gci-final", kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels)]),
                            connection_file=str(work/"connection.json"))
    status = []
    client = None
    try:
        manager.start_kernel(cwd=str(ROOT), env=env)
        client = manager.client()
        client.start_channels()
        client.wait_for_ready(timeout=35)
        for key, code in tasks:
            available = shared.guard(wait_seconds=0)
            t = perf_counter()
            mid = client.execute(code, allow_stdin=False, stop_on_error=True)
            while True:
                message = client.get_iopub_msg(timeout=120)
                if message["parent_header"].get("msg_id") != mid:
                    continue
                if message["msg_type"] == "error":
                    error = message["content"]
                    raise RuntimeError(f"Notebook cell {key}: {error['ename']}: {error['evalue']}")
                if message["msg_type"] == "status" and message["content"]["execution_state"] == "idle":
                    break
            shell_deadline = perf_counter() + 10
            while True:
                reply = client.get_shell_msg(timeout=max(.1,shell_deadline-perf_counter()))
                if reply["parent_header"].get("msg_id") == mid:
                    break
                shared.ensure(perf_counter() < shell_deadline, f"Kernel did not confirm {key}.")
            shared.ensure(reply["content"]["status"]=="ok", f"Kernel did not confirm {key}.")
            status.append(dict(cell=key, seconds=perf_counter()-t, available_gib=available))
            print(f"Verified execution {key}: {status[-1]['seconds']:.2f}s",flush=True)
    finally:
        if client is not None:
            client.stop_channels()
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    return status


def clean_replay(data_dir, protected, sources, business_destination=None):
    import pandas as pd

    work_parent = OUTPUT / "final_verification"
    work_parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="kernel-", dir=work_parent) as directory:
        work = Path(directory)
        for folder in ("outputs/models","outputs/metrics","outputs/tables"):
            (work/folder).mkdir(parents=True)
        for name in ("outputs/models/notebook_final_model.joblib","outputs/models/notebook_final_freeze.json",
                     "outputs/metrics/notebook_final_validation_receipt.json"):
            copy2(ROOT/name, work/name)
        tasks = prepare_cells(sources)
        status = execute_kernel(tasks, data_dir, work)
        comparable = {}
        for stem in REPLAY_TABLES:
            name = f"notebook_{stem}.csv"
            golden, actual = (pd.read_csv(path/"outputs/tables"/name) for path in (ROOT,work))
            pd.testing.assert_frame_equal(golden,actual,check_dtype=False,rtol=1e-8,atol=1e-9)
            comparable[name] = len(actual)
        for stem in BUSINESS_TABLES:
            name = f"notebook_{stem}.csv"
            created = work/"outputs/tables"/name
            if business_destination is None:
                original = pd.read_csv(OUTPUT/"tables"/name)
                pd.testing.assert_frame_equal(original,pd.read_csv(created),check_dtype=False,rtol=1e-8,atol=1e-9)
                comparable[name] = len(original)
            else:
                copy2(created,business_destination/"tables"/name)
        if business_destination is not None:
            for suffix in ("png","svg"):
                name = f"notebook_package_profitability.{suffix}"
                copy2(work/"outputs/figures"/name,business_destination/"figures"/name)
        path_hashes(protected,("data/processed/split.json","data/processed/cv_folds.npy"))
        return comparable,status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT/"05. Final Assignment (due Nov 28)/Final Assignment/telecom")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--record-business", action="store_true",
                        help="Publish the generated aggregate business outputs in the private workspace.")
    args = parser.parse_args()
    shared.ensure(not (args.record_business and (ROOT/"submission_manifest.json").exists()),
                  "Use the integrity-only default in the submission archive.")
    shared.guard(wait_seconds=0)
    for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "2"
    directory = args.data_dir.resolve()
    protected, sources, stages = verify_saved_evidence(directory)
    verified = {"development_checkpoints":stages,"protected_sha256":protected,
                "actual_colab_execution":"unverified"}
    if not args.preflight:
        begin = perf_counter()
        matched, cells = clean_replay(directory,protected,sources,OUTPUT if args.record_business else None)
        verified.update(seconds=perf_counter()-begin,matched_tables=matched,cells=cells,
                        historical_searches_reexecuted=False,holdout_use="integrity only")
        shared.write_json(OUTPUT/"final_verification/replay_verification.json",verified)
    print(json.dumps(verified,indent=2),flush=True)


if __name__ == "__main__":
    main()
