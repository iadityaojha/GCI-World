"""Audit source structure and create a local, immutable development boundary."""
import hashlib
import json
from pathlib import Path
import re

from docx import Document
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import yaml

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / "data/processed"
CONFIG = ROOT / "configs/project.yaml"
SENSITIVE = set("""crclscod asl_flag prizm_social_one area truck rv ownrent lor
dwlltype marital adults infobase income numbcars HHstatin dwllsize forgntvl ethnic
kid0_2 kid3_5 kid6_10 kid11_15 kid16_17 creditcd uniqsubs actvsubs""".split())
UNDOCUMENTED = {"recv_sms_Mean", "iwylis_vce_Mean"}
NONNEGATIVE = set("""months eqpdays mou_Mean attempt_Mean drop_blk_Mean
drop_vce_Mean blck_vce_Mean plcd_vce_Mean custcare_Mean avg3mou avg6mou""".split())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_join(client: pd.DataFrame, record: pd.DataFrame, key: str):
    """Reject incomplete or ambiguous match populations."""
    for frame in (client, record):
        if frame[key].isna().any() or not frame[key].is_unique:
            raise ValueError("Customer key must be present and unique in both sources")
    if (set(client.columns) & set(record.columns)) != {key}:
        raise ValueError("Unexpected overlapping columns")
    if len(client) != len(record) or not client[key].isin(record[key]).all():
        raise ValueError("Sources have unmatched customer keys")
    return record.merge(client, on=key, validate="one_to_one", sort=False)


def split_rows(y: pd.Series, seed: int, test_size: float = .20):
    """Return sorted positional memberships for repeatable source-row manifests."""
    dev, final = train_test_split(np.arange(len(y)), test_size=test_size, random_state=seed, stratify=y)
    return np.sort(dev), np.sort(final)


def build_audit():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    key, target = (cfg["schema"][field] for field in ("customer_id", "target"))
    paths = {name: ROOT / value for name, value in cfg["datasets"].items()}
    hashes = {name: sha256(path) for name, path in paths.items()}
    client, record = (pd.read_csv(paths[name]) for name in ("client", "record"))
    data = validate_join(client, record, key)
    if data[target].isna().any() or set(data[target].unique()) != {0, 1}:
        raise ValueError("Expected both documented binary labels with no missing labels")
    names = [c for c in data if re.search(r"date|timestamp|snapshot", c, re.I)]
    if names:
        raise ValueError("Verify timestamp semantics before choosing split")
    test_size = cfg["validation"]["final_holdout_fraction"]
    dev, holdout = split_rows(data[target], cfg["random_seed"], test_size)
    manifest = LOCAL / "split.json"
    definition = {"source_sha256": hashes, "seed": cfg["random_seed"], "test_size": test_size,
                  "development_positions": dev.tolist(), "holdout_positions": holdout.tolist()}
    if manifest.exists() and json.loads(manifest.read_text()) != definition:
        raise ValueError("Existing holdout manifest differs")
    if not manifest.exists():
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(definition), encoding="utf-8")
        temporary.replace(manifest)

    development = data.iloc[dev].drop(columns=key)
    dictionary_path = next(paths["client"].parent.parent.glob("*Dataset Overview.docx"))
    descriptions = {row.cells[0].text: row.cells[1].text
                    for table in Document(dictionary_path).tables for row in table.rows[1:]}
    audit = []
    for col in data:
        series = development[col] if col != key else data[key]
        numeric = pd.api.types.is_numeric_dtype(series)
        counts = series.value_counts(dropna=False)
        invalid = int(series.lt(0).sum()) if col in NONNEGATIVE else None
        role = "target" if col == target else "key" if col == key else "predictor candidate"
        exclude = col in SENSITIVE | UNDOCUMENTED | {key, target} or len(counts) <= 1
        reason = ("target or identifier" if col in {key, target} else "sensitive or proxy"
                  if col in SENSITIVE else "undocumented" if col in UNDOCUMENTED
                  else "constant" if len(counts) <= 1 else "documented historical or snapshot measure")
        auc = None
        if col not in {key, target} and numeric:
            mask = series.notna() & np.isfinite(series)
            if mask.any() and development.loc[mask, target].nunique() == 2:
                value = roc_auc_score(development.loc[mask, target], series[mask])
                auc = round(max(value, 1 - value), 5)
        audit.append(dict(feature=col, dtype=str(series.dtype), missing_pct=100 * series.isna().mean(),
                          definition=descriptions.get(col, "Not documented"), role=role,
                          distinct_nonmissing=series.nunique(), modal_pct=100 * counts.iloc[0] / len(series),
                          near_constant=counts.iloc[0] / len(series) >= .99,
                          high_cardinality=not numeric and series.nunique() > 50,
                          infinite=int(np.isinf(series).sum()) if numeric else 0,
                          negative_where_nonnegative_expected=invalid, direction_free_auc=auc,
                          sensitive_or_proxy=col in SENSITIVE,
                          leakage_risk=("exclude" if exclude else "timing unverified; see leakage review"),
                          treatment="exclude" if exclude else "candidate", justification=reason))
    evidence = pd.DataFrame(audit)
    eligible = evidence.query("treatment == 'candidate'").feature.tolist()
    suspicious = evidence.loc[evidence.feature.isin(eligible) & evidence.direction_free_auc.ge(.80)]
    if len(suspicious):
        raise ValueError("Strong univariate target signal requires leakage review")
    finite = development.select_dtypes("number").drop(columns=target).replace([np.inf, -np.inf], np.nan)
    corr = finite.corr()
    a, b = np.where(np.triu(corr.abs().to_numpy() >= .98, k=1))
    redundancy = [[corr.index[i], corr.columns[j], round(float(corr.iloc[i,j]), 6)] for i,j in zip(a,b)]
    summary = {"client_shape": client.shape, "record_shape": record.shape, "joined_shape": data.shape,
               "duplicate_rows": [int(frame.duplicated().sum()) for frame in (client, record)],
               "matched": len(data), "unmatched": [len(client)-len(data), len(record)-len(data)],
               "target": record[target].value_counts().sort_index().to_dict(),
               "development": len(dev), "holdout_size": len(holdout),
               "development_target": development[target].value_counts().sort_index().to_dict(),
               "redundancy_abs_pearson_ge_098": redundancy,
               "feature_duplicate_rows_development": int(development.drop(columns=target).duplicated().sum())}
    if summary["feature_duplicate_rows_development"]:
        raise ValueError("Review duplicate feature vectors before development")
    for col in NONNEGATIVE.intersection(development.columns):
        development[col] = development[col].where(development[col].ge(0))
    development.reset_index(drop=True).to_pickle(LOCAL / "development.pkl")
    evidence.to_csv(ROOT / "outputs/tables/feature_audit.csv", index=False)
    (ROOT / "outputs/metrics/data_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    build_audit()
