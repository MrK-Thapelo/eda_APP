from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE_CSV = Path(r"loan_book_final.csv")
OUTPUT_JS = Path(__file__).with_name("eda_data.js")
TARGET = "default_flag"
ID_COLUMNS = {"applicant_id_hash"}
EXCLUDED_FEATURES = {TARGET, "set"}
HIGH_CARDINALITY_AS_CATEGORICAL = {"branch_code_id"}
RANDOM_SEED = 42


def clean_number(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if math.isfinite(float(value)):
            return round(float(value), 6)
        return None
    return value


def safe_label(value) -> str:
    if pd.isna(value):
        return "Missing"
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m")
    text = str(value)
    return text if text else "Blank"


def percentile(series: pd.Series, q: float):
    clean = series.dropna()
    if clean.empty:
        return None
    return clean_number(clean.quantile(q))


def infer_role(df: pd.DataFrame, column: str) -> str:
    if column in ID_COLUMNS:
        return "id"
    if column in HIGH_CARDINALITY_AS_CATEGORICAL:
        return "categorical"
    if pd.api.types.is_bool_dtype(df[column]):
        return "categorical"
    if pd.api.types.is_numeric_dtype(df[column]):
        return "numeric"
    return "categorical"


def make_bins(series: pd.Series, max_bins: int = 10) -> pd.Series:
    clean = series.dropna()
    if clean.nunique(dropna=True) <= max_bins:
        return series.astype("object").map(safe_label)

    quantiles = np.linspace(0, 1, max_bins + 1)
    edges = np.unique(np.nanquantile(clean, quantiles))
    if len(edges) < 3:
        return series.astype("object").map(safe_label)

    bins = pd.cut(series, bins=edges, include_lowest=True, duplicates="drop")
    return bins.astype("object").map(lambda x: "Missing" if pd.isna(x) else str(x))


def woe_iv(frame: pd.DataFrame, feature: str, role: str) -> tuple[list[dict], float]:
    temp = frame[[feature, TARGET]].copy()
    if role == "numeric":
        temp["_bin"] = make_bins(temp[feature], max_bins=10)
    else:
        counts = temp[feature].map(safe_label).value_counts(dropna=False)
        top = set(counts.head(24).index)
        temp["_bin"] = temp[feature].map(safe_label).map(lambda x: x if x in top else "Other")

    temp["_bin"] = temp["_bin"].fillna("Missing")
    grouped = temp.groupby("_bin", dropna=False)[TARGET].agg(["count", "sum"]).reset_index()
    grouped = grouped.rename(columns={"count": "total", "sum": "bad"})
    grouped["good"] = grouped["total"] - grouped["bad"]

    if role == "numeric":
        order = {label: idx for idx, label in enumerate(temp["_bin"].drop_duplicates())}
        grouped["_order"] = grouped["_bin"].map(order).fillna(9999)
        grouped = grouped.sort_values("_order")
    else:
        grouped = grouped.sort_values(["total", "_bin"], ascending=[False, True])

    total_good = float(grouped["good"].sum())
    total_bad = float(grouped["bad"].sum())
    smoothing = 0.5
    n_bins = max(len(grouped), 1)
    rows = []
    total_iv = 0.0
    for _, row in grouped.iterrows():
        good = float(row["good"])
        bad = float(row["bad"])
        dist_good = (good + smoothing) / (total_good + smoothing * n_bins)
        dist_bad = (bad + smoothing) / (total_bad + smoothing * n_bins)
        woe = math.log(dist_good / dist_bad)
        iv = (dist_good - dist_bad) * woe
        total_iv += iv
        total = int(row["total"])
        rows.append(
            {
                "bin": str(row["_bin"]),
                "total": total,
                "good": int(row["good"]),
                "bad": int(row["bad"]),
                "defaultRate": clean_number(bad / total if total else 0),
                "distGood": clean_number(dist_good),
                "distBad": clean_number(dist_bad),
                "woe": clean_number(woe),
                "iv": clean_number(iv),
            }
        )
    return rows, clean_number(total_iv)


def numeric_distribution(series: pd.Series, target: pd.Series) -> list[dict]:
    clean = series.dropna()
    if clean.empty:
        return []
    edges = np.unique(np.nanquantile(clean, np.linspace(0, 1, 21)))
    if len(edges) < 3:
        edges = np.linspace(clean.min(), clean.max(), min(clean.nunique() + 1, 12))
    labels = pd.cut(series, bins=edges, include_lowest=True, duplicates="drop")
    temp = pd.DataFrame({"bin": labels.astype("object"), "target": target})
    temp["bin"] = temp["bin"].map(lambda x: "Missing" if pd.isna(x) else str(x))
    grouped = temp.groupby("bin", dropna=False)["target"].agg(["count", "sum"]).reset_index()
    grouped["good"] = grouped["count"] - grouped["sum"]
    rows = []
    for _, row in grouped.iterrows():
        total = int(row["count"])
        bad = int(row["sum"])
        rows.append(
            {
                "bin": str(row["bin"]),
                "total": total,
                "good": int(row["good"]),
                "bad": bad,
                "defaultRate": clean_number(bad / total if total else 0),
            }
        )
    return rows


def categorical_distribution(series: pd.Series, target: pd.Series) -> list[dict]:
    temp = pd.DataFrame({"value": series.map(safe_label), "target": target})
    counts = temp["value"].value_counts(dropna=False)
    top = set(counts.head(24).index)
    temp["value"] = temp["value"].map(lambda x: x if x in top else "Other")
    grouped = temp.groupby("value", dropna=False)["target"].agg(["count", "sum"]).reset_index()
    grouped["good"] = grouped["count"] - grouped["sum"]
    grouped = grouped.sort_values(["count", "value"], ascending=[False, True])
    rows = []
    for _, row in grouped.iterrows():
        total = int(row["count"])
        bad = int(row["sum"])
        rows.append(
            {
                "bin": str(row["value"]),
                "total": total,
                "good": int(row["good"]),
                "bad": bad,
                "defaultRate": clean_number(bad / total if total else 0),
            }
        )
    return rows


def feature_quality(df: pd.DataFrame, column: str, role: str) -> dict:
    series = df[column]
    missing = int(series.isna().sum())
    result = {
        "feature": column,
        "role": role,
        "missing": missing,
        "missingPct": clean_number(missing / len(df)),
        "unique": int(series.nunique(dropna=True)),
        "sampleValues": [safe_label(v) for v in series.dropna().head(5).tolist()],
    }
    if role == "numeric":
        clean = pd.to_numeric(series, errors="coerce")
        q1 = clean.quantile(0.25)
        q3 = clean.quantile(0.75)
        iqr = q3 - q1
        outliers = int(((clean < q1 - 1.5 * iqr) | (clean > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        result.update(
            {
                "mean": clean_number(clean.mean()),
                "std": clean_number(clean.std()),
                "min": clean_number(clean.min()),
                "p25": percentile(clean, 0.25),
                "median": percentile(clean, 0.5),
                "p75": percentile(clean, 0.75),
                "max": clean_number(clean.max()),
                "outliers": outliers,
                "outlierPct": clean_number(outliers / len(df)),
            }
        )
    return result


def make_sample(df: pd.DataFrame, features: list[str], n: int = 12000) -> list[dict]:
    pieces = []
    for _, group in df.groupby(TARGET):
        take = min(len(group), max(1000, int(n * len(group) / len(df))))
        pieces.append(group.sample(take, random_state=RANDOM_SEED))
    sample = pd.concat(pieces).sample(frac=1, random_state=RANDOM_SEED)
    keep = features + [TARGET, "set"]
    sample = sample[keep].copy()
    for col in sample.columns:
        if pd.api.types.is_datetime64_any_dtype(sample[col]):
            sample[col] = sample[col].dt.strftime("%Y-%m-%d")
    return json.loads(sample.where(pd.notna(sample), None).to_json(orient="records"))


def build_segment(df: pd.DataFrame, feature_columns: list[str], roles: dict[str, str]) -> dict:
    quality = {column: feature_quality(df, column, roles[column]) for column in feature_columns}
    features = {}
    for column in feature_columns:
        role = roles[column]
        distribution = (
            numeric_distribution(df[column], df[TARGET])
            if role == "numeric"
            else categorical_distribution(df[column], df[TARGET])
        )
        woe_rows, iv = woe_iv(df, column, role)
        features[column] = {
            "name": column,
            "role": role,
            "quality": quality[column],
            "distribution": distribution,
            "woe": woe_rows,
            "iv": iv,
        }

    numeric_columns = [c for c, role in roles.items() if role == "numeric"]
    corr_source = df[numeric_columns + [TARGET]].corr(numeric_only=True).fillna(0)
    correlation = {
        "columns": corr_source.columns.tolist(),
        "matrix": [[clean_number(v) for v in row] for row in corr_source.to_numpy()],
    }

    iv_leaderboard = sorted(
        [{"feature": col, "role": roles[col], "iv": features[col]["iv"]} for col in feature_columns],
        key=lambda x: x["iv"] if x["iv"] is not None else -1,
        reverse=True,
    )
    return {
        "rows": int(len(df)),
        "defaults": int(df[TARGET].sum()),
        "nonDefaults": int((df[TARGET] == 0).sum()),
        "defaultRate": clean_number(df[TARGET].mean()),
        "features": features,
        "qualityRows": list(quality.values()),
        "ivLeaderboard": iv_leaderboard,
        "correlation": correlation,
    }


def main() -> None:
    df = pd.read_csv(SOURCE_CSV, sep=";", decimal=",")
    df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce")
    df["application_month"] = df["application_date"].dt.to_period("M").astype(str)

    feature_columns = [
        c
        for c in df.columns
        if c not in EXCLUDED_FEATURES and c not in ID_COLUMNS and c not in {"application_date", "application_month"}
    ]
    feature_columns.append("application_month")

    roles = {column: infer_role(df, column) for column in feature_columns}

    segments = {"all": build_segment(df, feature_columns, roles)}
    for name in sorted(df["set"].dropna().unique()):
        segments[str(name)] = build_segment(df[df["set"] == name], feature_columns, roles)

    overview = {
        "source": str(SOURCE_CSV),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "target": TARGET,
        "badLabel": "default_flag = 1",
        "goodLabel": "default_flag = 0",
        "defaults": int(df[TARGET].sum()),
        "nonDefaults": int((df[TARGET] == 0).sum()),
        "defaultRate": clean_number(df[TARGET].mean()),
        "setBreakdown": [
            {
                "set": str(name),
                "rows": int(group.shape[0]),
                "defaultRate": clean_number(group[TARGET].mean()),
            }
            for name, group in df.groupby("set", dropna=False)
        ],
    }

    app_data = {
        "overview": overview,
        "segments": segments,
        "roles": roles,
        "featureOrder": feature_columns,
        "sampleRows": make_sample(df, feature_columns, n=12000),
    }

    OUTPUT_JS.write_text(
        "window.LOAN_EDA_DATA = "
        + json.dumps(app_data, ensure_ascii=False, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUTPUT_JS} with {len(app_data['sampleRows']):,} sampled rows")


if __name__ == "__main__":
    main()
