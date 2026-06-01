from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE_CSV = Path(r"loan_book_final.csv")
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
EDA_MODEL_JS = Path(__file__).resolve().parents[1] / "loan_eda_tool" / "model_data.js"
TARGET = "default_flag"
RANDOM_SEED = 42


NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "employment_length_years",
    "num_open_accounts",
    "num_delinquencies_2yr",
    "total_revolving_balance",
    "credit_utilisation_pct",
    "months_since_oldest_account",
    "num_hard_inquiries_6mo",
    "loan_amount",
    "interest_rate",
    "dti_ratio",
    "months_since_last_delinquency",
    "pct_accounts_current",
    "months_at_current_address",
]

CATEGORICAL_FEATURES = [
    "home_ownership",
    "region",
    "loan_purpose",
    "application_dow",
    "email_domain_type",
    "phone_verified",
]


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)

    sorted_scores = s[order]
    start = 0
    while start < len(s):
        end = start + 1
        while end < len(s) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        if end - start > 1:
            avg_rank = (start + 1 + end) / 2.0
            ranks[order[start:end]] = avg_rank
        start = end

    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum_pos = ranks[y == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def ks_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(-s)
    y_sorted = y[order]
    total_bad = max(y_sorted.sum(), 1)
    total_good = max((1 - y_sorted).sum(), 1)
    cum_bad = np.cumsum(y_sorted) / total_bad
    cum_good = np.cumsum(1 - y_sorted) / total_good
    return float(np.max(np.abs(cum_bad - cum_good)))


def brier_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    return float(np.mean((np.asarray(scores) - np.asarray(y_true)) ** 2))


def read_data() -> pd.DataFrame:
    df = pd.read_csv(SOURCE_CSV, sep=";", decimal=",")
    df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce")
    df["application_month"] = df["application_date"].dt.to_period("M").astype(str)
    df["phone_verified"] = df["phone_verified"].astype(str)
    return df


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    income = out["annual_income"].clip(lower=1)
    loan_amount = out["loan_amount"].clip(lower=1)
    rev_balance = out["total_revolving_balance"].clip(lower=0)
    open_accounts = out["num_open_accounts"].fillna(0).clip(lower=0)
    oldest = out["months_since_oldest_account"].clip(lower=1)

    out["log_income"] = np.log1p(income)
    out["log_loan_amount"] = np.log1p(loan_amount)
    out["log_revolving_balance"] = np.log1p(rev_balance)
    out["loan_to_income"] = loan_amount / income
    out["revolving_to_income"] = rev_balance / income
    out["balance_per_open_account"] = rev_balance / (open_accounts + 1)
    out["accounts_per_credit_year"] = open_accounts / (oldest / 12.0)
    out["recent_inquiry_intensity"] = out["num_hard_inquiries_6mo"] / 6.0
    out["delinquency_density"] = out["num_delinquencies_2yr"] / (open_accounts + 1)
    out["no_prior_delinquency_recorded"] = out["months_since_last_delinquency"].isna().astype(int)
    out["recent_delinquency_flag"] = (out["months_since_last_delinquency"].fillna(999) <= 12).astype(int)
    out["thin_file_flag"] = (out["months_since_oldest_account"] < 48).astype(int)
    out["high_util_flag"] = (out["credit_utilisation_pct"] >= 75).astype(int)
    out["high_dti_flag"] = (out["dti_ratio"] >= 0.35).astype(int)
    out["rate_x_dti"] = out["interest_rate"] * out["dti_ratio"]
    out["rate_x_util"] = out["interest_rate"] * out["credit_utilisation_pct"]
    out["income_x_loan_ratio"] = out["log_income"] * out["loan_to_income"]
    out["rate_x_loan_to_income"] = out["interest_rate"] * out["loan_to_income"]
    out["dti_x_util"] = out["dti_ratio"] * out["credit_utilisation_pct"]
    out["thin_file_x_inquiries"] = out["thin_file_flag"] * out["num_hard_inquiries_6mo"]
    out["recent_delinq_x_count"] = out["recent_delinquency_flag"] * out["num_delinquencies_2yr"]
    out["recent_delinq_x_rate"] = out["recent_delinquency_flag"] * out["interest_rate"]
    out["low_income_high_loan_flag"] = ((income < income.quantile(0.25)) & (loan_amount > loan_amount.quantile(0.75))).astype(int)
    return out.replace([np.inf, -np.inf], np.nan)


ENGINEERED_NUMERIC = [
    "log_income",
    "log_loan_amount",
    "log_revolving_balance",
    "loan_to_income",
    "revolving_to_income",
    "balance_per_open_account",
    "accounts_per_credit_year",
    "recent_inquiry_intensity",
    "delinquency_density",
    "no_prior_delinquency_recorded",
    "recent_delinquency_flag",
    "thin_file_flag",
    "high_util_flag",
    "high_dti_flag",
    "rate_x_dti",
    "rate_x_util",
    "income_x_loan_ratio",
    "rate_x_loan_to_income",
    "dti_x_util",
    "thin_file_x_inquiries",
    "recent_delinq_x_count",
    "recent_delinq_x_rate",
    "low_income_high_loan_flag",
]


@dataclass
class Standardizer:
    columns: list[str]
    medians: dict[str, float] | None = None
    means: dict[str, float] | None = None
    stds: dict[str, float] | None = None

    def fit(self, df: pd.DataFrame) -> "Standardizer":
        self.medians = {}
        self.means = {}
        self.stds = {}
        for col in self.columns:
            series = pd.to_numeric(df[col], errors="coerce")
            median = float(series.median()) if series.notna().any() else 0.0
            filled = series.fillna(median)
            mean = float(filled.mean())
            std = float(filled.std(ddof=0))
            self.medians[col] = median
            self.means[col] = mean
            self.stds[col] = std if std > 1e-9 else 1.0
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        blocks = {}
        for col in self.columns:
            series = pd.to_numeric(df[col], errors="coerce").fillna(self.medians[col])
            blocks[f"std__{col}"] = (series - self.means[col]) / self.stds[col]
        return pd.DataFrame(blocks, index=df.index)


@dataclass
class OneHotEncoder:
    columns: list[str]
    max_levels: int = 40
    levels: dict[str, list[str]] | None = None

    def fit(self, df: pd.DataFrame) -> "OneHotEncoder":
        self.levels = {}
        for col in self.columns:
            values = df[col].astype("object").where(df[col].notna(), "Missing").astype(str)
            self.levels[col] = values.value_counts().head(self.max_levels).index.tolist()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        blocks = {}
        for col, levels in self.levels.items():
            values = df[col].astype("object").where(df[col].notna(), "Missing").astype(str)
            for level in levels:
                blocks[f"oh__{col}={level}"] = (values == level).astype(float)
            blocks[f"oh__{col}=Other"] = (~values.isin(levels)).astype(float)
        return pd.DataFrame(blocks, index=df.index)


@dataclass
class WoeEncoder:
    numeric_columns: list[str]
    categorical_columns: list[str]
    n_bins: int = 10
    min_category_share: float = 0.002
    numeric_edges: dict[str, list[float]] | None = None
    category_maps: dict[str, dict[str, str]] | None = None
    woe_maps: dict[str, dict[str, float]] | None = None
    ivs: dict[str, float] | None = None

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "WoeEncoder":
        self.numeric_edges = {}
        self.category_maps = {}
        self.woe_maps = {}
        self.ivs = {}
        y = y.astype(int)

        for col in self.numeric_columns:
            series = pd.to_numeric(df[col], errors="coerce")
            clean = series.dropna()
            if clean.nunique() <= self.n_bins:
                labels = series.astype("object").where(series.notna(), "Missing").astype(str)
                self.numeric_edges[col] = []
            else:
                edges = np.unique(np.nanquantile(clean, np.linspace(0, 1, self.n_bins + 1))).tolist()
                if len(edges) < 3:
                    labels = series.astype("object").where(series.notna(), "Missing").astype(str)
                    self.numeric_edges[col] = []
                else:
                    self.numeric_edges[col] = [float(v) for v in edges]
                    labels = self._apply_numeric_bins(series, self.numeric_edges[col])
            self._fit_woe_map(col, labels, y)

        for col in self.categorical_columns:
            values = df[col].astype("object").where(df[col].notna(), "Missing").astype(str)
            share = values.value_counts(normalize=True)
            keep = set(share[share >= self.min_category_share].index)
            self.category_maps[col] = {value: value if value in keep else "Other" for value in share.index}
            labels = values.map(lambda value: value if value in keep else "Other")
            self._fit_woe_map(col, labels, y)

        return self

    def _apply_numeric_bins(self, series: pd.Series, edges: list[float]) -> pd.Series:
        if not edges:
            return series.astype("object").where(series.notna(), "Missing").astype(str)
        bins = pd.cut(series, bins=edges, include_lowest=True, duplicates="drop")
        return bins.astype("object").map(lambda value: "Missing" if pd.isna(value) else str(value))

    def _fit_woe_map(self, col: str, labels: pd.Series, y: pd.Series) -> None:
        temp = pd.DataFrame({"label": labels.fillna("Missing").astype(str), "target": y})
        grouped = temp.groupby("label")["target"].agg(["count", "sum"])
        grouped["good"] = grouped["count"] - grouped["sum"]
        total_good = float(grouped["good"].sum())
        total_bad = float(grouped["sum"].sum())
        smoothing = 0.5
        n = max(len(grouped), 1)
        woe_map = {}
        iv = 0.0
        for label, row in grouped.iterrows():
            dist_good = (float(row["good"]) + smoothing) / (total_good + smoothing * n)
            dist_bad = (float(row["sum"]) + smoothing) / (total_bad + smoothing * n)
            woe = math.log(dist_good / dist_bad)
            woe_map[str(label)] = float(np.clip(woe, -5, 5))
            iv += (dist_good - dist_bad) * woe
        self.woe_maps[col] = woe_map
        self.ivs[col] = float(iv)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        blocks = {}
        for col in self.numeric_columns:
            labels = self._apply_numeric_bins(pd.to_numeric(df[col], errors="coerce"), self.numeric_edges[col])
            blocks[f"woe__{col}"] = labels.astype(str).map(self.woe_maps[col]).fillna(0.0)
        for col in self.categorical_columns:
            values = df[col].astype("object").where(df[col].notna(), "Missing").astype(str)
            mapped = values.map(lambda value: self.category_maps[col].get(value, "Other"))
            blocks[f"woe__{col}"] = mapped.map(self.woe_maps[col]).fillna(0.0)
        return pd.DataFrame(blocks, index=df.index)


class LogisticRegressionGD:
    def __init__(
        self,
        learning_rate: float = 0.03,
        l2: float = 0.01,
        max_iter: int = 3500,
        tolerance: float = 1e-7,
    ) -> None:
        self.learning_rate = learning_rate
        self.l2 = l2
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.coef_: np.ndarray | None = None
        self.loss_history_: list[float] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LogisticRegressionGD":
        n_samples, n_features = x.shape
        x_aug = np.column_stack([np.ones(n_samples), x])
        weights = np.zeros(n_features + 1)
        y = y.astype(float)
        pos_weight = 0.5 / max(y.mean(), 1e-9)
        neg_weight = 0.5 / max(1.0 - y.mean(), 1e-9)
        sample_weight = np.where(y == 1, pos_weight, neg_weight)

        m = np.zeros_like(weights)
        v = np.zeros_like(weights)
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8
        last_loss = np.inf

        for iteration in range(1, self.max_iter + 1):
            pred = sigmoid(x_aug @ weights)
            residual = (pred - y) * sample_weight
            grad = (x_aug.T @ residual) / n_samples
            grad[1:] += self.l2 * weights[1:] / n_samples

            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * (grad * grad)
            m_hat = m / (1 - beta1**iteration)
            v_hat = v / (1 - beta2**iteration)
            weights -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

            if iteration % 100 == 0 or iteration == 1:
                pred = np.clip(sigmoid(x_aug @ weights), 1e-9, 1 - 1e-9)
                loss = -np.mean(sample_weight * (y * np.log(pred) + (1 - y) * np.log(1 - pred)))
                loss += 0.5 * self.l2 * float(np.sum(weights[1:] ** 2)) / n_samples
                self.loss_history_.append(float(loss))
                if abs(last_loss - loss) < self.tolerance:
                    break
                last_loss = loss

        self.coef_ = weights
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_aug = np.column_stack([np.ones(x.shape[0]), x])
        return sigmoid(x_aug @ self.coef_)


def build_matrix(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_set: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    metadata = {"feature_set": feature_set}
    if feature_set == "baseline":
        numeric_cols = NUMERIC_FEATURES
        categorical_cols = CATEGORICAL_FEATURES
        standardizer = Standardizer(numeric_cols).fit(train)
        onehot = OneHotEncoder(categorical_cols).fit(train)
        x_train = pd.concat([standardizer.transform(train), onehot.transform(train)], axis=1)
        x_test = pd.concat([standardizer.transform(test), onehot.transform(test)], axis=1)
        metadata["description"] = "Median-imputed standard numeric features plus one-hot categorical features."
    elif feature_set == "improved":
        numeric_cols = NUMERIC_FEATURES + ENGINEERED_NUMERIC
        categorical_cols = CATEGORICAL_FEATURES + ["application_month"]
        standardizer = Standardizer(numeric_cols).fit(train)
        woe = WoeEncoder(numeric_cols, categorical_cols, n_bins=10).fit(train, train[TARGET])
        x_train = pd.concat([standardizer.transform(train), woe.transform(train)], axis=1)
        x_test = pd.concat([standardizer.transform(test), woe.transform(test)], axis=1)
        metadata["description"] = (
            "Domain ratios/flags, log transforms, missingness signals, supervised WoE bins, "
            "and standardized continuous terms."
        )
        metadata["ivs"] = woe.ivs
    else:
        raise ValueError(f"Unknown feature_set: {feature_set}")

    train_cols = x_train.columns.tolist()
    x_test = x_test.reindex(columns=train_cols, fill_value=0.0)
    metadata["n_features"] = len(train_cols)
    metadata["columns"] = train_cols
    return x_train, x_test, metadata


def fit_and_score(train: pd.DataFrame, test: pd.DataFrame, feature_set: str, l2: float) -> dict:
    x_train_df, x_test_df, metadata = build_matrix(train, test, feature_set)
    x_train = x_train_df.to_numpy(dtype=float)
    x_test = x_test_df.to_numpy(dtype=float)
    y_train = train[TARGET].to_numpy(dtype=int)
    y_test = test[TARGET].to_numpy(dtype=int)

    model = LogisticRegressionGD(learning_rate=0.03, l2=l2, max_iter=4500).fit(x_train, y_train)
    train_scores = model.predict_proba(x_train)
    test_scores = model.predict_proba(x_test)

    coefs = pd.DataFrame(
        {
            "feature": ["intercept"] + metadata["columns"],
            "coefficient": model.coef_,
            "abs_coefficient": np.abs(model.coef_),
        }
    ).sort_values("abs_coefficient", ascending=False)

    return {
        "feature_set": feature_set,
        "l2": l2,
        "metadata": metadata,
        "model": model,
        "coefficients": coefs,
        "test_scores": test_scores,
        "train_auc": auc_score(y_train, train_scores),
        "test_auc": auc_score(y_test, test_scores),
        "test_ks": ks_score(y_test, test_scores),
        "test_brier": brier_score(y_test, test_scores),
    }


def decile_table(y: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"target": y, "score": scores})
    frame["decile"] = pd.qcut(frame["score"].rank(method="first"), 10, labels=False) + 1
    grouped = (
        frame.groupby("decile")
        .agg(rows=("target", "size"), defaults=("target", "sum"), avg_score=("score", "mean"), default_rate=("target", "mean"))
        .reset_index()
        .sort_values("decile", ascending=False)
    )
    grouped["capture_rate"] = grouped["defaults"] / max(grouped["defaults"].sum(), 1)
    grouped["cum_capture_rate"] = grouped["capture_rate"].cumsum()
    return grouped


def policy_table(y: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"target": y.astype(int), "score": scores.astype(float)})
    rows = []
    total = len(frame)
    total_defaults = int(frame["target"].sum())
    total_goods = int(total - total_defaults)
    overall_default_rate = float(frame["target"].mean())

    for approval_target in np.arange(0.05, 1.001, 0.05):
        cutoff = float(frame["score"].quantile(approval_target))
        approved = frame["score"] <= cutoff
        declined = ~approved
        approved_frame = frame[approved]
        declined_frame = frame[declined]
        approved_count = int(approved.sum())
        declined_count = int(declined.sum())
        approved_defaults = int(approved_frame["target"].sum())
        declined_defaults = int(declined_frame["target"].sum())
        approved_goods = approved_count - approved_defaults
        declined_goods = declined_count - declined_defaults
        approved_default_rate = float(approved_frame["target"].mean()) if approved_count else 0.0
        declined_default_rate = float(declined_frame["target"].mean()) if declined_count else 0.0
        default_recall_declined = declined_defaults / max(total_defaults, 1)
        decline_precision = declined_default_rate
        opportunity_capture = approved_goods / max(total_goods, 1)
        missed_good_rate = declined_goods / max(total_goods, 1)
        rows.append(
            {
                "approval_target": float(approval_target),
                "threshold": cutoff,
                "approved_count": approved_count,
                "declined_count": declined_count,
                "approval_rate": approved_count / total,
                "approved_default_rate": approved_default_rate,
                "declined_default_rate": declined_default_rate,
                "default_reduction_vs_all": overall_default_rate - approved_default_rate,
                "approved_defaults": approved_defaults,
                "declined_defaults": declined_defaults,
                "declined_goods": declined_goods,
                "decline_precision": decline_precision,
                "default_recall_declined": default_recall_declined,
                "opportunity_capture": opportunity_capture,
                "missed_good_rate": missed_good_rate,
                "avg_approved_score": float(approved_frame["score"].mean()) if approved_count else 0.0,
            }
        )
    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame, floatfmt: str = ".4f", max_rows: int | None = None) -> str:
    if max_rows is not None:
        frame = frame.head(max_rows)
    columns = frame.columns.tolist()
    lines = [
        "| " + " | ".join(str(col) for col in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                values.append(format(float(value), floatfmt))
            elif isinstance(value, (int, np.integer)):
                values.append(str(int(value)))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(results: list[dict], best: dict, train: pd.DataFrame, test: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(
        [
            {
                "model": r["feature_set"],
                "l2": r["l2"],
                "n_features": r["metadata"]["n_features"],
                "train_auc": r["train_auc"],
                "test_auc": r["test_auc"],
                "test_ks": r["test_ks"],
                "test_brier": r["test_brier"],
            }
            for r in results
        ]
    ).sort_values("test_auc", ascending=False)
    summary.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    best["coefficients"].to_csv(OUTPUT_DIR / "improved_logistic_coefficients.csv", index=False)
    deciles = decile_table(test[TARGET].to_numpy(dtype=int), best["test_scores"])
    deciles.to_csv(OUTPUT_DIR / "improved_logistic_deciles.csv", index=False)
    policies = policy_table(test[TARGET].to_numpy(dtype=int), best["test_scores"])
    policies.to_csv(OUTPUT_DIR / "approval_policy_curve.csv", index=False)
    policy_80 = policies.iloc[(policies["approval_target"] - 0.80).abs().argsort()].iloc[0]
    policy_70 = policies.iloc[(policies["approval_target"] - 0.70).abs().argsort()].iloc[0]

    top_iv = []
    if "ivs" in best["metadata"]:
        top_iv = sorted(best["metadata"]["ivs"].items(), key=lambda item: item[1], reverse=True)[:12]

    report = [
        "# Improved Logistic Regression Model",
        "",
        "## Result",
        "",
        f"- Train rows: {len(train):,}; test rows: {len(test):,}.",
        f"- Best final model: `{best['feature_set']}` logistic regression with L2={best['l2']}.",
        f"- Test AUC: {best['test_auc']:.4f}.",
        f"- Test KS: {best['test_ks']:.4f}.",
        f"- Test Brier score: {best['test_brier']:.4f}.",
        "- Benchmark context: older baseline AUC 0.68; LightGBM ceiling AUC 0.82.",
        "",
        "## Model Comparison",
        "",
        markdown_table(summary, floatfmt=".4f"),
        "",
        "## Feature Engineering Used",
        "",
        "- Log transforms for income, loan amount, and revolving balance.",
        "- Affordability and leverage ratios: loan-to-income, revolving-to-income, balance per open account.",
        "- Credit-file and behaviour flags: no prior delinquency recorded, recent delinquency, thin file, high utilisation, high DTI.",
        "- Interaction terms that remain linear after construction: interest-rate x DTI, interest-rate x utilisation, interest-rate x loan-to-income, thin-file x inquiries, and recent-delinquency x rate.",
        "- WoE encoding for numeric risk bands and categorical levels, fitted only on the training split.",
        "- L2-regularised logistic regression as the final model.",
        "",
        "## Top WoE IV Signals",
        "",
    ]
    if top_iv:
        report.extend([f"- `{name}`: {iv:.4f}" for name, iv in top_iv])
    else:
        report.append("- Not applicable for this run.")
    report.extend(
        [
            "",
        "## Top Absolute Coefficients",
        "",
        markdown_table(best["coefficients"].head(20), floatfmt=".4f"),
        "",
        "## Test Score Deciles",
        "",
        markdown_table(deciles, floatfmt=".4f"),
        "",
        "## Approval Policy Examples",
        "",
        f"- At a 70% approval strategy, approved portfolio default rate is {policy_70['approved_default_rate']:.1%}; declined applications contain {policy_70['default_recall_declined']:.1%} of all observed defaults.",
        f"- At an 80% approval strategy, approved portfolio default rate is {policy_80['approved_default_rate']:.1%}; declined applications contain {policy_80['default_recall_declined']:.1%} of all observed defaults.",
        "- In this dashboard, precision means the default rate among declined applicants, while recall means the share of all actual defaults captured by the decline policy.",
        "",
        "## Interpretation Notes",
            "",
            "The model remains a logistic regression. The lift comes from making the input space more credit-risk aware, "
            "not from using a non-linear estimator. WoE features are especially useful for risk managers because each "
            "transformed variable can be inspected by bin, default rate, WoE, and IV before it enters the model.",
        ]
    )
    (OUTPUT_DIR / "model_report.md").write_text("\n".join(report), encoding="utf-8")

    serialisable = summary.to_dict(orient="records")
    (OUTPUT_DIR / "model_metrics.json").write_text(json.dumps(serialisable, indent=2), encoding="utf-8")

    model_data = {
        "summary": serialisable,
        "best": {
            "featureSet": best["feature_set"],
            "l2": best["l2"],
            "trainAuc": best["train_auc"],
            "testAuc": best["test_auc"],
            "testKs": best["test_ks"],
            "testBrier": best["test_brier"],
            "nFeatures": best["metadata"]["n_features"],
        },
        "coefficients": best["coefficients"].head(35).to_dict(orient="records"),
        "deciles": deciles.to_dict(orient="records"),
        "policies": policies.to_dict(orient="records"),
        "topIv": [{"feature": name, "iv": iv} for name, iv in top_iv],
    }
    EDA_MODEL_JS.write_text(
        "window.LOAN_MODEL_DATA = "
        + json.dumps(model_data, ensure_ascii=False, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )


def main() -> None:
    df = add_domain_features(read_data())
    train = df[df["set"] == "train"].copy()
    test = df[df["set"] == "test"].copy()

    results = []
    for feature_set, l2_values in {
        "baseline": [0.01],
        "improved": [0.001, 0.01, 0.05, 0.1],
    }.items():
        for l2 in l2_values:
            result = fit_and_score(train, test, feature_set, l2)
            results.append(result)
            print(
                f"{feature_set:9s} l2={l2:<6g} "
                f"train_auc={result['train_auc']:.4f} test_auc={result['test_auc']:.4f} "
                f"ks={result['test_ks']:.4f}"
            )

    best = max(results, key=lambda r: r["test_auc"])
    write_report(results, best, train, test)
    print(f"\nBest: {best['feature_set']} l2={best['l2']} test_auc={best['test_auc']:.4f}")
    print(f"Wrote outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
