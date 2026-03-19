from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent / "model_results"
OUTCOMES = ["depression_phq5", "depression_phq10"]
MODELS = [
    "penalized_logistic",
    "decision_tree",
    "random_forest",
    "xgboost",
    "catboost",
]
FEATURES = [
    "sex",
    "age",
    "O_chew_d",
    "town_t",
    "educ_3cat",
    "ho_incm_3cat",
    "spouse_cohab",
    "BM8",
    "denture_use",
    "O_TC_cat",
    "O_pain",
    "MO4_00",
    "BM14",
    "OR1",
    "bmi_4cat",
    "htn_yes",
    "dm_yes",
    "DI2_dg",
    "LQ4_00",
    "smoker_yes",
    "alcohol_current",
    "pa_aerobic",
    "sleep_short",
    "BP1",
]
MODEL_LABELS = {
    "penalized_logistic": "Penalized Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
}
OUTCOME_LABELS = {
    "depression_phq5": "PHQ-9 >= 5",
    "depression_phq10": "PHQ-9 >= 10",
}


def extract_variable_name(encoded_feature: str) -> str:
    feature = encoded_feature
    if feature.startswith("cat__"):
        feature = feature[len("cat__") :]
    elif feature.startswith("num__"):
        feature = feature[len("num__") :]

    if feature in FEATURES:
        return feature

    for candidate in sorted(FEATURES, key=len, reverse=True):
        if feature == candidate or feature.startswith(candidate + "_"):
            return candidate
    return feature


def load_model_importance(table_dir: Path, model: str):
    if model == "penalized_logistic":
        path = table_dir / f"{model}_coefficients.csv"
        df = pd.read_csv(path)
        metric_col = "abs_coefficient"
        metric_name = "aggregated_abs_coefficient"
    else:
        path = table_dir / f"{model}_feature_importance.csv"
        df = pd.read_csv(path)
        metric_col = "importance"
        metric_name = "aggregated_importance"

    df["variable"] = df["feature"].apply(extract_variable_name)
    grouped = (
        df.groupby("variable", as_index=False)[metric_col]
        .sum()
        .sort_values(metric_col, ascending=False)
        .reset_index(drop=True)
    )
    grouped["rank"] = range(1, len(grouped) + 1)
    grouped = grouped[["rank", "variable", metric_col]]
    grouped = grouped.rename(columns={metric_col: metric_name})
    return grouped, metric_name


def save_barplot(df: pd.DataFrame, value_col: str, output_path: Path, title: str) -> None:
    top_df = df.head(15).iloc[::-1].copy()
    colors = ["#dd6b55" if v == "O_chew_d" else "#4c78a8" for v in top_df["variable"]]

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.barh(top_df["variable"], top_df[value_col], color=colors)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(value_col.replace("_", " ").title(), fontsize=10)
    ax.set_ylabel("Variable", fontsize=10)
    ax.tick_params(axis="both", labelsize=9)
    fig.tight_layout()
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def process_outcome(outcome: str) -> None:
    outcome_dir = BASE_DIR / outcome
    table_dir = outcome_dir / "tables"
    figure_dir = outcome_dir / "figures"

    validation = pd.read_csv(table_dir / "validation_performance.csv").sort_values("auprc", ascending=False)
    best_model = validation.iloc[0]["model"]

    o_chew_rows = []
    for model in MODELS:
        aggregated, metric_name = load_model_importance(table_dir, model)
        aggregated["model"] = model
        aggregated["model_label"] = MODEL_LABELS[model]
        aggregated.to_csv(table_dir / f"{model}_variable_importance_aggregated.csv", index=False)

        chewing_row = aggregated.loc[aggregated["variable"] == "O_chew_d"].copy()
        if not chewing_row.empty:
            chewing_row["outcome"] = outcome
            chewing_row["metric_name"] = metric_name
            chewing_row["aggregated_value"] = chewing_row[metric_name]
            chewing_row = chewing_row[["outcome", "model", "model_label", "rank", "variable", "aggregated_value", "metric_name"]]
            o_chew_rows.append(chewing_row)

    best_df = pd.read_csv(table_dir / f"{best_model}_variable_importance_aggregated.csv")
    best_df.to_csv(table_dir / "best_model_variable_importance.csv", index=False)
    best_value_col = [c for c in best_df.columns if c.startswith("aggregated_")][0]
    save_barplot(
        best_df,
        best_value_col,
        figure_dir / "best_model_variable_importance",
        f"Variable-Level Importance ({MODEL_LABELS[best_model]}, {OUTCOME_LABELS[outcome]})",
    )

    o_chew_summary = pd.concat(o_chew_rows, ignore_index=True)
    o_chew_summary.to_csv(table_dir / "o_chew_d_variable_rank_summary.csv", index=False)

    lines = [
        f"# Variable-Level Importance Summary: {OUTCOME_LABELS[outcome]}",
        "",
        "- Dummy-level importances were aggregated back to the original variable level.",
        "- Categorical variables were summed across all one-hot encoded columns belonging to the same source variable.",
        "- Penalized logistic regression used the sum of absolute coefficients.",
        "- Tree-based models used the sum of feature importances.",
        f"- Best validation model by AUPRC: `{MODEL_LABELS[best_model]}`",
    ]
    (table_dir / "variable_importance_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    for outcome in OUTCOMES:
        process_outcome(outcome)
    print(f"Saved aggregated variable-level importance outputs to: {BASE_DIR}")


if __name__ == "__main__":
    main()
