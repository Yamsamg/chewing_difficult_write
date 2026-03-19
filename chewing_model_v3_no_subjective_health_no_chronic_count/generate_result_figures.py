from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent / "model_results"
OUTCOMES = ["depression_phq5", "depression_phq10"]
MODEL_LABELS = {
    "penalized_logistic": "Penalized Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
}
IMBALANCE_LABELS = {
    "none": "None",
    "class_weight": "Class Weight",
    "smotenc": "SMOTENC",
}
OUTCOME_LABELS = {
    "depression_phq5": "PHQ-9 >= 5",
    "depression_phq10": "PHQ-9 >= 10",
}


def save_both(fig, path_without_suffix: Path):
    fig.savefig(path_without_suffix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path_without_suffix.with_suffix(".pdf"), bbox_inches="tight")


def plot_validation_performance(outcome: str):
    df = pd.read_csv(BASE_DIR / outcome / "tables" / "validation_performance.csv").copy()
    df["model_label"] = df["model"].map(MODEL_LABELS)
    df = df.sort_values("auprc", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].barh(df["model_label"], df["auprc"], color="#2C7FB8")
    axes[0].set_title(f"{OUTCOME_LABELS[outcome]}: Validation AUPRC")
    axes[0].set_xlabel("AUPRC")

    axes[1].barh(df["model_label"], df["auroc"], color="#41AE76")
    axes[1].set_title(f"{OUTCOME_LABELS[outcome]}: Validation AUROC")
    axes[1].set_xlabel("AUROC")

    for ax in axes:
        ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    save_both(fig, BASE_DIR / outcome / "figures" / "validation_model_comparison")
    plt.close(fig)


def plot_best_imbalance(outcome: str):
    df = pd.read_csv(BASE_DIR / outcome / "tables" / "best_imbalance_and_params.csv").copy()
    df["model_label"] = df["model"].map(MODEL_LABELS)
    df["imbalance_label"] = df["best_imbalance_strategy"].map(IMBALANCE_LABELS)

    color_map = {
        "None": "#6BAED6",
        "Class Weight": "#FD8D3C",
        "SMOTENC": "#74C476",
    }
    colors = [color_map[x] for x in df["imbalance_label"]]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(df["model_label"], df["cv_best_auprc"], color=colors)
    ax.set_ylabel("Best CV AUPRC")
    ax.set_title(f"{OUTCOME_LABELS[outcome]}: Best Imbalance Strategy by Model")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)

    for idx, row in df.iterrows():
        ax.text(idx, row["cv_best_auprc"] + 0.005, row["imbalance_label"], ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    save_both(fig, BASE_DIR / outcome / "figures" / "best_imbalance_strategy")
    plt.close(fig)


def plot_chewing_effect(outcome: str):
    df = pd.read_csv(BASE_DIR / outcome / "tables" / "o_chew_d_effect_summary.csv").copy()
    df["model_label"] = df["model"].map(MODEL_LABELS)
    df["display_feature"] = df["feature"].str.replace("cat__", "", regex=False).str.replace("num__", "", regex=False)
    df["metric_label"] = df["metric_type"].replace(
        {
            "coefficient": "Coefficient",
            "importance": "Feature Importance",
            "mean_abs_shap": "Mean |SHAP|",
        }
    )

    fig, ax = plt.subplots(figsize=(12, 5.5))
    x_labels = [f"{m}\n{f}" for m, f in zip(df["model_label"], df["display_feature"])]
    ax.bar(x_labels, df["metric_value"], color="#756BB1")
    ax.set_title(f"{OUTCOME_LABELS[outcome]}: O_chew_d Contribution Across Models")
    ax.set_ylabel("Model-specific effect size")
    ax.tick_params(axis="x", rotation=40)
    ax.grid(axis="y", alpha=0.25)

    for idx, row in df.iterrows():
        ax.text(idx, row["metric_value"], row["metric_label"], ha="center", va="bottom", fontsize=8, rotation=90)

    fig.tight_layout()
    save_both(fig, BASE_DIR / outcome / "figures" / "o_chew_d_effect_summary")
    plt.close(fig)


def write_visual_report():
    lines = [
        "# Visual Result Summary",
        "",
        "## Added Figures",
        "",
    ]
    for outcome in OUTCOMES:
        lines.extend(
            [
                f"## {OUTCOME_LABELS[outcome]}",
                "",
                f"- Validation model comparison: `ml_outputs/{outcome}/figures/validation_model_comparison.png`",
                f"- Best imbalance strategy figure: `ml_outputs/{outcome}/figures/best_imbalance_strategy.png`",
                f"- `O_chew_d` effect summary figure: `ml_outputs/{outcome}/figures/o_chew_d_effect_summary.png`",
                "",
            ]
        )

    (BASE_DIR / "visual_result_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    for outcome in OUTCOMES:
        plot_validation_performance(outcome)
        plot_best_imbalance(outcome)
        plot_chewing_effect(outcome)
    write_visual_report()
    print(f"Saved visual summaries to: {BASE_DIR}")


if __name__ == "__main__":
    main()
