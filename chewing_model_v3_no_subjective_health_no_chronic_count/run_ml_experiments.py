import json
import math
import os
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import ParameterGrid, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


SEED = 20260318
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path("C:/codex")
OUTPUT_DIR = BASE_DIR / "model_results"
DEVELOPMENT_PATH = BASE_DIR / "analysis_development_2020_2022.csv"
VALIDATION_PATH = BASE_DIR / "analysis_validation_2024.csv"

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

NUMERIC_FEATURES = ["age"]
CATEGORICAL_FEATURES = [col for col in FEATURES if col not in NUMERIC_FEATURES]
OUTCOMES = ["depression_phq5", "depression_phq10"]
MODEL_ORDER = [
    "penalized_logistic",
    "decision_tree",
    "random_forest",
    "xgboost",
    "catboost",
]
IMBALANCE_STRATEGIES = ["none", "class_weight", "smotenc"]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    for outcome in OUTCOMES:
        (OUTPUT_DIR / outcome / "tables").mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / outcome / "figures").mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / outcome / "models").mkdir(parents=True, exist_ok=True)


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    development = pd.read_csv(DEVELOPMENT_PATH)
    validation = pd.read_csv(VALIDATION_PATH)
    return development, validation


def save_json(obj: Dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def make_preprocessor_standard() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ]
    )


def make_preprocessor_tree() -> ColumnTransformer:
    numeric_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ]
    )


def make_pre_smote_transformer() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), NUMERIC_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ordinal",
                            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        sparse_threshold=0,
    )


def make_post_smote_transformer(model_name: str) -> ColumnTransformer:
    num_steps = [("scaler", StandardScaler())] if model_name == "penalized_logistic" else []
    num_transformer = Pipeline(num_steps) if num_steps else "passthrough"
    smote_num_idx = [0]
    smote_cat_idx = list(range(1, len(FEATURES)))
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, smote_num_idx),
            ("cat", OneHotEncoder(handle_unknown="ignore"), smote_cat_idx),
        ]
    )


def get_smotenc() -> SMOTENC:
    categorical_indices = list(range(1, len(FEATURES)))
    return SMOTENC(categorical_features=categorical_indices, random_state=SEED)


class XGBWrapper(ClassifierMixin, BaseEstimator):
    _estimator_type = "classifier"

    def __init__(
        self,
        random_state=SEED,
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        reg_lambda=1.0,
        scale_pos_weight=1.0,
    ):
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.scale_pos_weight = scale_pos_weight

    def fit(self, X, y):
        self.model_ = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=self.random_state,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight,
            reg_lambda=self.reg_lambda,
            scale_pos_weight=self.scale_pos_weight,
            tree_method="hist",
            verbosity=0,
            n_jobs=1,
        )
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags


class CatBoostWrapper(ClassifierMixin, BaseEstimator):
    _estimator_type = "classifier"

    def __init__(
        self,
        random_state=SEED,
        iterations=400,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=3.0,
        auto_class_weights=None,
    ):
        self.random_state = random_state
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.auto_class_weights = auto_class_weights

    def fit(self, X, y):
        self.model_ = CatBoostClassifier(
            random_seed=self.random_state,
            loss_function="Logloss",
            verbose=False,
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg,
            auto_class_weights=self.auto_class_weights,
            thread_count=1,
        )
        self.model_.fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags


@dataclass
class ModelSpec:
    name: str
    base_estimator: BaseEstimator
    param_grid: List[Dict]
    tree_like: bool


def get_model_specs(pos_weight: float) -> Dict[str, Dict[str, ModelSpec]]:
    logistic_none = LogisticRegression(
        max_iter=5000, solver="saga", penalty="elasticnet", l1_ratio=0.5, random_state=SEED
    )
    logistic_bal = LogisticRegression(
        max_iter=5000,
        solver="saga",
        penalty="elasticnet",
        l1_ratio=0.5,
        class_weight="balanced",
        random_state=SEED,
    )
    tree_none = DecisionTreeClassifier(random_state=SEED)
    tree_bal = DecisionTreeClassifier(random_state=SEED, class_weight="balanced")
    rf_none = RandomForestClassifier(random_state=SEED, n_jobs=1)
    rf_bal = RandomForestClassifier(random_state=SEED, n_jobs=1, class_weight="balanced")
    xgb_none = XGBWrapper(scale_pos_weight=1.0)
    xgb_bal = XGBWrapper(scale_pos_weight=pos_weight)
    cat_none = CatBoostWrapper(auto_class_weights=None)
    cat_bal = CatBoostWrapper(auto_class_weights="Balanced")

    logistic_grid = [
        {
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__l1_ratio": [0.0, 0.5, 1.0],
        }
    ]
    tree_grid = [
        {
            "model__max_depth": [3, 5, 7, None],
            "model__min_samples_split": [2, 10, 20],
            "model__min_samples_leaf": [1, 5, 10, 20],
            "model__ccp_alpha": [0.0, 0.001, 0.01],
        }
    ]
    rf_grid = [
        {
            "model__n_estimators": [200, 400, 600],
            "model__max_depth": [None, 5, 10],
            "model__min_samples_leaf": [1, 5, 10],
            "model__max_features": ["sqrt", 0.5],
        }
    ]
    xgb_grid = [
        {
            "model__n_estimators": [200, 400, 600],
            "model__max_depth": [3, 5, 7],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__subsample": [0.7, 0.9, 1.0],
            "model__colsample_bytree": [0.7, 0.9, 1.0],
            "model__min_child_weight": [1, 5, 10],
            "model__reg_lambda": [1.0, 3.0, 5.0],
        }
    ]
    cat_grid = [
        {
            "model__iterations": [300, 500, 700],
            "model__depth": [4, 6, 8],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__l2_leaf_reg": [1.0, 3.0, 5.0, 7.0],
        }
    ]

    return {
        "none": {
            "penalized_logistic": ModelSpec("penalized_logistic", logistic_none, logistic_grid, False),
            "decision_tree": ModelSpec("decision_tree", tree_none, tree_grid, True),
            "random_forest": ModelSpec("random_forest", rf_none, rf_grid, True),
            "xgboost": ModelSpec("xgboost", xgb_none, xgb_grid, True),
            "catboost": ModelSpec("catboost", cat_none, cat_grid, True),
        },
        "class_weight": {
            "penalized_logistic": ModelSpec("penalized_logistic", logistic_bal, logistic_grid, False),
            "decision_tree": ModelSpec("decision_tree", tree_bal, tree_grid, True),
            "random_forest": ModelSpec("random_forest", rf_bal, rf_grid, True),
            "xgboost": ModelSpec("xgboost", xgb_bal, xgb_grid, True),
            "catboost": ModelSpec("catboost", cat_bal, cat_grid, True),
        },
        "smotenc": {
            "penalized_logistic": ModelSpec("penalized_logistic", logistic_none, logistic_grid, False),
            "decision_tree": ModelSpec("decision_tree", tree_none, tree_grid, True),
            "random_forest": ModelSpec("random_forest", rf_none, rf_grid, True),
            "xgboost": ModelSpec("xgboost", xgb_none, xgb_grid, True),
            "catboost": ModelSpec("catboost", cat_none, cat_grid, True),
        },
    }


def build_pipeline(model_spec: ModelSpec, imbalance: str):
    if imbalance == "smotenc":
        return ImbPipeline(
            steps=[
                ("pre_smote", make_pre_smote_transformer()),
                ("smote", get_smotenc()),
                ("post_smote", make_post_smote_transformer(model_spec.name)),
                ("model", clone(model_spec.base_estimator)),
            ]
        )

    preprocessor = make_preprocessor_tree() if model_spec.tree_like else make_preprocessor_standard()
    return Pipeline(steps=[("preprocess", preprocessor), ("model", clone(model_spec.base_estimator))])


def get_n_iter(param_grid: List[Dict]) -> int:
    total = sum(len(list(ParameterGrid([grid]))) for grid in param_grid)
    return min(20, total)


def sensitivity_specificity(y_true, y_pred) -> Tuple[float, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    return sensitivity, specificity


def evaluate_predictions(y_true, proba, threshold=0.5) -> Dict[str, float]:
    pred = (proba >= threshold).astype(int)
    sensitivity, specificity = sensitivity_specificity(y_true, pred)
    return {
        "auprc": average_precision_score(y_true, proba),
        "auroc": roc_auc_score(y_true, proba),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1_score": f1_score(y_true, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "brier_score": brier_score_loss(y_true, proba),
    }


def plot_validation_figures(outcome: str, model_name: str, y_true, proba, out_dir: Path) -> None:
    pred = (proba >= 0.5).astype(int)
    fig_dir = out_dir / "figures"

    fpr, tpr, _ = roc_curve(y_true, proba)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"AUROC = {roc_auc_score(y_true, proba):.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{outcome} | {model_name} ROC")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{model_name}_roc_curve.png", dpi=300)
    plt.close()

    precision, recall, _ = precision_recall_curve(y_true, proba)
    pr_auc = auc(recall, precision)
    plt.figure(figsize=(5, 5))
    plt.plot(recall, precision, label=f"AUPRC = {pr_auc:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{outcome} | {model_name} PR Curve")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{model_name}_pr_curve.png", dpi=300)
    plt.close()

    prob_true, prob_pred = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
    plt.figure(figsize=(5, 5))
    plt.plot(prob_pred, prob_true, marker="o")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed frequency")
    plt.title(f"{outcome} | {model_name} Calibration")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{model_name}_calibration.png", dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, pred, ax=ax, colorbar=False)
    ax.set_title(f"{outcome} | {model_name} Confusion Matrix")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{model_name}_confusion_matrix.png", dpi=300)
    plt.close(fig)


def extract_feature_names_from_pipeline(fitted_pipeline) -> List[str]:
    if "preprocess" in fitted_pipeline.named_steps:
        names = fitted_pipeline.named_steps["preprocess"].get_feature_names_out()
        return [str(n) for n in names]
    names = fitted_pipeline.named_steps["post_smote"].get_feature_names_out()
    return [str(n) for n in names]


def transform_features_for_importance(fitted_pipeline, X: pd.DataFrame):
    if "preprocess" in fitted_pipeline.named_steps:
        return fitted_pipeline.named_steps["preprocess"].transform(X)
    X_step = fitted_pipeline.named_steps["pre_smote"].transform(X)
    return fitted_pipeline.named_steps["post_smote"].transform(X_step)


def extract_model_from_pipeline(fitted_pipeline):
    model = fitted_pipeline.named_steps["model"]
    if hasattr(model, "model_"):
        return model.model_
    return model


def save_importance_outputs(
    outcome: str,
    model_name: str,
    fitted_pipeline,
    X_val: pd.DataFrame,
    out_dir: Path,
) -> None:
    table_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    model = extract_model_from_pipeline(fitted_pipeline)
    feature_names = extract_feature_names_from_pipeline(fitted_pipeline)
    X_trans = transform_features_for_importance(fitted_pipeline, X_val)

    if hasattr(model, "feature_importances_"):
        importance = pd.DataFrame(
            {"feature": feature_names, "importance": model.feature_importances_}
        ).sort_values("importance", ascending=False)
        importance.to_csv(table_dir / f"{model_name}_feature_importance.csv", index=False)

        top20 = importance.head(20).iloc[::-1]
        plt.figure(figsize=(8, 6))
        plt.barh(top20["feature"], top20["importance"])
        plt.title(f"{outcome} | {model_name} Feature Importance")
        plt.tight_layout()
        plt.savefig(fig_dir / f"{model_name}_feature_importance.png", dpi=300)
        plt.close()
        chewing_rows = importance[importance["feature"].str.contains("O_chew_d", regex=False)].copy()
        if not chewing_rows.empty:
            chewing_rows["model"] = model_name
            chewing_rows.to_csv(table_dir / f"{model_name}_o_chew_d_importance.csv", index=False)
        return

    if hasattr(model, "coef_"):
        coef = np.ravel(model.coef_)
        importance = pd.DataFrame(
            {"feature": feature_names, "coefficient": coef, "abs_coefficient": np.abs(coef)}
        ).sort_values("abs_coefficient", ascending=False)
        importance.to_csv(table_dir / f"{model_name}_coefficients.csv", index=False)

        top20 = importance.head(20).iloc[::-1]
        plt.figure(figsize=(8, 6))
        plt.barh(top20["feature"], top20["coefficient"])
        plt.title(f"{outcome} | {model_name} Coefficients")
        plt.tight_layout()
        plt.savefig(fig_dir / f"{model_name}_coefficients.png", dpi=300)
        plt.close()
        chewing_rows = importance[importance["feature"].str.contains("O_chew_d", regex=False)].copy()
        if not chewing_rows.empty:
            chewing_rows["model"] = model_name
            chewing_rows.to_csv(table_dir / f"{model_name}_o_chew_d_coefficients.csv", index=False)
        return

    sample_n = min(200, X_trans.shape[0])
    sample_idx = np.arange(sample_n)
    X_sample = X_trans[sample_idx]
    explainer = shap.Explainer(model, X_sample)
    shap_values = explainer(X_sample)

    if isinstance(shap_values.values, list):
        values = shap_values.values[1]
    else:
        values = shap_values.values

    shap_importance = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": np.abs(values).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    shap_importance.to_csv(table_dir / f"{model_name}_shap_importance.csv", index=False)

    plt.figure()
    shap.summary_plot(values, X_sample, feature_names=feature_names, show=False, max_display=20)
    plt.title(f"{outcome} | {model_name} SHAP Summary")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{model_name}_shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    chewing_rows = shap_importance[shap_importance["feature"].str.contains("O_chew_d", regex=False)].copy()
    if not chewing_rows.empty:
        chewing_rows["model"] = model_name
        chewing_rows.to_csv(table_dir / f"{model_name}_o_chew_d_shap.csv", index=False)


def summarize_chewing_effect(outcome: str, out_dir: Path) -> None:
    table_dir = out_dir / "tables"
    rows = []

    for model_name in MODEL_ORDER:
        for suffix, metric_col in [
            ("o_chew_d_importance.csv", "importance"),
            ("o_chew_d_coefficients.csv", "coefficient"),
            ("o_chew_d_shap.csv", "mean_abs_shap"),
        ]:
            path = table_dir / f"{model_name}_{suffix}"
            if path.exists():
                df = pd.read_csv(path)
                for _, row in df.iterrows():
                    rows.append(
                        {
                            "outcome": outcome,
                            "model": model_name,
                            "feature": row["feature"],
                            "metric_type": metric_col,
                            "metric_value": row[metric_col],
                        }
                    )

    if rows:
        summary = pd.DataFrame(rows).sort_values(["model", "metric_type", "metric_value"], ascending=[True, True, False])
        summary.to_csv(table_dir / "o_chew_d_effect_summary.csv", index=False)


def get_missingness_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for col in FEATURES:
        miss_n = int(df[col].isna().sum())
        out.append(
            {
                "variable": col,
                "missing_n": miss_n,
                "missing_pct": miss_n / len(df),
            }
        )
    return pd.DataFrame(out).sort_values("missing_pct", ascending=False)


def run_search(X_dev, y_dev, outcome: str, model_name: str, imbalance: str, model_spec: ModelSpec):
    pipeline = build_pipeline(model_spec, imbalance)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=model_spec.param_grid[0],
        n_iter=get_n_iter(model_spec.param_grid),
        scoring="average_precision",
        cv=cv,
        random_state=SEED,
        n_jobs=1,
        refit=True,
        verbose=0,
        return_train_score=False,
        error_score="raise",
    )
    search.fit(X_dev, y_dev)

    cv_results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    cv_results.insert(0, "outcome", outcome)
    cv_results.insert(1, "model", model_name)
    cv_results.insert(2, "imbalance_strategy", imbalance)
    return search, cv_results


def create_leakage_report() -> str:
    return "\n".join(
        [
            "# Leakage Prevention Report",
            "",
            "- Development set: 2020 + 2022 only",
            "- Validation set: 2024 only",
            "- Outcome-specific modeling: each outcome was modeled separately",
            "- Input features included `O_chew_d` as a predictor of depression in older adults",
            "- `survey_year`, `ID`, `wt_tot`, `kstrata`, `psu`, `mh_PHQ_S`, `D_1_1`, and `chronic_count` were excluded from model inputs",
            "- All imputation used `SimpleImputer` inside sklearn/imblearn pipelines",
            "- Numeric variable (`age`) used median imputation inside each CV training fold",
            "- Categorical/ordinal variables used most-frequent imputation inside each CV training fold",
            "- SMOTENC, when used, was applied only inside the training folds via imblearn pipeline",
            "- No preprocessing, encoding, or resampling was fit on the full development dataset before CV splitting",
            "- Final validation evaluation used transformers and models fit on development data only",
        ]
    )


def run_outcome_experiment(development: pd.DataFrame, validation: pd.DataFrame, outcome: str) -> None:
    out_dir = OUTPUT_DIR / outcome
    table_dir = out_dir / "tables"

    dev_df = development[FEATURES + [outcome]].dropna(subset=[outcome]).copy()
    val_df = validation[FEATURES + [outcome]].dropna(subset=[outcome]).copy()

    X_dev = dev_df[FEATURES]
    y_dev = dev_df[outcome].astype(int)
    X_val = val_df[FEATURES]
    y_val = val_df[outcome].astype(int)

    pos_count = int(y_dev.sum())
    neg_count = int((1 - y_dev).sum())
    pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
    model_specs = get_model_specs(pos_weight=pos_weight)

    all_cv_results = []
    best_rows = []
    fitted_models = {}

    for model_name in MODEL_ORDER:
        best_search = None
        best_score = -math.inf
        best_imbalance = None
        best_cv_table = None

        for imbalance in IMBALANCE_STRATEGIES:
            try:
                search, cv_table = run_search(
                    X_dev=X_dev,
                    y_dev=y_dev,
                    outcome=outcome,
                    model_name=model_name,
                    imbalance=imbalance,
                    model_spec=model_specs[imbalance][model_name],
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Search failed for outcome={outcome}, model={model_name}, imbalance={imbalance}"
                ) from exc
            all_cv_results.append(cv_table)

            if search.best_score_ > best_score:
                best_score = search.best_score_
                best_search = search
                best_imbalance = imbalance
                best_cv_table = cv_table

        fitted_models[model_name] = best_search.best_estimator_
        best_rows.append(
            {
                "outcome": outcome,
                "model": model_name,
                "best_imbalance_strategy": best_imbalance,
                "cv_best_auprc": best_search.best_score_,
                "best_params": json.dumps(best_search.best_params_, ensure_ascii=False),
            }
        )

        best_cv_table.to_csv(table_dir / f"{model_name}_best_cv_results.csv", index=False)

    cv_results_df = pd.concat(all_cv_results, ignore_index=True)
    cv_results_df.to_csv(table_dir / "all_cv_results.csv", index=False)
    best_df = pd.DataFrame(best_rows).sort_values("cv_best_auprc", ascending=False)
    best_df.to_csv(table_dir / "best_imbalance_and_params.csv", index=False)

    validation_rows = []
    for model_name in MODEL_ORDER:
        fitted_pipeline = fitted_models[model_name]
        proba = fitted_pipeline.predict_proba(X_val)[:, 1]
        metrics = evaluate_predictions(y_val, proba, threshold=0.5)
        validation_rows.append({"outcome": outcome, "model": model_name, **metrics})
        plot_validation_figures(outcome, model_name, y_val, proba, out_dir)
        save_importance_outputs(outcome, model_name, fitted_pipeline, X_val, out_dir)

    validation_df = pd.DataFrame(validation_rows).sort_values("auprc", ascending=False)
    validation_df.to_csv(table_dir / "validation_performance.csv", index=False)
    summarize_chewing_effect(outcome, out_dir)

    preprocess_summary = pd.DataFrame(
        [
            {
                "numeric_features": ", ".join(NUMERIC_FEATURES),
                "categorical_features": ", ".join(CATEGORICAL_FEATURES),
                "numeric_imputation": "median",
                "categorical_imputation": "most_frequent",
                "cv_strategy": "Stratified 5-fold",
                "threshold_for_class_metrics": 0.5,
                "random_seed": SEED,
            }
        ]
    )
    preprocess_summary.to_csv(table_dir / "preprocessing_configuration.csv", index=False)
    get_missingness_summary(dev_df).to_csv(table_dir / "development_missingness_summary.csv", index=False)
    get_missingness_summary(val_df).to_csv(table_dir / "validation_missingness_summary.csv", index=False)


def write_master_report() -> None:
    report_lines = [
        "# Machine Learning Experiment Report",
        "",
        "## Overview",
        "",
        "- Data split: development = 2020 + 2022, validation = 2024",
        "- Outcomes: `depression_phq5`, `depression_phq10`",
        "- Population: adults aged 65 years or older",
        "- Main predictor of interest: `O_chew_d` (chewing difficulty)",
        "- Models: Penalized Logistic Regression, Decision Tree, Random Forest, XGBoost, CatBoost",
        "- Imbalance strategies compared: None, class weight, SMOTENC",
        "- Internal validation: Stratified 5-fold cross-validation",
        "- Primary metric: AUPRC",
        "",
        "## Leakage Prevention",
        "",
    ]
    report_lines.extend(create_leakage_report().splitlines()[2:])
    report_lines.extend(
        [
            "",
            "## Output Files",
            "",
            "- Outcome-specific tables and figures are saved under `model_results/<outcome>/`",
            "- CV result tables: `tables/all_cv_results.csv` and `tables/*_best_cv_results.csv`",
            "- Best imbalance/hyperparameter table: `tables/best_imbalance_and_params.csv`",
            "- Validation performance table: `tables/validation_performance.csv`",
            "- `O_chew_d` effect summary: `tables/o_chew_d_effect_summary.csv`",
            "- Missingness summaries: `tables/development_missingness_summary.csv`, `tables/validation_missingness_summary.csv`",
            "- Figures: ROC, PR, calibration, confusion matrix, and feature-importance/SHAP files",
        ]
    )
    with open(OUTPUT_DIR / "ml_experiment_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    with open(OUTPUT_DIR / "leakage_prevention_report.md", "w", encoding="utf-8") as f:
        f.write(create_leakage_report())


def main() -> None:
    set_seed()
    warnings.filterwarnings(
        "ignore",
        message="'.*penalty.*deprecated.*'",
        category=FutureWarning,
    )
    ensure_dirs()
    development, validation = load_data()

    for outcome in OUTCOMES:
        run_outcome_experiment(development, validation, outcome)

    write_master_report()
    print(f"Completed experiments. Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
