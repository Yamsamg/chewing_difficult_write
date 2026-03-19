# Model Building Explanation

## 1. Study Objective

This modeling framework was designed to evaluate depression risk among older adults using KNHANES data and to assess the contribution of chewing difficulty within a multivariable machine-learning setting.

Two binary depression outcomes were modeled separately:

- `depression_phq5`: PHQ-9 score >= 5
- `depression_phq10`: PHQ-9 score >= 10

## 2. Study Population

The analysis population consisted of adults aged 65 years or older from KNHANES 2020, 2022, and 2024.

A temporal split was used:

- development set: 2020 + 2022
- validation set: 2024

The development set was used for model training, hyperparameter tuning, and internal validation. The 2024 dataset was reserved for final model evaluation only.

## 3. Outcome Variables

Two depression outcomes were defined from PHQ-9:

- `depression_phq5`: PHQ-9 >= 5
- `depression_phq10`: PHQ-9 >= 10

These outcomes were analyzed separately because they represent different screening thresholds and different levels of class imbalance.

The raw PHQ-9 total score was not used as a predictor because it directly determines the outcome labels.

## 4. Predictor Variables

The final predictor set in the current version included the following variables:

- `sex`
- `age`
- `O_chew_d`
- `town_t`
- `educ_3cat`
- `ho_incm_3cat`
- `spouse_cohab`
- `BM8`
- `denture_use`
- `O_TC_cat`
- `O_pain`
- `MO4_00`
- `BM14`
- `OR1`
- `bmi_4cat`
- `htn_yes`
- `dm_yes`
- `DI2_dg`
- `LQ4_00`
- `smoker_yes`
- `alcohol_current`
- `pa_aerobic`
- `sleep_short`
- `BP1`

The final outcomes were:

- `depression_phq5`
- `depression_phq10`

## 5. Data Coding and Preprocessing

### 5.1 Variable types

Variables were handled as follows:

- numeric: `age`
- categorical or ordinal: all remaining predictors

### 5.2 Missing data handling

Missing values were handled within the pipeline using fixed rules:

- numeric variables: median imputation
- categorical or ordinal variables: most frequent category imputation

This strategy was applied consistently across all candidate models.

### 5.3 Encoding

Categorical and ordinal predictors were encoded within the pipeline before model fitting. In the current implementation, one-hot encoding was applied after categorical imputation.

Because of this encoding strategy, some intermediate importance outputs were initially expressed at the encoded-feature level. For interpretation, encoded components belonging to the same original variable were aggregated back to the variable level.

## 6. Leakage Prevention Strategy

All preprocessing and modeling steps were performed within a leakage-free pipeline framework.

The following principles were applied:

- imputation was not performed before dataset splitting
- encoding was fit only on training data
- resampling was applied only within training folds
- cross-validation folds were generated using development data only
- the validation set was transformed only with preprocessing objects learned from the development set
- the validation set was never used for tuning or preprocessing fitting

This approach was used to avoid optimistic bias and preserve the independence of the validation set.

## 7. Candidate Models

Five candidate models were evaluated:

- Penalized Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- CatBoost

These models were selected to compare a conventional regression-based classifier with multiple nonlinear tree-based learners commonly used for structured tabular data.

## 8. Class Imbalance Handling

For each candidate model, three class imbalance strategies were evaluated separately:

- None
- class weight
- SMOTENC

The optimal imbalance strategy was selected individually for each model based on internal cross-validation performance in the development set.

## 9. Internal Validation and Tuning

Internal validation was performed using stratified 5-fold cross-validation on the development set.

Stratification was used to preserve the class ratio of each depression outcome across folds.

For each outcome, and for each model, the full comparison process included:

1. evaluation under all three imbalance strategies
2. hyperparameter tuning within the development set
3. internal performance comparison using stratified 5-fold cross-validation
4. selection of the best imbalance strategy and hyperparameter combination for that model

## 10. Final Validation

After model-specific tuning and imbalance-strategy selection in the development set, the best version of each candidate model was evaluated on the 2024 validation set.

The validation set was used only for final performance assessment and model comparison.

## 11. Performance Metrics

The primary performance metric was:

- AUPRC

Additional evaluation metrics were also calculated:

- AUROC
- sensitivity
- specificity
- F1-score
- balanced accuracy
- Brier score

AUPRC was chosen as the primary metric because both depression outcomes were imbalanced, and precision-recall performance is informative under low positive-event prevalence.

## 12. Variable Importance Interpretation

Model interpretation was performed using model-appropriate importance measures.

- penalized logistic regression: coefficient-based interpretation
- tree-based models: feature importance-based interpretation

Because categorical predictors were one-hot encoded inside the pipeline, the original exported importance values appeared as encoded components such as `cat__LQ4_00_1.0` and `cat__LQ4_00_2.0`.

For manuscript-oriented interpretation, these encoded-feature importances were aggregated back to the original variable level:

- logistic regression: sum of absolute coefficients across encoded components
- tree-based models: sum of importance values across encoded components

This aggregation allowed each predictor to be interpreted as a single variable rather than as separate dummy columns.

## 13. Reproducibility

The full workflow was implemented with fixed random seeds and versioned project folders to maintain reproducibility.

The current working version is:

- `chewing_model_v3_no_subjective_health_no_chronic_count`

Relevant files for this version are:

- preprocessing script: [preprocess_knhanes.py](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/preprocess_knhanes.py)
- modeling script: [run_ml_experiments.py](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/run_ml_experiments.py)
- variable-level aggregation script: [aggregate_variable_importance.py](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/aggregate_variable_importance.py)
- output folder: [model_results](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results)
