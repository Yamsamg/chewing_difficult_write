# Machine Learning Experiment Report

## Overview

- Data split: development = 2020 + 2022, validation = 2024
- Outcomes: `depression_phq5`, `depression_phq10`
- Population: adults aged 65 years or older
- Main predictor of interest: `O_chew_d` (chewing difficulty)
- Models: Penalized Logistic Regression, Decision Tree, Random Forest, XGBoost, CatBoost
- Imbalance strategies compared: None, class weight, SMOTENC
- Internal validation: Stratified 5-fold cross-validation
- Primary metric: AUPRC

## Leakage Prevention

- Development set: 2020 + 2022 only
- Validation set: 2024 only
- Outcome-specific modeling: each outcome was modeled separately
- Input features included `O_chew_d` as a predictor of depression in older adults
- `survey_year`, `ID`, `wt_tot`, `kstrata`, `psu`, `mh_PHQ_S`, `D_1_1`, and `chronic_count` were excluded from model inputs
- All imputation used `SimpleImputer` inside sklearn/imblearn pipelines
- Numeric variable (`age`) used median imputation inside each CV training fold
- Categorical/ordinal variables used most-frequent imputation inside each CV training fold
- SMOTENC, when used, was applied only inside the training folds via imblearn pipeline
- No preprocessing, encoding, or resampling was fit on the full development dataset before CV splitting
- Final validation evaluation used transformers and models fit on development data only

## Output Files

- Outcome-specific tables and figures are saved under `model_results/<outcome>/`
- CV result tables: `tables/all_cv_results.csv` and `tables/*_best_cv_results.csv`
- Best imbalance/hyperparameter table: `tables/best_imbalance_and_params.csv`
- Validation performance table: `tables/validation_performance.csv`
- `O_chew_d` effect summary: `tables/o_chew_d_effect_summary.csv`
- Missingness summaries: `tables/development_missingness_summary.csv`, `tables/validation_missingness_summary.csv`
- Figures: ROC, PR, calibration, confusion matrix, and feature-importance/SHAP files