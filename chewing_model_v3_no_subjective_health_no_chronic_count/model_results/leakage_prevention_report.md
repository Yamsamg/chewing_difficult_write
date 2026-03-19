# Leakage Prevention Report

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