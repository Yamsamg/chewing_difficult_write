# Variable-Level Importance Summary: PHQ-9 >= 10

- Dummy-level importances were aggregated back to the original variable level.
- Categorical variables were summed across all one-hot encoded columns belonging to the same source variable.
- Penalized logistic regression used the sum of absolute coefficients.
- Tree-based models used the sum of feature importances.
- Best validation model by AUPRC: `Random Forest`