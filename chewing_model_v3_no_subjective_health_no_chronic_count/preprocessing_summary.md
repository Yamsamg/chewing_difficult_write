# KNHANES Preprocessing Report

## Requested Deliverables

- `analysis_all_years.csv`: 2020 + 2022 + 2024 analytic sample
- `analysis_development_2020_2022.csv`: 2020 + 2022 only
- `analysis_validation_2024.csv`: 2024 only
- Inclusion criteria: `age >= 65` only
- `O_chew_d` is a model input variable, not a restriction variable
- Removed variables: `D_1_1`, `chronic_count`

## Requirement Check

- Included only participants aged 65 years or older: Yes
- Did not restrict to chewing difficulty only: Yes
- Rebuilt `O_chew_d` from `BM7`: Yes
- Created outcomes `depression_phq5` and `depression_phq10`: Yes
- Created integrated, development, and validation datasets: Yes
- Validation set uses 2024 only: Yes
- Development set uses 2020 and 2022 only: Yes
- Value-range validation for recoded categorical variables passed: Yes

## O_chew_d Definition Applied

- Source variable: `BM7`
- `O_chew_d = 1` if `BM7` is `1` (very uncomfortable) or `2` (uncomfortable)
- `O_chew_d = 0` otherwise, including `3`, `4`, `5`, and special codes per user instruction

## Source Variables Used

- `smoker_yes`: used `sm_presnt` because it is the KNHANES current smoking indicator in these files.
- `sleep_short`: used sleep-duration variables, not `BP5`.
- 2020/2022 sleep hours: weighted average of `BP16_1` (weekday) and `BP16_2` (weekend).
- 2024 sleep hours: calculated from `BP16_11`-`BP16_24` bedtime/wake-time fields, then converted to a weighted weekly average.
- Nonresponse codes were treated as missing for most variables, except `O_chew_d`, which follows the user-specified BM7 recoding rule.

## Sample Size Flow

| Year | Raw rows | Analytic rows | Retained |
| --- | ---: | ---: | ---: |
| 2020 | 7,359 | 1,712 | 23.3% |
| 2022 | 6,265 | 1,666 | 26.6% |
| 2024 | 6,997 | 1,951 | 27.9% |

## Output Shapes

- Combined: `5,329` rows x `26` columns
- Development: `3,378` rows x `26` columns
- Validation: `1,951` rows x `26` columns

## Validation Summary

- Combined `age` range: `65.0` to `80.0`
- Combined `O_chew_d` distribution: `{0: 3738, 1: 1591}`

## Top Missingness in Combined Dataset

| Variable | Missing n | Missing % |
| --- | ---: | ---: |
| depression_phq5 | 788 | 14.8% |
| depression_phq10 | 788 | 14.8% |
| pa_aerobic | 748 | 14.0% |
| educ_3cat | 631 | 11.8% |
| LQ4_00 | 612 | 11.5% |
| O_pain | 568 | 10.7% |
| denture_use | 568 | 10.7% |
| O_TC_cat | 568 | 10.7% |
| OR1 | 568 | 10.7% |
| sleep_short | 337 | 6.3% |

## Final Variables

sex, age, O_chew_d, town_t, educ_3cat, ho_incm_3cat, spouse_cohab, BM8, denture_use, O_TC_cat, O_pain, MO4_00, BM14, OR1, bmi_4cat, htn_yes, dm_yes, DI2_dg, LQ4_00, smoker_yes, alcohol_current, pa_aerobic, sleep_short, BP1, depression_phq5, depression_phq10
