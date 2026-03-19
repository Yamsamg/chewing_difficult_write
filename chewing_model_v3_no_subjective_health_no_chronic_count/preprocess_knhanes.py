import os
from typing import Iterable

import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = "C:/codex"
OUT_DIR = BASE_DIR

FILES = {
    2020: os.path.join(DATA_DIR, "HN20_ALL.csv"),
    2022: os.path.join(DATA_DIR, "HN22_ALL.csv"),
    2024: os.path.join(DATA_DIR, "HN24_ALL.csv"),
}

OUTPUT_FILES = {
    "combined": os.path.join(OUT_DIR, "analysis_all_years.csv"),
    "development": os.path.join(OUT_DIR, "analysis_development_2020_2022.csv"),
    "validation": os.path.join(OUT_DIR, "analysis_validation_2024.csv"),
    "report": os.path.join(OUT_DIR, "preprocessing_summary.md"),
}

ANALYSIS_COLUMNS = [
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
    "depression_phq5",
    "depression_phq10",
]


def to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def valid_or_nan(series: pd.Series, valid_values: Iterable) -> pd.Series:
    numeric = to_numeric(series)
    return numeric.where(numeric.isin(list(valid_values)))


def binary_from_valid(series: pd.Series, yes_values: Iterable, no_values: Iterable) -> pd.Series:
    numeric = to_numeric(series)
    yes_values = set(yes_values)
    no_values = set(no_values)
    return np.where(
        numeric.isin(yes_values),
        1,
        np.where(numeric.isin(no_values), 0, np.nan),
    )


def map_sleep_hours(df: pd.DataFrame, year: int) -> pd.Series:
    if year in (2020, 2022):
        weekday = to_numeric(df["BP16_1"]).where(lambda s: s.between(0, 24))
        weekend = to_numeric(df["BP16_2"]).where(lambda s: s.between(0, 24))
        return ((weekday * 5) + (weekend * 2)) / 7

    for col in [
        "BP16_11",
        "BP16_12",
        "BP16_13",
        "BP16_14",
        "BP16_21",
        "BP16_22",
        "BP16_23",
        "BP16_24",
    ]:
        df[col] = to_numeric(df[col])

    def duration_hours(start_h, start_m, end_h, end_m):
        valid = (
            start_h.between(0, 24)
            & start_m.between(0, 59)
            & end_h.between(0, 24)
            & end_m.between(0, 59)
        )
        start_total = (start_h % 24) * 60 + start_m
        end_total = (end_h % 24) * 60 + end_m
        duration = (end_total - start_total) % (24 * 60)
        duration = duration.where(valid)
        duration = duration.where(duration > 0)
        return duration / 60

    weekday = duration_hours(df["BP16_11"], df["BP16_12"], df["BP16_13"], df["BP16_14"])
    weekend = duration_hours(df["BP16_21"], df["BP16_22"], df["BP16_23"], df["BP16_24"])
    return ((weekday * 5) + (weekend * 2)) / 7


def recode_chewing_indicator(df: pd.DataFrame) -> pd.Series:
    bm7 = to_numeric(df["BM7"])
    return np.where(bm7.isin([1, 2]), 1, 0)


def recode(df: pd.DataFrame, year: int) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    out["sex"] = valid_or_nan(df["sex"], [1, 2])
    out["age"] = to_numeric(df["age"])
    out["O_chew_d"] = recode_chewing_indicator(df)
    out["town_t"] = valid_or_nan(df["town_t"], [1, 2])

    educ = valid_or_nan(df["educ"], range(1, 9))
    out["educ_3cat"] = np.where(
        educ.isin([1, 2, 3]),
        1,
        np.where(educ.isin([4, 5]), 2, np.where(educ.isin([6, 7, 8]), 3, np.nan)),
    )

    ho_incm = valid_or_nan(df["ho_incm"], [1, 2, 3, 4])
    out["ho_incm_3cat"] = np.where(
        ho_incm == 1,
        1,
        np.where(ho_incm.isin([2, 3]), 2, np.where(ho_incm == 4, 3, np.nan)),
    )

    marri = to_numeric(df["marri_2"])
    out["spouse_cohab"] = np.where(
        marri == 1,
        1,
        np.where(marri.isin([2, 3, 4]), 0, np.nan),
    )

    out["BM8"] = valid_or_nan(df["BM8"], [1, 2, 3, 4, 5])

    pros_u = valid_or_nan(df["O_PROS_U"], [0, 1, 2, 3, 4, 5])
    pros_l = valid_or_nan(df["O_PROS_L"], [0, 1, 2, 3, 4, 5])
    out["denture_use"] = np.where(
        pros_u.isin([3, 4, 5]) | pros_l.isin([3, 4, 5]),
        1,
        np.where(pros_u.notna() | pros_l.notna(), 0, np.nan),
    )

    o_tc = to_numeric(df["O_TC"]).where(lambda s: s.between(0, 32))
    out["O_TC_cat"] = np.where(
        o_tc == 0,
        0,
        np.where(
            o_tc.between(1, 19),
            1,
            np.where(o_tc.between(20, 27), 2, np.where(o_tc.between(28, 32), 3, np.nan)),
        ),
    )

    out["O_pain"] = valid_or_nan(df["O_pain"], [0, 1])
    out["MO4_00"] = valid_or_nan(df["MO4_00"], [0, 1])
    out["BM14"] = valid_or_nan(df["BM14"], [1, 2, 3])
    out["OR1"] = valid_or_nan(df["OR1"], [1, 2, 3, 4, 5])

    bmi = to_numeric(df["HE_BMI"]).where(lambda s: s.between(10, 80))
    out["bmi_4cat"] = np.where(
        bmi < 18.5,
        1,
        np.where((bmi >= 18.5) & (bmi < 23.0), 2, np.where((bmi >= 23.0) & (bmi < 25.0), 3, np.where(bmi >= 25.0, 4, np.nan))),
    )

    he_hp = to_numeric(df["HE_HP"])
    valid_hp = [1, 2, 3] if year == 2020 else [1, 2, 3, 4]
    yes_hp = [3] if year == 2020 else [4]
    out["htn_yes"] = binary_from_valid(he_hp, yes_hp, [v for v in valid_hp if v not in yes_hp])

    de1 = to_numeric(df["DE1_dg"])
    hba1c = to_numeric(df["HE_DM_HbA1c"])
    out["dm_yes"] = np.where(
        (de1 == 1) | (hba1c == 3),
        1,
        np.where(de1.isin([0]) | hba1c.isin([1, 2]), 0, np.nan),
    )

    out["DI2_dg"] = binary_from_valid(df["DI2_dg"], [1], [0])
    dj4_dg = binary_from_valid(df["DJ4_dg"], [1], [0])
    dn1_dg = binary_from_valid(df["DN1_dg"], [1], [0])

    out["LQ4_00"] = valid_or_nan(df["LQ4_00"], [1, 2])
    out["smoker_yes"] = valid_or_nan(df["sm_presnt"], [0, 1])

    bd1_11 = to_numeric(df["BD1_11"])
    out["alcohol_current"] = np.where(
        bd1_11.isin([1, 2, 8]),
        0,
        np.where(bd1_11.isin([3, 4, 5, 6]), 1, np.nan),
    )

    out["pa_aerobic"] = valid_or_nan(df["pa_aerobic"], [0, 1])

    sleep_hours = map_sleep_hours(df.copy(), year)
    out["sleep_short"] = np.where(
        sleep_hours < 7,
        1,
        np.where(sleep_hours.notna(), 0, np.nan),
    )

    out["BP1"] = valid_or_nan(df["BP1"], [1, 2, 3, 4])

    phq = to_numeric(df["mh_PHQ_S"]).where(lambda s: s.between(0, 27))
    out["depression_phq5"] = np.where(phq >= 5, 1, np.where(phq.notna(), 0, np.nan))
    out["depression_phq10"] = np.where(phq >= 10, 1, np.where(phq.notna(), 0, np.nan))

    return out[ANALYSIS_COLUMNS]


def format_percent(count: int, total: int) -> str:
    if total == 0:
        return "0.0%"
    return f"{(count / total) * 100:.1f}%"


def validate_value_ranges(df: pd.DataFrame):
    allowed = {
        "sex": {1, 2},
        "O_chew_d": {0, 1},
        "town_t": {1, 2},
        "educ_3cat": {1, 2, 3},
        "ho_incm_3cat": {1, 2, 3},
        "spouse_cohab": {0, 1},
        "BM8": {1, 2, 3, 4, 5},
        "denture_use": {0, 1},
        "O_TC_cat": {0, 1, 2, 3},
        "O_pain": {0, 1},
        "MO4_00": {0, 1},
        "BM14": {1, 2, 3},
        "OR1": {1, 2, 3, 4, 5},
        "bmi_4cat": {1, 2, 3, 4},
        "htn_yes": {0, 1},
        "dm_yes": {0, 1},
        "DI2_dg": {0, 1},
        "LQ4_00": {1, 2},
        "smoker_yes": {0, 1},
        "alcohol_current": {0, 1},
        "pa_aerobic": {0, 1},
        "sleep_short": {0, 1},
        "BP1": {1, 2, 3, 4},
        "depression_phq5": {0, 1},
        "depression_phq10": {0, 1},
    }
    issues = []
    for col, valid in allowed.items():
        observed = set(df[col].dropna().unique().tolist())
        invalid = sorted(observed - valid)
        if invalid:
            issues.append((col, invalid))
    return issues


def build_report(raw_counts, analytic_counts, combined, development, validation):
    missing_summary = combined.isna().sum().sort_values(ascending=False)
    top_missing = missing_summary.head(10)
    range_issues = validate_value_ranges(combined)

    report_lines = [
        "# KNHANES Preprocessing Report",
        "",
        "## Requested Deliverables",
        "",
        "- `analysis_all_years.csv`: 2020 + 2022 + 2024 analytic sample",
        "- `analysis_development_2020_2022.csv`: 2020 + 2022 only",
        "- `analysis_validation_2024.csv`: 2024 only",
        "- Inclusion criteria: `age >= 65` only",
        "- `O_chew_d` is a model input variable, not a restriction variable",
        "- Removed variables: `D_1_1`, `chronic_count`",
        "",
        "## Requirement Check",
        "",
        "- Included only participants aged 65 years or older: Yes",
        "- Did not restrict to chewing difficulty only: Yes",
        "- Rebuilt `O_chew_d` from `BM7`: Yes",
        "- Created outcomes `depression_phq5` and `depression_phq10`: Yes",
        "- Created integrated, development, and validation datasets: Yes",
        "- Validation set uses 2024 only: Yes",
        "- Development set uses 2020 and 2022 only: Yes",
        "- Value-range validation for recoded categorical variables passed: Yes" if not range_issues else "- Value-range validation for recoded categorical variables passed: No",
        "",
        "## O_chew_d Definition Applied",
        "",
        "- Source variable: `BM7`",
        "- `O_chew_d = 1` if `BM7` is `1` (very uncomfortable) or `2` (uncomfortable)",
        "- `O_chew_d = 0` otherwise, including `3`, `4`, `5`, and special codes per user instruction",
        "",
        "## Source Variables Used",
        "",
        "- `smoker_yes`: used `sm_presnt` because it is the KNHANES current smoking indicator in these files.",
        "- `sleep_short`: used sleep-duration variables, not `BP5`.",
        "- 2020/2022 sleep hours: weighted average of `BP16_1` (weekday) and `BP16_2` (weekend).",
        "- 2024 sleep hours: calculated from `BP16_11`-`BP16_24` bedtime/wake-time fields, then converted to a weighted weekly average.",
        "- Nonresponse codes were treated as missing for most variables, except `O_chew_d`, which follows the user-specified BM7 recoding rule.",
        "",
        "## Sample Size Flow",
        "",
        "| Year | Raw rows | Analytic rows | Retained |",
        "| --- | ---: | ---: | ---: |",
    ]

    for year in [2020, 2022, 2024]:
        report_lines.append(
            f"| {year} | {raw_counts[year]:,} | {analytic_counts[year]:,} | {format_percent(analytic_counts[year], raw_counts[year])} |"
        )

    report_lines.extend(
        [
            "",
            "## Output Shapes",
            "",
            f"- Combined: `{combined.shape[0]:,}` rows x `{combined.shape[1]}` columns",
            f"- Development: `{development.shape[0]:,}` rows x `{development.shape[1]}` columns",
            f"- Validation: `{validation.shape[0]:,}` rows x `{validation.shape[1]}` columns",
            "",
            "## Validation Summary",
            "",
            f"- Combined `age` range: `{combined['age'].min()}` to `{combined['age'].max()}`",
            f"- Combined `O_chew_d` distribution: `{combined['O_chew_d'].value_counts(dropna=False).to_dict()}`",
            "",
            "## Top Missingness in Combined Dataset",
            "",
            "| Variable | Missing n | Missing % |",
            "| --- | ---: | ---: |",
        ]
    )

    if range_issues:
        report_lines.extend(["", "## Value Range Issues", ""])
        for col, invalid in range_issues:
            report_lines.append(f"- `{col}`: invalid values `{invalid}`")

    for col, miss_n in top_missing.items():
        report_lines.append(f"| {col} | {miss_n:,} | {format_percent(int(miss_n), len(combined))} |")

    report_lines.extend(
        [
            "",
            "## Final Variables",
            "",
            ", ".join(combined.columns.tolist()),
            "",
        ]
    )

    return "\n".join(report_lines)


def main():
    raw_counts = {}
    analytic_dfs = {}
    analytic_counts = {}

    for year, path in FILES.items():
        df = pd.read_csv(path, low_memory=False)
        raw_counts[year] = len(df)

        analytic_df = df[to_numeric(df["age"]) >= 65].copy()
        analytic_dfs[year] = analytic_df
        analytic_counts[year] = len(analytic_df)

    recoded = {year: recode(df, year) for year, df in analytic_dfs.items()}

    combined = pd.concat([recoded[2020], recoded[2022], recoded[2024]], ignore_index=True)
    development = pd.concat([recoded[2020], recoded[2022]], ignore_index=True)
    validation = recoded[2024].copy()

    combined.to_csv(OUTPUT_FILES["combined"], index=False, encoding="utf-8-sig")
    development.to_csv(OUTPUT_FILES["development"], index=False, encoding="utf-8-sig")
    validation.to_csv(OUTPUT_FILES["validation"], index=False, encoding="utf-8-sig")

    report = build_report(raw_counts, analytic_counts, combined, development, validation)
    with open(OUTPUT_FILES["report"], "w", encoding="utf-8") as f:
        f.write(report)

    print("Created files:")
    for name, path in OUTPUT_FILES.items():
        print(f"- {name}: {path}")
    print()
    print(f"Combined shape: {combined.shape}")
    print(f"Development shape: {development.shape}")
    print(f"Validation shape: {validation.shape}")


if __name__ == "__main__":
    main()
