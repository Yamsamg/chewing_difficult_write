# Paper Writing Prompt Guide

## 1. Recommended Upload Materials for the ChatGPT Project

The following files should be uploaded to the ChatGPT project before manuscript drafting starts.

### A. Core study documents

- [explain_model_build.md](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/explain_model_build.md)
- [preprocessing_summary.md](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/preprocessing_summary.md)
- [analysis_development_2020_2022.csv](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/analysis_development_2020_2022.csv)
- [analysis_validation_2024.csv](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/analysis_validation_2024.csv)

### B. Main model result files

- [ml_experiment_report.md](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/ml_experiment_report.md)
- [leakage_prevention_report.md](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/leakage_prevention_report.md)
- [visual_result_summary.md](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/visual_result_summary.md)

### C. PHQ-9 >= 5 result files

- [best_imbalance_and_params.csv](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/depression_phq5/tables/best_imbalance_and_params.csv)
- [validation_performance.csv](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/depression_phq5/tables/validation_performance.csv)
- [best_model_variable_importance.csv](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/depression_phq5/tables/best_model_variable_importance.csv)
- [o_chew_d_variable_rank_summary.csv](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/depression_phq5/tables/o_chew_d_variable_rank_summary.csv)
- [validation_model_comparison.png](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/depression_phq5/figures/validation_model_comparison.png)
- [best_model_variable_importance.png](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/depression_phq5/figures/best_model_variable_importance.png)

### D. PHQ-9 >= 10 result files

- [best_imbalance_and_params.csv](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/depression_phq10/tables/best_imbalance_and_params.csv)
- [validation_performance.csv](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/depression_phq10/tables/validation_performance.csv)
- [best_model_variable_importance.csv](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/depression_phq10/tables/best_model_variable_importance.csv)
- [o_chew_d_variable_rank_summary.csv](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/depression_phq10/tables/o_chew_d_variable_rank_summary.csv)
- [validation_model_comparison.png](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/depression_phq10/figures/validation_model_comparison.png)
- [best_model_variable_importance.png](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/model_results/depression_phq10/figures/best_model_variable_importance.png)

### E. Methods / reproducibility support

- [preprocess_knhanes.py](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/preprocess_knhanes.py)
- [run_ml_experiments.py](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/run_ml_experiments.py)
- [aggregate_variable_importance.py](C:/codex/chewing_model_v3_no_subjective_health_no_chronic_count/aggregate_variable_importance.py)

### F. Reference materials that should also be uploaded

- The five local reference PDFs: `1.pdf`, `2.pdf`, `3.pdf`, `4.pdf`, `5.pdf`
- PDFs of all additional SCI references that will actually be cited
- A simple reference list file containing: title, journal, year, PMID, DOI, and 1-2 lines about why each paper is relevant
- BMC Oral Health author guideline notes or PDF
- Any ethics approval number, IRB text, funding text, and data availability wording if already decided

## 2. Important Local Check

The files named `1.pdf` to `5.pdf` were **not found in the current `C:\codex` workspace** during the latest check. If those papers will be used, they should be uploaded into the ChatGPT project manually.

## 3. Title Direction

The old title should not be used because the current model was built on older adults overall, not only older adults with chewing difficulty.

Recommended title directions:

1. Development and Validation of a Machine-Learning-Based Risk Prediction Model for Depression in Older Adults: Evidence from the Korea National Health and Nutrition Examination Survey
2. Development and Validation of Machine-Learning Models for Predicting Depression in Older Adults: The Role of Chewing Difficulty in KNHANES
3. Machine-Learning-Based Prediction of Depression in Older Adults Using Oral and General Health Indicators: Development and Validation with KNHANES Data

## 4. Core Writing Rules for the ChatGPT Project

The following rules should be pasted into the project instructions.

### Project instruction block

Write the manuscript for submission to **BMC Oral Health**.

Use only **SCI-indexed references that are verifiable in PubMed**. Do not use non-SCI references. Do not use unverifiable references. Do not fabricate or guess citations. If a citation is uncertain, do not use it.

Use **third-person academic writing only**. Do not use pronouns such as "we," "they," "their," "our," or similar author-centered pronouns. Use expressions such as "The present study," "This study," "The authors," "The model," and "The results."

Maintain a formal, objective, academic tone.

Whenever references are cited in the text, place the citation at the end of the sentence using bracketed numbering such as [1], [2], [1,2], or [1-3].

For every section, write the **English version first**, then insert a line containing only `---`, then provide the **Korean translation** immediately below.

Work on **one section at a time only**. After one section is completed, wait for feedback before revising or moving to the next section.

Target sections only:
- Methods
- Results
- Discussion
- Conclusion
- References
- Abstract at the very end

Use BMC Oral Health style and structure as closely as possible for a research article.

When similar published papers are needed for tone or structure, prioritize **BMC Oral Health papers** and other **SCI papers indexed in PubMed** that are methodologically similar to machine-learning model development and validation studies.

## 5. Recommended Writing Order

The recommended section order is:

1. Methods
2. Results
3. Discussion
4. Conclusion
5. References
6. Abstract

This order is recommended because the methods and results are already fixed by the analysis outputs, and the abstract should be written only after the full manuscript text is stable.

## 6. Recommended First Prompt for the ChatGPT Project

Use the following prompt when starting manuscript drafting.

### Start prompt

Draft the **Methods** section for a BMC Oral Health manuscript based only on the uploaded project files.

Requirements:
- Use only evidence and study details that are explicitly available in the uploaded files.
- Use only SCI references that are verifiable in PubMed.
- Prefer BMC Oral Health and PubMed-indexed machine-learning development/validation papers that are structurally similar.
- Use third-person academic writing only.
- Do not use "we," "they," "their," or similar pronouns.
- Use in-text citations in the form [1], [2], [1-3].
- Write the English version first.
- Then write `---` on a separate line.
- Then provide the Korean translation.
- Do not write any section other than Methods.
- If reference support is uncertain, state that the sentence should remain uncited rather than inventing a citation.

## 7. Recommended Prompt Template for Each Section

### Generic section prompt

Draft the **[SECTION NAME]** section for the manuscript using only the uploaded files and PubMed-verifiable SCI references.

Requirements:
- Journal target: BMC Oral Health
- Use third-person academic writing only
- Do not use "we," "they," "their," or similar pronouns
- Use formal and objective scientific tone
- Use in-text citations as [1], [2], [1,2], or [1-3]
- English first
- Then `---`
- Then Korean translation
- Write only this one section
- Do not invent references
- If a citation is uncertain, do not use it
- If wording depends on journal style, prefer BMC Oral Health conventions

## 8. Section-Specific Notes

### Methods

The Methods section should cover:
- study design and data source
- participant selection
- predictor definitions
- outcome definitions
- missing-data handling
- leakage-free pipeline design
- class imbalance comparison
- candidate models
- hyperparameter tuning
- internal validation using stratified 5-fold CV
- temporal external validation using 2024 data
- evaluation metrics
- variable importance aggregation at the original-variable level

### Results

The Results section should cover:
- sample sizes for development and validation sets
- model comparison in development
- model-specific best imbalance strategy selection
- final validation results
- which model was finally superior for each outcome
- where `O_chew_d` ranked among predictors in variable-level importance

### Discussion

The Discussion section should cover:
- interpretation of model performance
- interpretation of the contribution of chewing difficulty
- comparison with prior literature on chewing difficulty and depression
- comparison with similar ML prediction studies
- strengths
- limitations
- implications for screening and oral health practice

### Conclusion

The Conclusion section should be brief and should summarize:
- the main finding
- the role of chewing difficulty
- the practical meaning of the validated model

### References

The References section should include only papers that are actually cited in the manuscript and verified through PubMed.

### Abstract

The Abstract should be written last and should follow BMC Oral Health structure:
- Background
- Methods
- Results
- Conclusions

Do not include references in the abstract.

## 9. Suggested Supporting Reference Categories

The ChatGPT project should ideally contain at least 3 reference groups.

1. Oral health and depression association papers
- chewing difficulty and depression in older adults
- KNHANES-based chewing difficulty and depression papers

2. Similar machine-learning development and validation papers
- BMC Oral Health machine-learning prediction studies
- PubMed-indexed oral health prediction model papers with development/validation structure

3. Reporting and methodology papers
- prediction model reporting guidance
- imputation / leakage / validation / imbalance handling references when needed

## 10. Verified Useful Starting Sources

The following sources were verified during the current session and are reasonable starting points.

- BMC Oral Health research article guideline: https://bmcoralhealth.biomedcentral.com/submission-guidelines/preparing-your-manuscript/research-article
- BMC Oral Health general manuscript preparation page: https://bmcoralhealth.biomedcentral.com/submission-guidelines/preparing-your-manuscript
- PubMed: Association Between Chewing Difficulty and Symptoms of Depression in Adults: Results from the Korea National Health and Nutrition Examination Survey: https://pubmed.ncbi.nlm.nih.gov/27874179/
- PubMed: Chewing problems are associated with depression in the elderly: results from the InCHIANTI study: https://pubmed.ncbi.nlm.nih.gov/23852611/
- BMC Oral Health: Development and validation of machine learning-based risk prediction models of oral squamous cell carcinoma using salivary autoantibody biomarkers: https://bmcoralhealth.biomedcentral.com/articles/10.1186/s12903-022-02607-2
- PubMed: Development of a Predictive Model for Chewing Difficulty Using EuroQol-5 Dimension Among Korean Older Adults: https://pubmed.ncbi.nlm.nih.gov/39497284/

## 11. Practical Warning

The manuscript drafting model should never infer reference details from memory alone. Every citation used in the paper should be checked against PubMed or against an uploaded full-text/PDF source before insertion.
