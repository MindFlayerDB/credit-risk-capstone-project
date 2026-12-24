# Final Data Science Capstone: Credit Default Risk & Portfolio Profit Optimization (Task 6)

**Author:** Tejbir Singh  
**Program:** Data Analyst Internship (Hyderabad) — Task 6 (Final Capstone)  
**Tech Stack:** Python, Pandas, NumPy, SciPy, Scikit-Learn, Matplotlib, Seaborn

## Executive Overview
An end-to-end Data Science capstone addressing asymmetric credit underwriting losses across a **$53.94M** consumer lending portfolio (`3,000` loans, `20.23%` baseline default rate). The project integrates data quality remediation, domain feature engineering, statistical hypothesis proofs, 5-fold cross-validated machine learning pipelines, probability calibration, cohort error analysis, and cost-sensitive decision threshold optimization.

## Key Quantitative Results
* **Data Quality & Cleaning:** `3,015` raw rows → `3,000` clean loans (`15` duplicates removed, `366` nulls imputed with cohort medians + missingness flag, `114` income outliers Winsorized at `$150.7K` cutting skewness by **87.5%**: `+6.49` → `+0.81`).
* **Statistical Validation:**
  * **Credit Score (Welch's t-Test):** Paid `696.20` vs. Default `642.49` (**t = 23.08**, **p = 6.14e-94**); Subprime (`<620`) defaults at `55.41%` vs. Super-Prime (`740+`) at `3.59%`.
  * **Loan Purpose (Chi-Square):** **χ² = 32.06**, `dof = 4`, **p = 1.86e-06** (Small Business highest at `28.84%`).
* **Model Benchmarking (5-Fold Stratified CV & 750-Loan Test Set):**
  * **Champion — Logistic Regression (L2):** CV AUC = **0.8528 ± 0.0211**, Test AUC = **0.8373**, PR-AUC = **0.6069**, Brier = **0.1177**.
  * **Gradient Boosting (GBM):** CV AUC = `0.8314`, Test AUC = `0.8278`, PR-AUC = `0.5922`, Brier = `0.1192`.
  * **Random Forest (200 trees):** CV AUC = `0.8319`, Test AUC = `0.8165`, PR-AUC = `0.5566`, Brier = `0.1246`.
* **Profit-Optimal Decision Threshold (`p ≥ 0.27` vs. `0.50`):**
  * Cuts test credit losses by **41.9%** (`$992.7K` → `$576.9K`) and boosts Recall from `39.5%` → `64.5%` (`F1: 0.496 → 0.570`).
  * Delivers **+$2,685,717** annualized net profit lift vs. Approve-All (**+$507,264** vs. default `0.50` threshold).

## Visual Dashboards

### 1. Data Preprocessing & Exploratory Diagnostics
![EDA and Preprocessing Diagnostics](task6_eda_preprocessing_dashboard.png)

### 2. Model Benchmarking, ROC/PR Curves & Calibration
![Model Evaluation Dashboard](task6_model_evaluation_dashboard.png)

### 3. Error Analysis & Profit-Optimal Thresholding
![Error Analysis and Profit Optimization](task6_error_profit_optimization_dashboard.png)

## Repository Structure

```text
├── task6_capstone_credit_risk.py                     # End-to-end Python pipeline
├── task6_capstone_credit_risk.ipynb                  # Interactive Jupyter Notebook
├── capstone_credit_risk_raw.csv                      # Raw consumer lending dataset (3,015 rows)
├── Task6_Capstone_Presentation_Tejbir_Singh.pptx     # 10-slide executive presentation deck
├── task6_requirements.txt                            # Python dependencies
├── task6_eda_preprocessing_dashboard.png             # 4-panel EDA & cleaning dashboard
├── task6_model_evaluation_dashboard.png              # 4-panel ROC/PR/calibration dashboard
├── task6_error_profit_optimization_dashboard.png     # 4-panel error & profit optimization dashboard
└── README.md                                         # Capstone documentation
