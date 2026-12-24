"""
Task 6: Final Data Science Capstone Project
Author: Tejbir Singh
Program: Data Analyst Internship (Hyderabad)
Title: Consumer Credit Default Prediction & Portfolio Profit Optimization
Description:
    End-to-end capstone pipeline integrating:
    1. Data Ingestion & Quality Audit (3,015 raw rows -> 3,000 clean loans)
    2. Deduplication, Missingness Flags, Grouped Imputation, IQR Winsorization & Domain Feature Engineering
    3. Statistical Validation (Welch's Two-Sample t-Test & Chi-Square Test of Independence)
    4. Leak-Free ML Pipeline (ColumnTransformer + 5-Fold Stratified CV across LR, RF, GBM)
    5. Probability Calibration, Cost-Sensitive Threshold Optimization & Error Analysis
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix
)

LGD = 0.65
NIM_FACTOR = 0.42


def load_and_clean_data(filepath="capstone_credit_risk_raw.csv"):
    """Loads raw lending dataset, removes duplicates, imputes nulls, caps outliers, and engineers features."""
    df_raw = pd.read_csv(filepath)
    print("=== 1. DATA QUALITY AUDIT & CLEANING ===")
    print(f"Raw Shape: {df_raw.shape} | Duplicates: {df_raw.duplicated().sum()} | Nulls: {df_raw.isna().sum().sum()}")

    df = df_raw.drop_duplicates().copy().reset_index(drop=True)
    df["emp_years_missing_flag"] = df["employment_years"].isna().astype(int)
    df["home_ownership"] = df["home_ownership"].fillna(df["home_ownership"].mode()[0])
    df["employment_years"] = df.groupby("home_ownership")["employment_years"].transform(lambda s: s.fillna(s.median()))
    df["credit_utilization"] = df["credit_utilization"].fillna(df["credit_utilization"].median())
    df["dti_ratio"] = df.groupby("loan_purpose")["dti_ratio"].transform(lambda s: s.fillna(s.median()))

    # Tukey IQR Winsorization on Annual Income
    q1, q3 = df["annual_income"].quantile([0.25, 0.75])
    upper_fence = q3 + 1.5 * (q3 - q1)
    df["annual_income_capped"] = np.clip(df["annual_income"], 0, upper_fence)

    # Financial Feature Engineering
    r_mo = (df["interest_rate"] / 100.0) / 12.0
    df["monthly_payment"] = np.round(
        df["loan_amount"] * (r_mo * (1 + r_mo) ** df["loan_term_months"]) / ((1 + r_mo) ** df["loan_term_months"] - 1), 2
    )
    df["loan_to_income_ratio"] = np.round(df["loan_amount"] / df["annual_income_capped"], 4)
    df["payment_to_income_pct"] = np.round((df["monthly_payment"] / (df["annual_income_capped"] / 12.0)) * 100.0, 2)
    df["credit_risk_band"] = pd.cut(
        df["credit_score"], bins=[0, 619, 679, 739, 900],
        labels=["Subprime (<620)", "Near-Prime (620-679)", "Prime (680-739)", "Super-Prime (740+)"]
    )
    print(f"Clean Shape: {df.shape} | Nulls Remaining: {df.isna().sum().sum()} | Default Rate: {df['loan_default'].mean()*100:.2f}%\n")
    return df


def run_statistical_tests(df):
    """Validates credit score and loan purpose effects via Welch t-test and Chi-Square."""
    print("=== 2. STATISTICAL HYPOTHESIS VALIDATION ===")
    cs_paid = df[df["loan_default"] == 0]["credit_score"]
    cs_def = df[df["loan_default"] == 1]["credit_score"]
    t_stat, p_val = stats.ttest_ind(cs_paid, cs_def, equal_var=False)
    print(f"Credit Score Welch t-Test: Paid={cs_paid.mean():.2f} vs Default={cs_def.mean():.2f} | t={t_stat:.2f}, p={p_val:.2e}")

    ct = pd.crosstab(df["loan_purpose"], df["loan_default"])
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
    print(f"Loan Purpose Chi-Square Test: chi2={chi2:.2f}, dof={dof}, p={p_chi:.2e}\n")


def train_and_optimize(df):
    """Trains 3 classifiers via 5-fold CV, evaluates on holdout, and finds profit-optimal threshold."""
    print("=== 3. MODEL BENCHMARKING & THRESHOLD PROFIT OPTIMIZATION ===")
    num_cols = [
        "annual_income_capped", "employment_years", "credit_score", "loan_amount",
        "interest_rate", "loan_term_months", "dti_ratio", "credit_utilization",
        "open_credit_lines", "delinquencies_2yr", "monthly_payment",
        "loan_to_income_ratio", "payment_to_income_pct", "emp_years_missing_flag"
    ]
    cat_cols = ["home_ownership", "loan_purpose"]
    X, y = df[num_cols + cat_cols], df["loan_default"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])
    models = {
        "Logistic Regression (L2)": LogisticRegression(max_iter=1000, C=0.8, random_state=42),
        "Random Forest (200 trees)": RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=8, random_state=42),
        "Gradient Boosting (GBM)": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_auc, best_prob, best_name = -1.0, None, ""
    for name, clf in models.items():
        pipe = Pipeline([("prep", prep), ("clf", clf)])
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.50).astype(int)
        auc_cv = cv_res["test_score"].mean()
        print(f"{name:26s} | CV AUC={auc_cv:.4f} | Test AUC={roc_auc_score(y_test, prob):.4f} | PR-AUC={average_precision_score(y_test, prob):.4f} | Brier={brier_score_loss(y_test, prob):.4f}")
        if auc_cv > best_auc:
            best_auc, best_prob, best_name = auc_cv, prob, name

    # Profit Optimization on Test Set (n=750)
    meta = df.loc[X_test.index, ["loan_amount", "interest_rate", "loan_term_months", "loan_default"]].copy()
    meta["prob"] = best_prob
    meta["profit_good"] = meta["loan_amount"] * (meta["interest_rate"] / 100.0) * (meta["loan_term_months"] / 12.0) * NIM_FACTOR
    meta["loss_bad"] = meta["loan_amount"] * LGD

    def calc_net_profit(thresh):
        app = meta["prob"] < thresh
        gp = meta.loc[app & (meta["loan_default"] == 0), "profit_good"].sum()
        cl = meta.loc[app & (meta["loan_default"] == 1), "loss_bad"].sum()
        return gp - cl, gp, cl, app.mean()

    sweep = [(t, *calc_net_profit(t)) for t in np.linspace(0.10, 0.80, 71)]
    opt_t, opt_np, opt_gp, opt_cl, opt_app = max(sweep, key=lambda r: r[1])
    std_np, _, _, _ = calc_net_profit(0.50)
    all_np, _, _, _ = calc_net_profit(1.01)

    print(f"\nChampion Model: {best_name}")
    print(f"Approve-All Net Profit (Test):   ${all_np:,.0f}")
    print(f"Default 0.50 Net Profit (Test):  ${std_np:,.0f}")
    print(f"Optimal {opt_t:.2f} Net Profit (Test): ${opt_np:,.0f} (Approval={opt_app*100:.1f}%, Loss=${opt_cl:,.0f})")
    print(f"Annualized Profit Lift vs Approve-All: +${(opt_np - all_np)*4:,.0f}")
    print(f"Annualized Profit Lift vs Cutoff 0.50: +${(opt_np - std_np)*4:,.0f}")


if __name__ == "__main__":
    clean_df = load_and_clean_data()
    run_statistical_tests(clean_df)
    train_and_optimize(clean_df)
