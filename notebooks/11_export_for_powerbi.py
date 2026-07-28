import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# ---------- 1. Load base data ----------
df = pd.read_csv("../data/processed/model_features_2022.csv")

# ---------- 2. Recreate WOE features for the logistic regression model ----------
df["credit_score_bin"] = pd.cut(
    df["credit_score"], bins=[0, 650, 700, 750, 800, 900],
    labels=["<650", "650-700", "700-750", "750-800", "800+"]
)
df["orig_ltv_bin"] = pd.cut(
    df["orig_ltv"], bins=[0, 65, 80, 95, 999],
    labels=["<65", "65-80", "80-95", "95+"]
)
df["orig_dti_bin"] = pd.cut(
    df["orig_dti"], bins=[0, 30, 36, 43, 999],
    labels=["<30", "30-36", "36-43", "43+"]
)

def calc_woe_mapping(dataframe, bin_column, target_column="default_flag"):
    grouped = dataframe.groupby(bin_column, observed=True)[target_column].agg(total="count", bad="sum")
    grouped["good"] = grouped["total"] - grouped["bad"]
    total_good = grouped["good"].sum()
    total_bad = grouped["bad"].sum()
    grouped["good_dist"] = grouped["good"] / total_good
    grouped["bad_dist"] = grouped["bad"] / total_bad
    grouped["woe"] = np.log(grouped["good_dist"] / grouped["bad_dist"])
    return grouped["woe"].to_dict()

df["credit_score_woe"] = df["credit_score_bin"].map(calc_woe_mapping(df, "credit_score_bin"))
df["orig_ltv_woe"] = df["orig_ltv_bin"].map(calc_woe_mapping(df, "orig_ltv_bin"))
df["orig_dti_woe"] = df["orig_dti_bin"].map(calc_woe_mapping(df, "orig_dti_bin"))

valid_rows = df[["credit_score_woe", "orig_ltv_woe", "orig_dti_woe", "stress_test_pass"]].notnull().all(axis=1)

# ---------- 3. Fit logistic regression (scorecard model) on WOE features ----------
logit_vars = ["credit_score_woe", "orig_ltv_woe", "orig_dti_woe", "stress_test_pass"]
logit_model = LogisticRegression()
logit_model.fit(df.loc[valid_rows, logit_vars], df.loc[valid_rows, "default_flag"])
df.loc[valid_rows, "logistic_pd"] = logit_model.predict_proba(df.loc[valid_rows, logit_vars])[:, 1]

# ---------- 4. Fit XGBoost on raw features ----------
xgb_vars = ["credit_score", "orig_ltv", "orig_dti", "stress_test_pass"]
n_bad = df.loc[valid_rows, "default_flag"].sum()
n_good = valid_rows.sum() - n_bad
scale_pos_weight = n_good / n_bad

xgb_model = XGBClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.05,
    scale_pos_weight=scale_pos_weight, eval_metric="auc", random_state=42
)
xgb_model.fit(df.loc[valid_rows, xgb_vars], df.loc[valid_rows, "default_flag"])
df.loc[valid_rows, "xgboost_pd"] = xgb_model.predict_proba(df.loc[valid_rows, xgb_vars])[:, 1]

# ---------- 5. Select and rename columns for a clean Power BI-friendly export ----------
export_cols = {
    "loan_sequence_number": "LoanID",
    "credit_score": "CreditScore",
    "orig_ltv": "LTV",
    "orig_dti": "TDS_Approx",
    "orig_upb": "LoanAmount",
    "orig_interest_rate": "InterestRate",
    "property_state": "State",
    "loan_purpose": "LoanPurpose",
    "property_type": "PropertyType",
    "ltv_tier": "RiskTier",
    "stress_test_pass": "StressTestPass",
    "default_flag": "ActualDefault",
    "logistic_pd": "Logistic_PD",
    "xgboost_pd": "XGBoost_PD",
}

export_df = df[list(export_cols.keys())].rename(columns=export_cols)

# ---------- 6. Add a rank column for the "Top Risk Watchlist" page (based on XGBoost PD) ----------
export_df["RiskRank"] = export_df["XGBoost_PD"].rank(ascending=False, method="min")

export_df.to_csv("../outputs/powerbi_loan_data.csv", index=False)
print(f"Exported {len(export_df)} rows to outputs/powerbi_loan_data.csv")
print("\nColumn preview:")
print(export_df.head())