import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

df = pd.read_csv("../data/processed/model_features_2022.csv")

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

y_full = df["default_flag"]

# ---------- Model A: all 4 variables (baseline, same as before) ----------
vars_full = ["credit_score_woe", "orig_ltv_woe", "orig_dti_woe", "stress_test_pass"]
X_full = df[vars_full]
valid_full = X_full.notnull().all(axis=1)

model_full = LogisticRegression()
model_full.fit(X_full[valid_full], y_full[valid_full])
pred_full = model_full.predict_proba(X_full[valid_full])[:, 1]
auc_full = roc_auc_score(y_full[valid_full], pred_full)

# ---------- Model B: drop stress_test_pass ----------
vars_reduced = ["credit_score_woe", "orig_ltv_woe", "orig_dti_woe"]
X_reduced = df[vars_reduced]
valid_reduced = X_reduced.notnull().all(axis=1)

model_reduced = LogisticRegression()
model_reduced.fit(X_reduced[valid_reduced], y_full[valid_reduced])
pred_reduced = model_reduced.predict_proba(X_reduced[valid_reduced])[:, 1]
auc_reduced = roc_auc_score(y_full[valid_reduced], pred_reduced)

# ---------- Compare ----------
print("========== Ablation Test: Effect of removing stress_test_pass ==========")
print(f"AUC with stress_test_pass (Model A, full):    {auc_full:.4f}")
print(f"AUC without stress_test_pass (Model B, reduced): {auc_reduced:.4f}")
print(f"Difference: {auc_full - auc_reduced:.4f}")