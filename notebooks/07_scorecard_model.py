import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# ---------- 1. Load data ----------
df = pd.read_csv("../data/processed/model_features_2022.csv")

# ---------- 2. Recreate bins for each variable (same cutoffs as before) ----------
df["credit_score_bin"] = pd.cut(
    df["credit_score"],
    bins=[0, 650, 700, 750, 800, 900],
    labels=["<650", "650-700", "700-750", "750-800", "800+"]
)

df["orig_ltv_bin"] = pd.cut(
    df["orig_ltv"],
    bins=[0, 65, 80, 95, 999],
    labels=["<65", "65-80", "80-95", "95+"]
)

df["orig_dti_bin"] = pd.cut(
    df["orig_dti"],
    bins=[0, 30, 36, 43, 999],
    labels=["<30", "30-36", "36-43", "43+"]
)

# ---------- 3. Function to compute WOE mapping for a binned variable ----------
def calc_woe_mapping(dataframe, bin_column, target_column="default_flag"):
    grouped = dataframe.groupby(bin_column, observed=True)[target_column].agg(
        total="count", bad="sum"
    )
    grouped["good"] = grouped["total"] - grouped["bad"]

    total_good = grouped["good"].sum()
    total_bad = grouped["bad"].sum()

    grouped["good_dist"] = grouped["good"] / total_good
    grouped["bad_dist"] = grouped["bad"] / total_bad
    grouped["woe"] = np.log(grouped["good_dist"] / grouped["bad_dist"])

    # Return just the mapping: bin label -> woe value
    return grouped["woe"].to_dict()

# ---------- 4. Apply WOE mapping to create new columns ----------
credit_score_woe_map = calc_woe_mapping(df, "credit_score_bin")
orig_ltv_woe_map = calc_woe_mapping(df, "orig_ltv_bin")
orig_dti_woe_map = calc_woe_mapping(df, "orig_dti_bin")

df["credit_score_woe"] = df["credit_score_bin"].map(credit_score_woe_map)
df["orig_ltv_woe"] = df["orig_ltv_bin"].map(orig_ltv_woe_map)
df["orig_dti_woe"] = df["orig_dti_bin"].map(orig_dti_woe_map)

# stress_test_pass is already binary, no WOE conversion needed — use as-is

# ---------- 5. Build the modeling dataset ----------
model_vars = ["credit_score_woe", "orig_ltv_woe", "orig_dti_woe", "stress_test_pass"]
X = df[model_vars]
y = df["default_flag"]

# Drop any rows with missing values (e.g. the 8 missing credit scores from earlier)
valid_rows = X.notnull().all(axis=1)
X = X[valid_rows]
y = y[valid_rows]

print(f"Modeling on {len(X)} loans (dropped {(~valid_rows).sum()} rows with missing values)")

# ---------- 6. Fit logistic regression ----------
model = LogisticRegression()
model.fit(X, y)

# ---------- 7. Show coefficients ----------
print("\n========== Logistic Regression Coefficients ==========")
for var, coef in zip(model_vars, model.coef_[0]):
    print(f"{var}: {coef:.4f}")
print(f"Intercept: {model.intercept_[0]:.4f}")

# ---------- 8. Evaluate model performance ----------
predicted_prob = model.predict_proba(X)[:, 1]
auc = roc_auc_score(y, predicted_prob)
print(f"\nAUC-ROC: {auc:.4f}")

# ---------- 9. Save predictions back for later use ----------
df.loc[valid_rows, "logistic_pd"] = predicted_prob
df.to_csv("../data/processed/model_features_with_predictions.csv", index=False)
print("\nSaved predictions to data/processed/model_features_with_predictions.csv")