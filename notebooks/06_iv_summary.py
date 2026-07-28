import pandas as pd
import numpy as np

# ---------- 1. Load the feature table ----------
df = pd.read_csv("../data/processed/model_features_2022.csv")

# ---------- 2. Define a reusable function that computes WOE/IV for any binned variable ----------
def calc_woe_iv(dataframe, bin_column, target_column="default_flag"):
    grouped = dataframe.groupby(bin_column, observed=True)[target_column].agg(
        total="count",
        bad="sum"
    )
    grouped["good"] = grouped["total"] - grouped["bad"]

    total_good = grouped["good"].sum()
    total_bad = grouped["bad"].sum()

    grouped["good_dist"] = grouped["good"] / total_good
    grouped["bad_dist"] = grouped["bad"] / total_bad

    grouped["woe"] = np.log(grouped["good_dist"] / grouped["bad_dist"])
    grouped["iv_contribution"] = (grouped["good_dist"] - grouped["bad_dist"]) * grouped["woe"]

    total_iv = grouped["iv_contribution"].sum()
    return grouped, total_iv

# ---------- 3. Create bins for each variable we want to test ----------

# credit_score
df["credit_score_bin"] = pd.cut(
    df["credit_score"],
    bins=[0, 650, 700, 750, 800, 900],
    labels=["<650", "650-700", "700-750", "750-800", "800+"]
)

# orig_ltv
df["orig_ltv_bin"] = pd.cut(
    df["orig_ltv"],
    bins=[0, 65, 80, 95, 999],
    labels=["<65", "65-80", "80-95", "95+"]
)

# orig_dti (this is our TDS_approx)
df["orig_dti_bin"] = pd.cut(
    df["orig_dti"],
    bins=[0, 30, 36, 43, 999],
    labels=["<30", "30-36", "36-43", "43+"]
)

# stress_test_pass is already binary (0/1), no binning needed — use it directly

# ---------- 4. Run the function on each variable and collect results ----------
results = []

for bin_col, var_name in [
    ("credit_score_bin", "credit_score"),
    ("orig_ltv_bin", "orig_ltv"),
    ("orig_dti_bin", "orig_dti"),
    ("stress_test_pass", "stress_test_pass"),
]:
    table, iv = calc_woe_iv(df, bin_col)
    print(f"\n========== {var_name} ==========")
    print(table)
    results.append({"variable": var_name, "IV": round(iv, 4)})

# ---------- 5. Print final summary table, sorted by IV descending ----------
summary_df = pd.DataFrame(results).sort_values("IV", ascending=False)

def iv_strength(iv):
    if iv < 0.02:
        return "Not useful"
    elif iv < 0.1:
        return "Weak"
    elif iv < 0.3:
        return "Medium"
    elif iv < 0.5:
        return "Strong"
    else:
        return "Suspiciously strong (check leakage)"

summary_df["strength"] = summary_df["IV"].apply(iv_strength)

print("\n\n========== FINAL IV SUMMARY (sorted) ==========")
print(summary_df.to_string(index=False))