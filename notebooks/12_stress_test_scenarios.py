import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

# ---------- 1. Load data and rebuild the logistic regression scorecard model ----------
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

credit_score_woe_map = calc_woe_mapping(df, "credit_score_bin")
orig_ltv_woe_map = calc_woe_mapping(df, "orig_ltv_bin")

df["credit_score_woe"] = df["credit_score_bin"].map(credit_score_woe_map)
df["orig_ltv_woe"] = df["orig_ltv_bin"].map(orig_ltv_woe_map)

# We'll rebuild the orig_dti_woe mapping fresh for each scenario later,
# but first fit the baseline model using the ORIGINAL (non-stressed) DTI bins
orig_dti_woe_map_baseline = calc_woe_mapping(df, "orig_dti_bin")
df["orig_dti_woe"] = df["orig_dti_bin"].map(orig_dti_woe_map_baseline)

model_vars = ["credit_score_woe", "orig_ltv_woe", "orig_dti_woe", "stress_test_pass"]
valid_rows = df[model_vars].notnull().all(axis=1)

scorecard_model = LogisticRegression()
scorecard_model.fit(df.loc[valid_rows, model_vars], df.loc[valid_rows, "default_flag"])

print("Baseline scorecard model refit successfully.")
print(f"Modeling on {valid_rows.sum()} loans")

# ---------- 2. Define the four rate stress scenarios ----------
scenarios = {
    "Base (no change)": 0,
    "+100 bps": 1.0,
    "+200 bps": 2.0,
    "+300 bps": 3.0,
}

results = []

n_payments = df["orig_loan_term"]
baseline_monthly_rate = (df["orig_interest_rate"] / 100) / 12
baseline_payment = df["orig_upb"] * (
    baseline_monthly_rate * (1 + baseline_monthly_rate) ** n_payments
) / ((1 + baseline_monthly_rate) ** n_payments - 1)

for scenario_name, bps_increase in scenarios.items():
    print(f"\n===== Processing scenario: {scenario_name} =====")

    # ---------- 3. Recalculate monthly payment under the new renewal rate ----------
    renewal_rate = df["orig_interest_rate"] + bps_increase
    renewal_monthly_rate = (renewal_rate / 100) / 12
    renewal_payment = df["orig_upb"] * (
        renewal_monthly_rate * (1 + renewal_monthly_rate) ** n_payments
    ) / ((1 + renewal_monthly_rate) ** n_payments - 1)

    # ---------- 4. Recalculate TDS/GDS under the new payment ----------
    payment_ratio = renewal_payment / baseline_payment
    tds_scenario = df["TDS_approx"] * payment_ratio
    gds_scenario = df["GDS_approx"] * payment_ratio

    # ---------- 5. Recalculate stress test pass/fail under THIS renewal scenario ----------
    # Note: this uses the ALREADY-STRESSED qualifying rate logic on top of the renewal rate,
    # consistent with our original B-20 approach (qualifying rate = max(renewal_rate + 2%, 5.25%))
    qualifying_rate = np.maximum(renewal_rate + 2.0, 5.25)
    qualifying_monthly_rate = (qualifying_rate / 100) / 12
    qualifying_payment = df["orig_upb"] * (
        qualifying_monthly_rate * (1 + qualifying_monthly_rate) ** n_payments
    ) / ((1 + qualifying_monthly_rate) ** n_payments - 1)

    qualifying_ratio = qualifying_payment / baseline_payment
    tds_qualifying = df["TDS_approx"] * qualifying_ratio
    gds_qualifying = df["GDS_approx"] * qualifying_ratio

    stress_pass_scenario = ((gds_qualifying <= 39) & (tds_qualifying <= 44)).astype(int)

    # ---------- 6. Bin the new TDS values and map to WOE using the ORIGINAL mapping ----------
    # We reuse the baseline WOE mapping (not recalculated per scenario) so that
    # the "riskiness" scale stays consistent across scenarios — only the loan's BIN changes.
    tds_scenario_bin = pd.cut(
        tds_scenario, bins=[0, 30, 36, 43, 999],
        labels=["<30", "30-36", "36-43", "43+"]
    )
    tds_scenario_woe = tds_scenario_bin.map(orig_dti_woe_map_baseline)

    # ---------- 7. Predict default probability under this scenario ----------
    X_scenario = pd.DataFrame({
        "credit_score_woe": df["credit_score_woe"],
        "orig_ltv_woe": df["orig_ltv_woe"],
        "orig_dti_woe": tds_scenario_woe,
        "stress_test_pass": stress_pass_scenario,
    })

    scenario_valid = X_scenario.notnull().all(axis=1)
    predicted_pd = scorecard_model.predict_proba(X_scenario[scenario_valid])[:, 1]

    # ---------- 8. Store summary results for this scenario ----------
    results.append({
        "scenario": scenario_name,
        "n_loans": scenario_valid.sum(),
        "stress_test_pass_rate": stress_pass_scenario[scenario_valid].mean(),
        "avg_predicted_pd": predicted_pd.mean(),
    })

# ---------- 9. Print the final comparison table across all four scenarios ----------
summary_df = pd.DataFrame(results)
print("\n\n========== STRESS TEST SCENARIO COMPARISON ==========")
print(summary_df.to_string(index=False))

summary_df.to_csv("../outputs/stress_test_scenario_summary.csv", index=False)
print("\nSaved to outputs/stress_test_scenario_summary.csv")