import pandas as pd
import numpy as np

# ---------- 1. Load data ----------
df = pd.read_csv("../data/processed/model_features_2022.csv")

n_payments = df["orig_loan_term"]
baseline_monthly_rate = (df["orig_interest_rate"] / 100) / 12
baseline_payment = df["orig_upb"] * (
    baseline_monthly_rate * (1 + baseline_monthly_rate) ** n_payments
) / ((1 + baseline_monthly_rate) ** n_payments - 1)

scenarios = {
    "Base (no change)": 0,
    "+100 bps": 1.0,
    "+200 bps": 2.0,
    "+300 bps": 3.0,
}

# ---------- 2. Compute stress_test_pass for each scenario (same logic as before) ----------
scenario_pass_columns = {}

for scenario_name, bps_increase in scenarios.items():
    renewal_rate = df["orig_interest_rate"] + bps_increase
    qualifying_rate = np.maximum(renewal_rate + 2.0, 5.25)
    qualifying_monthly_rate = (qualifying_rate / 100) / 12
    qualifying_payment = df["orig_upb"] * (
        qualifying_monthly_rate * (1 + qualifying_monthly_rate) ** n_payments
    ) / ((1 + qualifying_monthly_rate) ** n_payments - 1)

    qualifying_ratio = qualifying_payment / baseline_payment
    tds_qualifying = df["TDS_approx"] * qualifying_ratio
    gds_qualifying = df["GDS_approx"] * qualifying_ratio

    pass_flag = ((gds_qualifying <= 39) & (tds_qualifying <= 44)).astype(int)
    col_name = f"pass_{scenario_name.replace(' ', '_').replace('(', '').replace(')', '')}"
    df[col_name] = pass_flag
    scenario_pass_columns[scenario_name] = col_name

# ---------- 3. Breakdown by LTV tier ----------
print("========== Stress Test Pass Rate by LTV Tier, across scenarios ==========")
ltv_breakdown = df.groupby("ltv_tier")[list(scenario_pass_columns.values())].mean()
ltv_breakdown.columns = list(scenario_pass_columns.keys())
print(ltv_breakdown)

# ---------- 4. Breakdown by credit score tier ----------
df["credit_score_bin"] = pd.cut(
    df["credit_score"], bins=[0, 650, 700, 750, 800, 900],
    labels=["<650", "650-700", "700-750", "750-800", "800+"]
)

print("\n========== Stress Test Pass Rate by Credit Score Tier, across scenarios ==========")
credit_breakdown = df.groupby("credit_score_bin", observed=True)[list(scenario_pass_columns.values())].mean()
credit_breakdown.columns = list(scenario_pass_columns.keys())
print(credit_breakdown)

# ---------- 5. Calculate the DROP in pass rate from Base to +300bps for each segment (sensitivity ranking) ----------
ltv_breakdown["drop_base_to_300bps"] = ltv_breakdown["Base (no change)"] - ltv_breakdown["+300 bps"]
credit_breakdown["drop_base_to_300bps"] = credit_breakdown["Base (no change)"] - credit_breakdown["+300 bps"]

print("\n========== LTV Tier Sensitivity Ranking (biggest drop = most sensitive) ==========")
print(ltv_breakdown[["drop_base_to_300bps"]].sort_values("drop_base_to_300bps", ascending=False))

print("\n========== Credit Score Tier Sensitivity Ranking (biggest drop = most sensitive) ==========")
print(credit_breakdown[["drop_base_to_300bps"]].sort_values("drop_base_to_300bps", ascending=False))

# ---------- 6. Save both breakdowns ----------
ltv_breakdown.to_csv("../outputs/stress_test_by_ltv_tier.csv")
credit_breakdown.to_csv("../outputs/stress_test_by_credit_tier.csv")
print("\nSaved breakdown tables to outputs/")