import pandas as pd
import numpy as np

# ---------- 1. Load cleaned origination data and default flags ----------
orig_df = pd.read_csv("../data/processed/orig_cleaned_2022.csv")
default_flags = pd.read_csv("../data/processed/default_flags_2022.csv")

# ---------- 2. Merge into a single modeling table ----------
df = orig_df.merge(default_flags, on="loan_sequence_number", how="left")

# Loans with no matching servicing record (shouldn't happen, but check) get default_flag = 0
n_missing_flag = df["default_flag"].isnull().sum()
print(f"Loans with no servicing match: {n_missing_flag}")
df["default_flag"] = df["default_flag"].fillna(0).astype(int)

print("========== Merged table shape ==========")
print(df.shape)

# ---------- 3. Calculate monthly payment using the annuity formula ----------
# M = P * [r(1+r)^n] / [(1+r)^n - 1]
monthly_rate = (df["orig_interest_rate"] / 100) / 12
n_payments = df["orig_loan_term"]

df["monthly_payment"] = df["orig_upb"] * (
    monthly_rate * (1 + monthly_rate) ** n_payments
) / ((1 + monthly_rate) ** n_payments - 1)

# ---------- 4. Build TDS_approx and GDS_approx ----------
# TDS_approx: directly use original DTI (closest Canadian-equivalent field available)
df["TDS_approx"] = df["orig_dti"]

# GDS_approx: TDS_approx * 0.6 (industry rule-of-thumb ratio, per project methodology)
df["GDS_approx"] = df["TDS_approx"] * 0.6

# ---------- 5. Build LTV risk tiers (per CMHC insurance thresholds) ----------
def ltv_tier(ltv):
    if pd.isnull(ltv):
        return "Unknown"
    elif ltv <= 65:
        return "Low Risk"
    elif ltv <= 80:
        return "Medium Risk"
    elif ltv <= 95:
        return "High Risk (Insured)"
    else:
        return "Excluded/Flag"

df["ltv_tier"] = df["orig_ltv"].apply(ltv_tier)

print("\n========== LTV tier distribution ==========")
print(df["ltv_tier"].value_counts())

# ---------- 6. Build B-20 stress test qualification flag ----------
# Qualifying rate = max(contract rate + 2%, 5.25%)
df["qualifying_rate"] = np.maximum(df["orig_interest_rate"] + 2.0, 5.25)

qual_monthly_rate = (df["qualifying_rate"] / 100) / 12
df["stress_monthly_payment"] = df["orig_upb"] * (
    qual_monthly_rate * (1 + qual_monthly_rate) ** n_payments
) / ((1 + qual_monthly_rate) ** n_payments - 1)

# Recompute TDS under the stress-test rate: scale the original TDS by the payment ratio
payment_ratio = df["stress_monthly_payment"] / df["monthly_payment"]
df["TDS_stressed"] = df["TDS_approx"] * payment_ratio
df["GDS_stressed"] = df["GDS_approx"] * payment_ratio

# Pass/fail thresholds: GDS <= 39%, TDS <= 44%
df["stress_test_pass"] = (
    (df["GDS_stressed"] <= 39) & (df["TDS_stressed"] <= 44)
).astype(int)

print("\n========== Stress test pass/fail distribution ==========")
print(df["stress_test_pass"].value_counts())
print("Stress test pass rate: {:.2%}".format(df["stress_test_pass"].mean()))

# ---------- 7. Cross-check: default rate by LTV tier and stress test result ----------
print("\n========== Default rate by LTV tier ==========")
print(df.groupby("ltv_tier")["default_flag"].mean())

print("\n========== Default rate by stress test result ==========")
print(df.groupby("stress_test_pass")["default_flag"].mean())

# ---------- 8. Save the final feature table ----------
df.to_csv("../data/processed/model_features_2022.csv", index=False)
print("\nSaved final feature table to data/processed/model_features_2022.csv")
print(f"Final shape: {df.shape}")