import pandas as pd

# ---------- 1. Define official Freddie Mac Performance (Servicing) file column names ----------
svcg_columns = [
    "loan_sequence_number", "monthly_reporting_period", "current_actual_upb",
    "current_loan_delinquency_status", "loan_age", "remaining_months_to_maturity",
    "defect_settlement_date", "modification_flag", "zero_balance_code",
    "zero_balance_effective_date", "current_interest_rate", "current_deferred_upb",
    "due_date_of_last_paid_installment", "mi_recoveries", "net_sale_proceeds",
    "non_mi_recoveries", "expenses", "legal_costs", "maintenance_and_preservation_costs",
    "taxes_and_insurance", "miscellaneous_expenses", "actual_loss_calculation",
    "modification_cost", "step_modification_flag", "deferred_payment_modification",
    "estimated_loan_to_value", "zero_balance_removal_upb", "delinquent_accrued_interest",
    "delinquency_due_to_disaster", "borrower_assistance_status_code",
    "current_month_modification_cost", "interest_bearing_upb"
]

# ---------- 2. Load the raw servicing file ----------
raw_path = "../data/raw/sample_svcg_2022.txt"

print("Loading servicing file, this may take a minute (file is ~150MB)...")
svcg_df = pd.read_csv(
    raw_path,
    sep="|",
    header=None,
    names=svcg_columns,
    low_memory=False,
    usecols=["loan_sequence_number", "monthly_reporting_period",
             "current_loan_delinquency_status", "zero_balance_code"]
)

print("========== Servicing data shape (rows, columns) ==========")
print(svcg_df.shape)

print("\n========== First 10 rows ==========")
print(svcg_df.head(10))

print("\n========== Unique values in current_loan_delinquency_status ==========")
print(svcg_df["current_loan_delinquency_status"].value_counts().head(20))

print("\n========== Unique values in zero_balance_code ==========")
print(svcg_df["zero_balance_code"].value_counts())
# ---------- 3. Build the default flag per loan ----------
print("\n========== Building default_flag per loan ==========")

# Convert delinquency status to numeric; non-numeric codes (like 'RA') become NaN,
# then we treat 'RA' explicitly as a default event too
svcg_df["delinquency_numeric"] = pd.to_numeric(
    svcg_df["current_loan_delinquency_status"], errors="coerce"
)

# A loan-month is a "default event" if:
#  - delinquency_numeric >= 3 (90+ days late), OR
#  - status code is 'RA' (REO acquisition), OR
#  - zero_balance_code indicates foreclosure-related disposition (2, 3, 9, 96)
is_delinquent_90plus = svcg_df["delinquency_numeric"] >= 3
is_RA = svcg_df["current_loan_delinquency_status"] == "RA"
is_bad_zero_balance = svcg_df["zero_balance_code"].isin([2, 3, 9, 96])

svcg_df["default_event"] = (is_delinquent_90plus | is_RA | is_bad_zero_balance).astype(int)

# Collapse to one row per loan: if ANY month shows a default event, the loan is flagged as default
default_flags = svcg_df.groupby("loan_sequence_number")["default_event"].max().reset_index()
default_flags = default_flags.rename(columns={"default_event": "default_flag"})

print("========== Default flag distribution (loan-level) ==========")
print(default_flags["default_flag"].value_counts())
print("\nDefault rate: {:.2%}".format(default_flags["default_flag"].mean()))

# ---------- 4. Save the loan-level target table ----------
default_flags.to_csv("../data/processed/default_flags_2022.csv", index=False)
print("\nSaved loan-level default flags to data/processed/default_flags_2022.csv")