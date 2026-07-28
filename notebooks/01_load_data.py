import pandas as pd
# ---------- 1. Define official Freddie Mac Origination file column names ----------
# Based on the official Freddie Mac File Layout documentation order
orig_columns = [
    "credit_score", "first_payment_date", "first_time_homebuyer_flag",
    "maturity_date", "msa", "mip", "num_units", "occupancy_status",
    "orig_cltv", "orig_dti", "orig_upb", "orig_ltv", "orig_interest_rate",
    "channel", "ppm_flag", "amortization_type", "property_state",
    "property_type", "postal_code", "loan_sequence_number", "loan_purpose",
    "orig_loan_term", "num_borrowers", "seller_name", "servicer_name",
    "super_conforming_flag", "pre_harp_loan_sequence_number", "program_indicator",
    "harp_indicator", "property_valuation_method", "io_indicator",
    "mi_cancellation_indicator"
]

# ---------- 2. Load the raw file ----------
# Freddie Mac files are pipe-delimited (|) with no header row
raw_path = "../data/raw/sample_orig_2022.txt"

orig_df = pd.read_csv(
    raw_path,
    sep="|",
    header=None,
    names=orig_columns,
    low_memory=False
)
# ---------- 3. Basic checks ----------
print("========== Data shape (rows, columns) ==========")
print(orig_df.shape)

print("\n========== First 5 rows ==========")
print(orig_df.head())

print("\n========== Column data types ==========")
print(orig_df.dtypes)

print("\n========== Missing value counts for key fields ==========")
key_cols = ["credit_score", "orig_ltv", "orig_dti", "orig_interest_rate", "orig_upb"]
print(orig_df[key_cols].isnull().sum())

print("\n========== Basic statistics for key fields ==========")
print(orig_df[key_cols].describe())

# ---------- 4. Save a small sample for manual inspection ----------
orig_df.head(50).to_csv("../data/processed/orig_sample_preview.csv", index=False)
print("\nSaved first 50 rows to data/processed/orig_sample_preview.csv — you can open it in Excel to inspect")
# ---------- 5. Clean sentinel values (Freddie Mac uses special codes for missing data) ----------
import numpy as np

print("\n========== Cleaning sentinel/missing-value codes ==========")

# credit_score: 9999 means missing/not available
n_bad_score = (orig_df["credit_score"] == 9999).sum()
orig_df["credit_score"] = orig_df["credit_score"].replace(9999, np.nan)
print(f"credit_score: replaced {n_bad_score} sentinel values (9999) with NaN")

# orig_dti: 999 means missing/not available
n_bad_dti = (orig_df["orig_dti"] == 999).sum()
orig_df["orig_dti"] = orig_df["orig_dti"].replace(999, np.nan)
print(f"orig_dti: replaced {n_bad_dti} sentinel values (999) with NaN")

print("\n========== Re-checking key stats after cleaning ==========")
print(orig_df[key_cols].describe())

print("\n========== Missing value counts after cleaning ==========")
print(orig_df[key_cols].isnull().sum())

# ---------- 6. Save the cleaned dataset for the next step ----------
orig_df.to_csv("../data/processed/orig_cleaned_2022.csv", index=False)
print("\nSaved cleaned dataset to data/processed/orig_cleaned_2022.csv")