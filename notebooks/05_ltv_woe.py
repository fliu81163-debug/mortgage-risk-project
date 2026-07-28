import pandas as pd
import numpy as np

# ---------- 1. Load the feature table ----------
df = pd.read_csv("../data/processed/model_features_2022.csv")

# ---------- 2. Bin orig_ltv into 4 buckets ----------
# upper bound 999 catches all LTV values above 95
bins = [0, 65, 80, 95, 999]
labels = ["<65", "65-80", "80-95", "95+"]
df["orig_ltv_bin"] = pd.cut(df["orig_ltv"], bins=bins, labels=labels)

# ---------- 3. Calculate WOE and IV for this one variable ----------
grouped = df.groupby("orig_ltv_bin", observed=True)["default_flag"].agg(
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

print("========== orig_ltv binning + WOE table ==========")
print(grouped)

print(f"\nTotal loans binned: {grouped['total'].sum()} (should be 50000)")
print(f"\nTotal IV for orig_ltv: {total_iv:.4f}")