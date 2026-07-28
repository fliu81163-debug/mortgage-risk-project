import pandas as pd
import numpy as np

# ---------- 1. Load the feature table ----------
df = pd.read_csv("../data/processed/model_features_2022.csv")

# ---------- 2. Bin credit_score into 5 buckets ----------
bins = [0, 650, 700, 750, 800, 900]
labels = ["<650", "650-700", "700-750", "750-800", "800+"]
df["credit_score_bin"] = pd.cut(df["credit_score"], bins=bins, labels=labels)

# ---------- 3. Calculate WOE and IV for this one variable ----------
grouped = df.groupby("credit_score_bin", observed=True)["default_flag"].agg(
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

print("========== credit_score binning + WOE table ==========")
print(grouped)

print(f"\nTotal IV for credit_score: {total_iv:.4f}")