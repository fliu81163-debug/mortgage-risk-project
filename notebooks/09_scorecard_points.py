import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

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
orig_dti_woe_map = calc_woe_mapping(df, "orig_dti_bin")

df["credit_score_woe"] = df["credit_score_bin"].map(credit_score_woe_map)
df["orig_ltv_woe"] = df["orig_ltv_bin"].map(orig_ltv_woe_map)
df["orig_dti_woe"] = df["orig_dti_bin"].map(orig_dti_woe_map)

model_vars = ["credit_score_woe", "orig_ltv_woe", "orig_dti_woe", "stress_test_pass"]
X = df[model_vars]
y = df["default_flag"]
valid_rows = X.notnull().all(axis=1)
X = X[valid_rows]
y = y[valid_rows]

model = LogisticRegression()
model.fit(X, y)

coefficients = dict(zip(model_vars, model.coef_[0]))
intercept = model.intercept_[0]

# ---------- Scorecard scaling parameters (industry-standard convention) ----------
PDO = 20            # Points to Double the Odds
BASE_SCORE = 600     # Base score
BASE_ODDS = 1        # Base odds (good:bad = 1:1) at the base score

FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)

print(f"Factor: {FACTOR:.4f}")
print(f"Offset: {OFFSET:.4f}")

n_vars = len(model_vars)

# ---------- Build the points table for each bin of each variable ----------
def build_points_table(woe_map, coef, var_name, n_vars, intercept, factor, offset):
    rows = []
    for bin_label, woe_value in woe_map.items():
        # Each variable's share of the base points is offset/n_vars,
        # plus its own points contribution, minus its share of the intercept effect
        points = -(coef * woe_value + intercept / n_vars) * factor + offset / n_vars
        rows.append({"variable": var_name, "bin": bin_label, "woe": round(woe_value, 4), "points": round(points)})
    return rows

all_points = []
all_points += build_points_table(credit_score_woe_map, coefficients["credit_score_woe"], "credit_score", n_vars, intercept, FACTOR, OFFSET)
all_points += build_points_table(orig_ltv_woe_map, coefficients["orig_ltv_woe"], "orig_ltv", n_vars, intercept, FACTOR, OFFSET)
all_points += build_points_table(orig_dti_woe_map, coefficients["orig_dti_woe"], "orig_dti", n_vars, intercept, FACTOR, OFFSET)

# stress_test_pass is binary (0/1), not WOE-based, handle separately
stress_woe_like = {0: coefficients["stress_test_pass"] * 0, 1: coefficients["stress_test_pass"] * 1}
for bin_label, val in stress_woe_like.items():
    points = -(val + intercept / n_vars) * FACTOR + OFFSET / n_vars
    all_points.append({"variable": "stress_test_pass", "bin": bin_label, "woe": None, "points": round(points)})

points_df = pd.DataFrame(all_points)
print("\n========== SCORECARD POINTS TABLE ==========")
print(points_df.to_string(index=False))

points_df.to_csv("../outputs/scorecard_points_table.csv", index=False)
print("\nSaved to outputs/scorecard_points_table.csv")