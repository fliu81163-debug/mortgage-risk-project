import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# ---------- 1. Load data ----------
df = pd.read_csv("../data/processed/model_features_2022.csv")

# ---------- 2. Build the modeling dataset using RAW values (no WOE, no binning needed) ----------
model_vars = ["credit_score", "orig_ltv", "orig_dti", "stress_test_pass"]
X = df[model_vars]
y = df["default_flag"]

# Drop rows with missing values, same as the scorecard model
valid_rows = X.notnull().all(axis=1)
X = X[valid_rows]
y = y[valid_rows]

print(f"Modeling on {len(X)} loans (dropped {(~valid_rows).sum()} rows with missing values)")

# ---------- 3. Split into train and test sets ----------
# Unlike the logistic regression above (which we evaluated on the same data it was trained on),
# XGBoost can overfit more easily, so here we hold out 20% of the data purely for testing.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train set: {len(X_train)} loans | Test set: {len(X_test)} loans")

# ---------- 4. Handle class imbalance ----------
# Defaults are rare (~3.4%), so we tell XGBoost to weight positive (default) cases more heavily.
n_bad = y_train.sum()
n_good = len(y_train) - n_bad
scale_pos_weight = n_good / n_bad
print(f"scale_pos_weight (good/bad ratio in training set): {scale_pos_weight:.2f}")

# ---------- 5. Fit XGBoost ----------
xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    scale_pos_weight=scale_pos_weight,
    eval_metric="auc",
    random_state=42
)
xgb_model.fit(X_train, y_train)

# ---------- 6. Evaluate on the held-out test set ----------
pred_test = xgb_model.predict_proba(X_test)[:, 1]
auc_test = roc_auc_score(y_test, pred_test)

print(f"\n========== XGBoost Test Set AUC: {auc_test:.4f} ==========")

# ---------- 7. Feature importance ----------
importance = xgb_model.feature_importances_
print("\n========== Feature Importance ==========")
for var, imp in sorted(zip(model_vars, importance), key=lambda x: -x[1]):
    print(f"{var}: {imp:.4f}")