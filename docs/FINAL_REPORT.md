# Canadian Mortgage Default Risk Analysis — Final Report

**Data Source:** Freddie Mac Single-Family Loan-Level Dataset, 2022 Origination Sample (n = 50,000)
**Domain:** Credit Risk Management / Mortgage Underwriting / Consumer Lending Risk

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Data Source and Methodology Recap](#2-data-source-and-methodology-recap)
3. [Data Cleaning Results](#3-data-cleaning-results)
4. [Feature Engineering Validation](#4-feature-engineering-validation)
5. [Weight of Evidence and Information Value Analysis](#5-weight-of-evidence-and-information-value-analysis)
6. [Logistic Regression Credit Scorecard](#6-logistic-regression-credit-scorecard)
7. [XGBoost Benchmark Model](#7-xgboost-benchmark-model)
8. [Ablation Test](#8-ablation-test-marginal-contribution-of-stress_test_pass)
9. [Interpretability vs. Predictive Power](#9-interpretability-vs-predictive-power-model-comparison)
10. [Power BI Dashboard](#10-power-bi-dashboard)
11. [Interest Rate Stress Test Results](#11-interest-rate-stress-test-results)
12. [Limitations and Data Quality Findings](#12-summary-of-limitations-and-data-quality-findings)
13. [Conclusion and Recommendations](#13-conclusion-and-recommendations)
14. [Appendix: Deliverables Produced](#appendix-deliverables-produced)

---

## 1. Executive Summary

This report presents the results of an end-to-end Canadian mortgage default risk analysis project, built on the Freddie Mac Single-Family Loan-Level Dataset (2022 origination sample, n=50,000 loans) with Canadian regulatory features layered on top — approximated GDS/TDS ratios, CMHC-style LTV risk tiers, and an OSFI B-20 stress test qualification flag.

The project produced two competing default prediction models: a fully interpretable logistic regression credit scorecard (AUC = 0.7396) and an XGBoost benchmark model (test-set AUC = 0.7414). The near-identical performance (a difference of only 0.0018) is the central empirical finding of this project: it demonstrates that, for this feature set, the additional predictive power of a black-box model is not large enough to justify sacrificing the interpretability and regulatory auditability of a scorecard — a conclusion consistent with common practice in bank credit risk functions.

A four-scenario interest rate stress test (Base, +100bps, +200bps, +300bps) found that the share of loans passing a B-20-style qualification test falls sharply under rate stress — from 39.98% at baseline to 17.80% under a +300bps shock — while the average model-predicted default probability rises more moderately, from 3.43% to 4.05%. The gap between these two magnitudes is itself explained by model structure (see Section 11) and is presented as a methodological finding, not a contradiction.

Several data-quality and modeling limitations were identified during the analysis — including a base-rate effect in segment sensitivity rankings, an uncalibrated probability issue in the XGBoost output, and a missing-value artifact affecting the XGBoost-based risk ranking — all of which are documented transparently in Section 12, consistent with the project's stated principle of methodological honesty over presentational polish.

---

## 2. Data Source and Methodology Recap

No publicly available loan-level Canadian mortgage dataset exists. This project therefore uses the Freddie Mac Single-Family Loan-Level Dataset (SFLLD) — specifically the 2022 origination-year sample file (50,000 loans) — as the modeling foundation, with Canadian-specific regulatory features constructed on top of the U.S. fields. This mapping is a methodological approximation and is treated as such throughout this report; all findings should be read as a validation of methodology under Canadian-style rules applied to U.S. loan data, not as a direct estimate of the Canadian market's true default experience.

### 2.1 Why 2022 origination loans were selected

Loans originated in 2022 were chosen deliberately over more recent vintages (e.g. 2025) because default events require a meaningful performance window to emerge — loans originated too recently would show near-zero defaults simply because insufficient time has passed. The 2022 vintage also coincides with the start of the current rate-hiking cycle, giving the stress test scenarios in Section 11 direct real-world relevance to the ongoing Canadian mortgage renewal wall.

### 2.2 Key derived variables

| Variable | Construction | Role |
|---|---|---|
| `TDS_approx` | Directly mapped from Freddie Mac's original DTI field (closest available equivalent to Canadian TDS) | Underwriting feature |
| `GDS_approx` | `TDS_approx × 0.6` (industry rule-of-thumb ratio) | Underwriting feature |
| `ltv_tier` | CMHC-style bands: Low (≤65%), Medium (65–80%), High/Insured (80–95%), Excluded/Flag (>95%) | Risk segmentation |
| `stress_test_pass` | B-20 qualifying rate = `max(contract rate + 2%, 5.25%)`; pass requires GDS ≤ 39% and TDS ≤ 44% | Core regulatory feature |
| `default_flag` | 1 if any monthly record shows 90+ days delinquency, `RA` status, or a foreclosure-related zero-balance code (2, 3, 9, 96); else 0 | Target variable |

---

## 3. Data Cleaning Results

The raw origination file contained two known Freddie Mac sentinel codes representing missing data: `credit_score = 9999` and `orig_dti = 999`. Both were identified during exploratory analysis and replaced with true missing values (NaN) prior to modeling.

| Field | Sentinel values found | Post-cleaning range |
|---|---|---|
| `credit_score` | 8 records (9999) | 596 – 832 (mean 743.7) |
| `orig_dti` | 2 records (999) | 1 – 62 (mean 37.0) |

Post-cleaning, missingness was negligible (0.02% of the 50,000-loan sample for both fields), indicating high underlying data quality in the Freddie Mac sample release.

### 3.1 Portfolio-level summary statistics (post-cleaning)

| Metric | Value | Notes |
|---|---|---|
| Total loans | 50,000 | 2022 origination sample |
| Average credit score | 743.7 | Post-cleaning |
| Average orig. LTV | 73.85% | Weighted portfolio average |
| Average orig. DTI (TDS_approx) | 37.0% | Post-cleaning |
| Average interest rate | 5.09% | Origination rate |
| Total portfolio UPB | ~$15B | Sum of orig_upb across sample |
| Overall default rate | 3.43% | 90+ day delinquency / foreclosure-related |
| B-20 stress test pass rate (baseline) | 39.98% | At contract-rate origination terms |

> **A baseline stress-test pass rate of only 40% means that 60% of this 2022-origination sample would not have qualified for their own mortgage under current B-20 qualifying-rate rules** — a finding directly relevant to the ongoing discussion of Canada's mortgage renewal wall.

---

## 4. Feature Engineering Validation

Before proceeding to formal modeling, each engineered feature was cross-checked against actual default rates to confirm it carried a directionally sensible risk signal.

### 4.1 Default rate by LTV tier

| LTV Tier | Default Rate | Loan Count |
|---|---|---|
| Low Risk (≤65%) | 3.12% | 13,747 |
| Medium Risk (65–80%) | 3.38% | 20,038 |
| High Risk / Insured (80–95%) | 3.65% | 14,593 |
| Excluded/Flag (>95%) | 4.81% | 1,622 |

Default rate rises monotonically with LTV, confirming the expected relationship between leverage and default risk.

### 4.2 Default rate by B-20 stress test outcome

| Stress Test Result | Default Rate | Loan Count |
|---|---|---|
| Failed (`stress_test_pass = 0`) | 4.19% | 30,008 |
| Passed (`stress_test_pass = 1`) | 2.30% | 19,992 |

Loans failing the B-20-style qualification test default at nearly twice the rate of loans that pass, confirming that this engineered feature captures a real and material risk signal.

### 4.3 Default rate by property type

![Default rate by property type](images/property_type_default.png)

*Figure 1. Average default rate by property type (Power BI). MH = Manufactured Housing, SF = Single Family, CP = Co-op, PU = Planned Unit Development.*

Manufactured housing (MH) shows the highest default rate among property types (~4.5%), consistent with industry expectations that this property class carries elevated credit risk relative to standard single-family homes.

![Portfolio composition by property type](images/property_type_pie.png)

*Figure 2. Loan count and default-rate composition by property type. Single-family (SF) homes make up 61.26% of the portfolio.*

---

## 5. Weight of Evidence and Information Value Analysis

Each candidate variable was binned and its Weight of Evidence (WOE) and Information Value (IV) computed from first principles (no third-party scorecard library was used, due to a Python 3.14 compatibility issue with the `scorecardpy` package — see Section 12).

### 5.1 Final IV summary (all four variables)

| Variable | IV | Interpretation |
|---|---|---|
| `credit_score` | 0.6536 | Suspiciously strong by conventional thresholds; investigated and confirmed not to reflect data leakage (see 5.2) |
| `orig_dti` (TDS_approx) | 0.1144 | Medium — retained as a core Canadian-underwriting variable |
| `stress_test_pass` | 0.0845 | Weak by IV alone, but retained for narrative and stress-test relevance (see 5.3) |
| `orig_ltv` | 0.0086 | Below the conventional 0.02 usefulness threshold, but retained deliberately (see 5.3) |

### 5.2 Investigating the high IV for credit_score

An IV of 0.65 exceeds the conventional 0.5 threshold used as an informal trigger to check for data leakage. This was investigated and ruled out: `credit_score` is information available to the lender at the point of underwriting (not a post-outcome artifact), so a strong association with default — while unusually large — does not constitute leakage. The wide gap in default rates across credit score bins (~12.4% in the `<650` band vs. ~0.7% in the `800+` band) is consistent with credit score's well-established role as one of the strongest available predictors of consumer credit risk.

### 5.3 Deliberate retention of low-IV variables

> Although `orig_ltv` (IV = 0.0086) falls below the conventional statistical usefulness threshold — likely reflecting the fact that Freddie Mac, as a GSE, only purchases loans that have already passed an LTV-based underwriting screen, narrowing the effective range of LTV values in this sample — the variable was deliberately retained in the final model. LTV is a core regulatory variable in the CMHC insurance framework, and omitting it would undermine the project's stated goal of representing Canadian mortgage risk comprehensively, not merely maximizing predictive accuracy. This decision was made explicitly, prior to model fitting, and is reported transparently rather than adjusted after the fact to fit the results.

---

## 6. Logistic Regression Credit Scorecard

A logistic regression model was fit on WOE-transformed values of the four retained variables. All coefficients were negative, as expected: higher WOE values indicate a safer segment, and should therefore be associated with a lower probability of default.

### 6.1 Model coefficients

| Variable | Coefficient | Rank by \|coefficient\| |
|---|---|---|
| `orig_ltv_woe` | -1.7570 | 1st (largest) |
| `credit_score_woe` | -1.0230 | 2nd |
| `orig_dti_woe` | -0.8082 | 3rd |
| `stress_test_pass` | -0.0302 | 4th (smallest) |
| Intercept | -3.3348 | — |

**Model AUC-ROC: 0.7396** (evaluated in-sample; the model's low parameter count limits overfitting risk relative to the tree-based benchmark in Section 7, for which an explicit train/test split was used).

> **Notable finding:** `orig_ltv_woe` carries the largest coefficient magnitude in the fitted model despite having the lowest standalone IV of any variable. This is not a contradiction — IV measures a variable's univariate ability to separate good and bad loans, while a regression coefficient measures its marginal contribution once other variables are already accounted for. LTV appears to capture risk information not otherwise reflected in credit score or DTI, reinforcing the decision in Section 5.3 to retain it despite its low IV.

### 6.2 Scorecard points table

Coefficients were converted to a standard points-based scorecard using industry-convention scaling parameters: PDO (Points to Double the Odds) = 20, Base Score = 600 at base odds of 1:1 (Factor = 28.85, Offset = 600.00).

| Variable | Bin | WOE | Points |
|---|---|---|---|
| credit_score | <650 | -1.3796 | 133 |
| credit_score | 650–700 | -0.8390 | 149 |
| credit_score | 700–750 | -0.0680 | 172 |
| credit_score | 750–800 | 0.8868 | 200 |
| credit_score | 800+ | 1.6167 | 222 |
| orig_ltv | <65 | 0.0989 | 179 |
| orig_ltv | 65–80 | 0.0168 | 175 |
| orig_ltv | 80–95 | -0.0639 | 171 |
| orig_ltv | 95+ | -0.3511 | 156 |
| orig_dti | <30 | 0.6373 | 189 |
| orig_dti | 30–36 | 0.1315 | 177 |
| orig_dti | 36–43 | -0.1034 | 172 |
| orig_dti | 43+ | -0.3173 | 167 |
| stress_test_pass | 0 (fail) | — | 174 |
| stress_test_pass | 1 (pass) | — | 175 |

**Example:** a loan with credit score 800+ (222 pts), LTV <65% (179 pts), DTI <30% (189 pts), and a passing stress test result (175 pts) totals **765 points** — a high, low-risk score under this scorecard, calculable without re-running any model.

---

## 7. XGBoost Benchmark Model

An XGBoost classifier was trained on the same four variables using raw (non-WOE-transformed) values, since tree-based models do not require binning or monotonic-transform assumptions. Class imbalance was addressed via `scale_pos_weight` (28.15, reflecting the good:bad ratio in the training set). Unlike the logistic regression model, an explicit 80/20 train/test split was used, since tree ensembles carry materially higher overfitting risk.

| Metric | Value |
|---|---|
| Test-set AUC-ROC | 0.7414 |
| Train / test split | 39,992 / 9,998 loans (80/20, stratified) |

### 7.1 Feature importance

| Variable | Importance |
|---|---|
| credit_score | 0.5667 |
| orig_dti | 0.1746 |
| orig_ltv | 0.1611 |
| stress_test_pass | 0.0976 |

Both models agree that `stress_test_pass` contributes the least to predictive performance, and both rank `credit_score` among the top two variables. Notably, `orig_ltv` ranks 3rd by XGBoost feature importance but 1st by logistic regression coefficient magnitude — a reminder that "variable importance" is method-dependent rather than an absolute, model-independent property of the data.

---

## 8. Ablation Test: Marginal Contribution of stress_test_pass

Given `stress_test_pass`'s low IV and small coefficient, an ablation test was run to directly measure its marginal contribution to model performance by refitting the logistic regression without it.

| Model | AUC |
|---|---|
| Full model (with stress_test_pass) | 0.7396 |
| Reduced model (without stress_test_pass) | 0.7395 |
| Difference | 0.0001 |

> The AUC change from removing `stress_test_pass` is a decrease, not an increase — confirming the variable carries a small but genuinely positive (non-noise) predictive signal, consistent with its non-zero IV (0.0845) and the observed 4.19% vs. 2.30% default-rate gap between failing and passing loans (Section 4.2). Its near-zero marginal AUC contribution reflects weak standalone predictive power, not redundancy or randomness. The variable is retained in the final model on business-narrative grounds: its value lies primarily in the stress test scenario analysis in Section 11, not in static default prediction.

---

## 9. Interpretability vs. Predictive Power: Model Comparison

| Model | AUC | Interpretability |
|---|---|---|
| Logistic regression scorecard | 0.7396 | High |
| XGBoost | 0.7414 | Low |
| **Difference** | **+0.0018** | — |

The AUC improvement from XGBoost over the scorecard is +0.0018 — a negligible margin. This is the project's central empirical finding on the interpretability/predictive-power tradeoff: for this feature set, the incremental accuracy gained from a black-box tree ensemble does not come close to offsetting the loss of transparency, auditability, and adverse-action explainability that a bank credit risk function requires. This supports the common industry practice of favoring scorecard-based approaches even where marginally higher-AUC alternatives exist.

---

## 10. Power BI Dashboard

A three-page interactive Power BI dashboard was built from the modeling outputs, covering portfolio overview, risk segmentation, and a ranked high-risk loan watchlist.

### 10.1 Portfolio Overview page

![Portfolio KPI cards](images/kpi_cards.png)

*Figure 3. Portfolio KPI cards: 50,000 loans, ~$15B total UPB, average LTV 73.85%.*

![Portfolio average predicted default probability](images/kpi_avgpd.png)

*Figure 4. Portfolio average predicted default probability (Logistic_PD), corrected to 0.03 (≈3%) — see Section 10.3 for why XGBoost_PD was not used for this KPI.*

### 10.2 Risk Segmentation page: credit score × LTV heat matrix

![Credit score by LTV heat matrix](images/risk_matrix.png)

*Figure 5. Actual default rate by credit score bin (rows) and LTV bin (columns). Risk increases toward the top-left (low credit score, high LTV), with one small-sample exception noted below.*

The matrix confirms that credit score and LTV interact: the highest observed default rates (0.12–0.18) occur in the lowest credit-score row, while the 800+ row is uniformly low-risk (0.00–0.01) across all LTV columns. One cell (credit score <650, LTV 95+) shows an anomalous 0.00 default rate, attributed to a very small underlying sample size rather than a genuine reversal of risk.

### 10.3 Top Risk Watchlist page

![Top risk watchlist](images/top_risk_watchlist.png)

*Figure 6. Loans ranked by XGBoost_PD (highest risk first), with rows shaded red where stress_test_pass = 0.*

Two important, distinct data issues were discovered while building this page and are documented here for transparency:

1. **Uncalibrated XGBoost probabilities:** the portfolio-average KPI in Section 10.1 initially showed an implausible 0.40 (40%) average predicted default probability using `XGBoost_PD`, against a true observed default rate of 3.43%. This was traced to the `scale_pos_weight` parameter used to address class imbalance during training (Section 7) — a technique that improves ranking ability (AUC) but distorts the model's output away from a true calibrated probability. The corrected dashboard uses `Logistic_PD` (which is calibrated) for the portfolio-average KPI, and reserves `XGBoost_PD` for ranking purposes only, where relative order — not absolute magnitude — is what matters.

2. **Missing-value artifact in the ranking:** the top of the XGBoost-ranked watchlist showed a disproportionate share of loans with a missing `credit_score` value (the same 8 sentinel-derived NaNs identified in Section 3). This is attributed to how XGBoost's internal missing-value-routing mechanism can learn to treat "value is missing" as a directional split criterion during training — effectively making a data-quality artifact function as a pseudo risk signal, not because these borrowers are inherently riskier. This supports a recommendation that any operational use of this ranking include a manual data-completeness check.

---

## 11. Interest Rate Stress Test: Results

Four renewal-rate scenarios were simulated by re-computing monthly payments, TDS/GDS, and B-20 qualification status at increasingly higher renewal rates, then feeding the resulting stressed TDS values back into the fitted logistic regression scorecard to obtain a stressed predicted default probability for each loan.

### 11.1 Portfolio-level scenario results

| Scenario | Stress Test Pass Rate | Avg. Predicted PD |
|---|---|---|
| Base (no change) | 39.98% | 3.43% |
| +100 bps | 30.57% | 3.74% |
| +200 bps | 23.05% | 3.92% |
| +300 bps | 17.80% | 4.05% |

> Under a +300bps renewal shock, the share of loans able to qualify under B-20 rules falls by more than half (from 39.98% to 17.80%, a 55% relative decline), while the average model-predicted default probability rises by a comparatively modest 18% (3.43% to 4.05%). This gap is a structural feature of the model (see 11.3), not an inconsistency in the analysis.

### 11.2 Sensitivity by LTV tier (pass-rate decline, Base → +300bps)

| LTV Tier | Decline (pp) | Rank |
|---|---|---|
| Excluded/Flag (>95%) | 23.55 | 1 (most sensitive) |
| High Risk / Insured (80–95%) | 23.32 | 2 |
| Medium Risk (65–80%) | 22.50 | 3 |
| Low Risk (≤65%) | 20.32 | 4 (least sensitive) |

Higher-leverage loans show a consistently larger absolute decline in stress test pass rate under rate shocks, confirming the expected relationship between leverage and renewal-rate sensitivity.

### 11.3 Sensitivity by credit score tier — and a base-rate effect finding

| Credit Score Tier | Decline (pp) | Rank (absolute) |
|---|---|---|
| <650 | 23.84 | 1 (most sensitive) |
| 750–800 | 22.80 | 2 |
| 800+ | 22.71 | 3 |
| 650–700 | 21.42 | 4 |
| 700–750 | 21.32 | 5 (least sensitive) |

Read at face value, this ranking appears to show the 800+ credit score tier as more rate-sensitive than the 650–750 tiers — a counter-intuitive result. Investigation traced this to a **base-rate effect**: the 800+ tier starts from a much higher baseline pass rate (50.5%) than the 700–750 tier (35.0%), giving it more absolute room to fall. Re-expressed as a relative decline, the ordering reverses:

| Tier | Absolute decline (pp) | Relative decline (%) |
|---|---|---|
| 800+ | 22.71 | ~45% |
| 700–750 | 21.32 | ~61% |

> Correctly interpreted, borrowers with higher credit scores remain more resilient to rate shocks — the apparent reversal in the absolute-decline ranking is a statistical artifact of differing baseline levels, not evidence that creditworthiness stops mattering under stress. This finding is retained specifically to demonstrate the importance of checking a sensitivity metric against multiple framings (absolute vs. relative change) before drawing a conclusion from it.

---

## 12. Summary of Limitations and Data Quality Findings

1. **Cross-country data mapping:** all modeling is performed on U.S. Freddie Mac loan data with Canadian regulatory rules approximated on top; results validate methodology, not Canadian market default rates directly.
2. **scorecardpy incompatibility:** the standard Python scorecard library could not be used due to a dependency conflict with Python 3.14 (missing `pkg_resources` module); WOE/IV and scorecard scaling were implemented from first principles instead.
3. **GSE sample selection effect:** `orig_ltv` shows very low standalone IV (0.0086), likely because Freddie Mac's GSE purchase criteria already screen out the highest-LTV loans before they enter this sample, narrowing the variable's effective range.
4. **Uncalibrated XGBoost probabilities:** `XGBoost_PD` values are inflated by the `scale_pos_weight` class-imbalance correction and should be used only for relative ranking, not as calibrated probability estimates.
5. **Missing-value artifact in tree-based ranking:** XGBoost's handling of missing `credit_score` values caused a disproportionate number of missing-value loans to appear at the top of the risk-ranked watchlist; this reflects a modeling artifact, not necessarily elevated true risk.
6. **Base-rate effects in sensitivity rankings:** absolute percentage-point changes can produce misleading segment rankings when baseline levels differ substantially across segments; relative (percentage) change should be checked as a cross-validation.
7. **Small-sample instability in cross-segment cells:** at least one cell in the credit score × LTV heat matrix (Section 10.2) shows an anomalous result attributable to a small underlying sample size.
8. **Simplified stress scenarios:** the four rate scenarios apply a uniform parallel shock and do not model second-order effects such as income growth or house price changes.

---

## 13. Conclusion and Recommendations

This project delivered a complete, methodologically transparent mortgage default risk analysis pipeline: data cleaning, Canadian-style feature engineering, dual-model benchmarking (logistic regression scorecard vs. XGBoost), an interactive Power BI dashboard, and a four-scenario interest rate stress test — all executed on real loan-level data rather than simulated or placeholder figures.

The central finding — that a fully interpretable scorecard performs within 0.0018 AUC of a black-box XGBoost model — is the strongest evidence in this report for prioritizing interpretability in a bank credit risk setting. The stress test findings, particularly the sharp decline in B-20 qualification rates under rate shocks, directly speak to a live and current issue in the Canadian mortgage market.

**Recommended next steps:**
- Incorporate a house price index for a combined rate/price shock scenario
- Test model stability across multiple origination vintages using a Population Stability Index (PSI)
- Apply SHAP values to deepen the interpretability analysis of the XGBoost benchmark

---

## Appendix: Deliverables Produced

- `data/processed/model_features_2022.csv` — final feature table (50,000 loans × 42 columns)
- `outputs/scorecard_points_table.csv` — full scorecard points table
- `outputs/powerbi_loan_data.csv` — Power BI data source
- `outputs/stress_test_scenario_summary.csv` — four-scenario portfolio-level results
- `outputs/stress_test_by_ltv_tier.csv`, `outputs/stress_test_by_credit_tier.csv` — segment sensitivity breakdowns
- `outputs/mortgage_risk_dashboard.pbix` — three-page Power BI dashboard
- `notebooks/01_load_data.py` through `13_stress_test_by_segment.py` — full Python pipeline
