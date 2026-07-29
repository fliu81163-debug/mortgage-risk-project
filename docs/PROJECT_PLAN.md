# Canadian Mortgage Default Risk Analysis — Project Plan

**Document type:** Personal portfolio project — implementation plan (8-week compressed version)
**Domain:** Credit Risk Management / Mortgage Underwriting / Consumer Lending Risk

> **Note:** This document is the original planning blueprint written before execution. For the actual results, see [`FINAL_REPORT.md`](FINAL_REPORT.md).

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Background and Motivation](#2-background-and-motivation)
3. [Data Source and Compliance Notes](#3-data-source-and-compliance-notes)
4. [Goals and Scope](#4-goals-and-scope)
5. [Methodology Overview](#5-methodology-overview)
6. [Feature Engineering Design](#6-feature-engineering-design)
7. [Modeling Approach and Evaluation Metrics](#7-modeling-approach-and-evaluation-metrics)
8. [Power BI Dashboard Design](#8-power-bi-dashboard-design)
9. [Interest Rate Stress Test Design](#9-interest-rate-stress-test-design)
10. [8-Week Detailed Timeline](#10-8-week-detailed-timeline)
11. [Risks and Limitations](#11-risks-and-limitations)
12. [Final Deliverables Checklist](#12-final-deliverables-checklist)
13. [Appendices](#appendix-a-key-reference-data-sources)

---

## 1. Executive Summary

This project builds an end-to-end mortgage default risk analysis framework covering data processing, regulatory feature construction, statistical and machine learning modeling, dashboard visualization, and interest rate stress test scenario analysis. The core goal is not to maximize predictive accuracy, but to replicate and validate the methodologies actually used by Canadian banks, MICs (Mortgage Investment Corporations), and regulators (FSRA, OSFI) in mortgage underwriting and portfolio risk management — including GDS/TDS ratio analysis, B-20 stress test rules, credit scorecard modeling, and interest-rate-scenario portfolio exposure assessment.

Since no publicly available Canadian loan-level default dataset exists, this project uses the Freddie Mac Single-Family Loan-Level Dataset as the modeling foundation, layering on derived features reconstructed from Canadian regulatory rules, while using real Canadian macroeconomic data (Bank of Canada policy rate history, CMHC industry reports, Equifax consumer debt reports) for the scenario analysis component.

The project is compressed into 8 weeks across six phases: data acquisition and feature engineering, statistical/ML modeling, model evaluation and comparison, Power BI dashboard development, interest rate stress test scenario analysis, and final integration/documentation.

---

## 2. Background and Motivation

### 2.1 Industry background

Since 2022, the Bank of Canada has raised interest rates repeatedly, causing many mortgages originated during the low-rate period to face significant payment pressure at renewal. 2025–2026 is widely described as Canada's mortgage "renewal wall" — a large volume of borrowers will renew at materially higher rates for the first time, and some may no longer meet GDS/TDS underwriting standards, raising potential default risk and portfolio-level credit exposure. This provides direct industry relevance for the stress test module of this project.

Canadian financial institutions increasingly need risk staff who can translate regulatory rules (such as OSFI's B-20 guideline) into quantifiable, visualizable risk metrics — not simply tune models. This is why the methodology deliberately balances an interpretable statistical model against a machine learning model.

### 2.2 Connection to prior experience

- **MIC (Mortgage Investment Corporation) experience** — provides intuition about private-lending portfolio risk characteristics (high LTV, non-traditional income borrowers), useful for designing feature engineering assumptions and stress scenario parameters.
- **FSRA Mortgage Agent exam preparation (REMIC coursework)** — GDS/TDS calculation rules, CMHC insurance LTV thresholds, and B-20 stress test qualifying-rate rules directly form the regulatory basis for the feature engineering module.
- **Power BI / DAX experience** — transfers directly to the dashboard module's measure design, including `CALCULATE` and `RANKX` usage for risk segmentation and ranking.
- **Python / Scikit-learn / XGBoost background** — the technical foundation for the modeling module, extended here with scorecard-specific WOE (Weight of Evidence) and IV (Information Value) methodology.

---

## 3. Data Source and Compliance Notes

### 3.1 Core modeling data: Freddie Mac Single-Family Loan-Level Dataset

No publicly available Canadian loan-level default dataset exists (banks, CMHC, and provincial regulators do not release this level of detail for privacy and competitive reasons). This project therefore uses Freddie Mac's publicly released Single-Family Loan-Level Dataset:

- Free to download after registration; covers loans originated from 1999 to present, disclosed quarterly/annually
- Includes loan-level fields: original LTV, credit score (FICO), debt-to-income ratio (DTI), interest rate, loan term, loan purpose, property type, number of borrowers, etc.
- Includes monthly performance data that can be used to flag 60+ day delinquency, foreclosure, and other default events
- One origination year sample is used (e.g., 2022), rather than the full multi-decade dataset, to keep development scope manageable

### 3.2 Scenario analysis data: real Canadian macro data

- **Bank of Canada Policy Interest Rate History** — official CSV download, used to construct rate-hike-path assumptions for the stress test scenarios
- **CMHC Residential Mortgage Industry Report** — used to benchmark overall Canadian mortgage market statistics (average LTV, fixed/variable rate share)
- **Equifax Canada Consumer Debt Trends Report** — used as macro background for discussing TDS deterioration risk

### 3.3 Data compliance and limitations statement (important)

1. This project uses U.S. loan-level data (Freddie Mac), not Canadian data, because no equivalent Canadian public dataset exists. Meaningful structural differences exist between the two markets (e.g. Canada's predominant 5-year fixed-rate terms with mandatory renewal, CMHC insurance vs. the U.S. FHA/GSE system, and differing foreclosure/bankruptcy legal frameworks).
2. Canadian GDS/TDS-style features are constructed via an "approximate mapping" of U.S. DTI fields — a methodological simulation, not equivalent to the true GDS/TDS distribution of Canadian borrowers.
3. Model-predicted probabilities of default (PD) are not directly comparable to the Canadian market; the project's core value lies in methodology validation, not producing PD figures usable for actual Canadian underwriting decisions.
4. All reporting, resume language, and interview narratives must clearly disclose the data source and mapping methodology, and must not imply or claim use of real Canadian mortgage portfolio data.

---

## 4. Goals and Scope

### 4.1 Project goals

1. Build a loan risk feature framework based on Canadian regulatory rules (GDS/TDS, B-20 stress test, CMHC LTV thresholds)
2. Train and compare two default prediction models: a highly interpretable logistic regression scorecard, and a higher-predictive-power (lower-interpretability) XGBoost model
3. Build an interactive Power BI dashboard visualizing portfolio risk distribution and exposure
4. Design and execute interest rate stress test scenario analysis, quantifying qualification rate and potential default rate changes under different rate-hike paths
5. Produce a rigorous, well-documented final report and codebase suitable as a portfolio piece

### 4.2 Out of scope

- Loan pricing / rate-setting models
- Real-time borrower-level scoring APIs or production deployment
- Deep learning models (focus is limited to logistic regression and tree-based methods)
- Multi-asset-class portfolio analysis (commercial mortgages, second mortgages) — scope is limited to single-family residential mortgages

---

## 5. Methodology Overview

| Stage | Core methods / tools | Output |
|---|---|---|
| Data acquisition | Freddie Mac + Bank of Canada downloads; pandas | Raw data files |
| Data cleaning | Missing value handling, outlier winsorization, type conversion | Cleaned master table |
| Feature engineering | GDS/TDS approximation, LTV tiers, B-20 stress flag, binning | Modeling feature table |
| Statistical modeling | Logistic regression + WOE/IV scorecard | Scorecard + coefficient interpretation |
| ML modeling | XGBoost classifier with light tuning | Trained model + feature importance |
| Model evaluation | AUC-ROC, KS statistic, Gini, confusion matrix, calibration | Model comparison report |
| Visualization | Power BI + DAX measures | Interactive dashboard (.pbix) |
| Scenario analysis | Python scenario simulation (+100/200/300 bps) | Stress test result tables and charts |

---

## 6. Feature Engineering Design

### 6.1 Loan-to-Value (LTV)

Freddie Mac provides original LTV directly. Canadian CMHC-style risk tiers:

| LTV range | Canadian regulatory meaning | Risk tier |
|---|---|---|
| ≤ 65% | Well below insurance threshold, best rates | Low Risk |
| 65% – 80% | Conventional (uninsured) ceiling | Medium Risk |
| 80% – 95% | Requires CMHC or other mandatory mortgage insurance | High Risk (Insured) |
| > 95% | Beyond normal insurance ceiling | Excluded / Flag |

### 6.2 GDS (Gross Debt Service Ratio) approximation

Standard definition: GDS = (mortgage P&I + property tax + heating + 50% condo fees) ÷ total income. Since Freddie Mac lacks property tax/heating fields, this project uses:

```
GDS_approx = TDS_approx × 0.6
```

(0.6 is an industry rule-of-thumb ratio for GDS as a share of TDS, with a documented sensitivity check across 0.55/0.6/0.65.)

### 6.3 TDS (Total Debt Service Ratio) approximation

Freddie Mac's original DTI field is the closest available match to Canadian TDS (both include non-housing debt):

```
TDS_approx = original DTI field (bucket midpoint converted to numeric)
```

### 6.4 B-20 stress test qualification flag

Per OSFI B-20 and common Canadian bank underwriting practice, the qualifying rate is the higher of:

- Borrower's actual contract rate + 2 percentage points
- A 5.25% floor rate

A loan is flagged `stress_test_pass = 1` if, at the qualifying rate, GDS ≤ 39% and TDS ≤ 44% (both configurable parameters).

### 6.5 Default flag (target variable)

Defined as 90+ day delinquency or a foreclosure-related zero-balance code within the observed performance window, producing a binary `default_flag`.

### 6.6 Feature summary table

| Feature | Type | Source / calculation | Purpose |
|---|---|---|---|
| orig_LTV | Continuous / binned | Direct field | Risk tiering, scorecard input |
| FICO | Continuous / binned | Direct field | Credit tiering, scorecard input |
| TDS_approx | Continuous | Original DTI bucket mapping | Canadian underwriting feature |
| GDS_approx | Continuous | TDS_approx × 0.6 | Canadian underwriting feature |
| stress_test_pass | Binary | GDS/TDS threshold test at qualifying rate | Core stress test variable |
| loan_purpose | Categorical | Direct field | Control variable |
| property_type | Categorical | Direct field | Control variable |
| orig_rate | Continuous | Direct field | Payment calc, stress test input |
| default_flag | Binary (target) | 90+ day delinquency flag from performance data | Model training target |

---

## 7. Modeling Approach and Evaluation Metrics

### 7.1 Logistic Regression Credit Scorecard

1. Bin continuous variables (equal-frequency or tree-based optimal binning)
2. Compute WOE per bin: `WOE = ln(good_share / bad_share)`
3. Compute IV per variable (thresholds: <0.02 not useful, 0.02–0.1 weak, 0.1–0.3 medium, 0.3–0.5 strong, >0.5 check for leakage)
4. Fit logistic regression on WOE-transformed variables
5. Convert coefficients to a standardized points-based scorecard (PDO convention)

### 7.2 XGBoost classifier

Handles class imbalance (via `scale_pos_weight` or oversampling), feature importance / SHAP analysis, and light grid-search tuning (tree depth, learning rate, number of trees).

### 7.3 Evaluation metric definitions

| Metric | Definition and purpose | Industry benchmark |
|---|---|---|
| AUC-ROC | Overall discrimination between good/bad borrowers | > 0.7 usable |
| KS Statistic | Max separation between cumulative good/bad distributions | > 30 acceptable, > 40 good |
| Gini coefficient | = 2 × AUC − 1 | > 0.4 acceptable |
| Calibration curve | Predicted probability vs. actual default rate | Visual inspection |
| Feature importance comparison | Compare ranking consistency across models | Qualitative |

### 7.4 Interpretability vs. predictive power discussion

The final report includes a dedicated section quantifying the AUC/KS gap between the two models and discussing — from a regulatory lens (OSFI model risk management, adverse-action explainability) — why bank risk functions often prefer more interpretable models even at a slight cost in predictive power.

---

## 8. Power BI Dashboard Design

Three pages: **Portfolio Overview**, **Risk Segmentation**, and **Top Risk Watchlist**.

### Page 1: Portfolio Overview
- KPI cards: total loan count, total loan amount, weighted average LTV, average predicted PD
- Loan volume / average rate trend by origination year
- Loan amount share by LTV tier

### Page 2: Risk Segmentation
- Default rate heat matrix by FICO × LTV bin
- Default rate by loan purpose
- Predicted PD distribution histogram with slicers

### Page 3: Top Risk Watchlist
- Top-N loans ranked by predicted PD (via `RANKX`)
- `CALCULATE`-based measures (e.g., % of portfolio value in high-risk tier)
- Conditional formatting highlighting `stress_test_pass = 0` loans

### Example DAX measures

```dax
Portfolio Avg PD = AVERAGE(LoanTable[predicted_pd])
High Risk Loan Count = CALCULATE(COUNTROWS(LoanTable), LoanTable[risk_tier] = "High Risk")
Top 100 Risk Rank = RANKX(ALL(LoanTable), LoanTable[predicted_pd], , DESC)
Stress Test Fail Rate = DIVIDE(CALCULATE(COUNTROWS(LoanTable), LoanTable[stress_test_pass] = 0), COUNTROWS(LoanTable))
```

---

## 9. Interest Rate Stress Test Design

### 9.1 Scenario design

| Scenario | Assumption | Purpose |
|---|---|---|
| Base | Renewal rate = original contract rate | Control group |
| Mild hike | Renewal rate = contract rate + 100 bps | Mild rate-hike environment |
| Moderate hike | Renewal rate = contract rate + 200 bps | 2022–2023-scale hike |
| Severe hike | Renewal rate = contract rate + 300 bps | Stress / extreme scenario |

### 9.2 Analysis steps

1. Recompute monthly payment and GDS/TDS at each scenario's renewal rate
2. Determine pass/fail against GDS ≤ 39% / TDS ≤ 44% under each scenario
3. Aggregate the qualification-rate decline across scenarios
4. Feed stressed TDS/GDS back into the trained model to obtain scenario-level predicted PD
5. Break results down by LTV and credit tier to identify the most rate-sensitive segments

### 9.3 Presentation of results

Line charts of qualification rate and average PD across the four scenarios, benchmarked against Bank of Canada rate-path data and CMHC renewal-risk industry commentary.

---

## 10. 8-Week Detailed Timeline

| Week | Phase | Key tasks | Deliverable |
|---|---|---|---|
| 1 | Data acquisition & cleaning | Register/download Freddie Mac data; download BoC rate history; clean missing values, types, outliers | Cleaned master table + data dictionary |
| 2 | Feature engineering | Build LTV tiers, GDS/TDS approximations, stress_test_pass, default_flag; sensitivity checks | Modeling feature table + methodology notes |
| 3 | Statistical modeling | Binning, WOE/IV, logistic regression fit, scorecard scaling | Scorecard model + IV ranking |
| 4 | ML modeling | XGBoost training, tuning, feature importance; AUC/KS/Gini comparison | XGBoost model + comparison draft |
| 5 | Power BI dashboard | Build 3-page dashboard; DAX measures and visual polish | .pbix file + screenshots |
| 6 | Stress test scenario analysis | Implement 4 rate scenarios; qualification/PD trend charts; segment sensitivity | Stress test results + draft section |
| 7 | Integration & documentation | Organize GitHub repo; draft full written report | Complete repo + report draft |
| 8 | Review & wrap-up | Verify full reproducibility; polish report and charts; add limitations section; prepare summary | Final report + 1-page summary |

---

## 11. Risks and Limitations

### 11.1 Methodological limitations

- Cross-country data mapping is inherently an approximation; GDS/TDS accuracy is limited by missing income, property tax, and heating detail in Freddie Mac data
- The 90-day delinquency default definition is one industry convention among several
- A single origination year may not capture a full economic cycle
- Stress scenarios apply a simplified parallel rate shock, without modeling income growth or house price interaction effects

### 11.2 Project management risks

- The 8-week timeline is tight; if data cleaning runs long, reduce polish on later modules (e.g., fewer XGBoost tuning rounds) rather than cutting core deliverables
- Power BI and stress test modules can be partially parallelized if needed to preserve buffer time in week 8

---

## 12. Final Deliverables Checklist

- GitHub code repository (all scripts/notebooks, README with methodology and reproduction steps)
- Data dictionary (all raw and derived fields, definitions, formulas, units, sources)
- Model comparison report (AUC/KS/Gini, interpretability discussion)
- Power BI dashboard (.pbix, three pages, with exported screenshots)
- Stress test results (four-scenario tables, trend charts, segment sensitivity)
- Final written report (Word/PDF, including data compliance and limitations statement)
- One-page project summary (for resume attachment / quick presentation)

---

## Appendix A: Key Reference Data Sources

- Freddie Mac Single-Family Loan-Level Dataset — freddiemac.com (free registration required)
- Bank of Canada Policy Interest Rate — bankofcanada.ca
- CMHC Residential Mortgage Industry Report — cmhc-schl.gc.ca
- Equifax Canada Consumer Debt Trends Report — equifax.ca
- OSFI Guideline B-20: Residential Mortgage Underwriting Practices and Procedures — osfi-bsif.gc.ca

## Appendix B: Core Formula Reference

```
Monthly payment (annuity formula): M = P × [r(1+r)^n] / [(1+r)^n − 1]
GDS_approx = monthly payment ÷ borrower monthly income (or TDS_approx × 0.6 as an approximation)
TDS_approx = original DTI bucket midpoint
WOE = ln(good_share_in_bin / bad_share_in_bin)
IV = Σ (good_share − bad_share) × WOE, summed across bins
Gini = 2 × AUC − 1
```

## Appendix C: Optional Future Extensions (beyond the 8-week scope)

- Incorporate a house price index (e.g. Teranet–National Bank House Price Index) for a combined rate/price shock scenario
- Deploy the model as a simple Streamlit web app for interactive PD and stress test lookups
- Add SHAP value analysis to deepen XGBoost interpretability
- Extend to multiple origination vintages to test model stability via Population Stability Index (PSI)
