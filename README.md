# Canadian Mortgage Default Risk Analysis

An end-to-end credit risk analysis project that builds a mortgage default prediction pipeline — feature engineering, scorecard modeling, machine learning benchmarking, an interactive dashboard, and interest rate stress testing — using Canadian-style regulatory rules (GDS/TDS, CMHC LTV tiers, OSFI B-20 stress test) applied to a real loan-level dataset.

**Full results are documented in [`docs/Canadian_Mortgage_Default_Risk_Analysis_Final_Report.docx`](docs/Canadian_Mortgage_Default_Risk_Analysis_Final_Report.docx).** This README covers setup and a quick summary; see the final report for full analysis, discussion, and limitations.

---

## Why U.S. data for a Canadian analysis?

No publicly available loan-level Canadian mortgage dataset exists — CMHC, OSFI, and Canadian banks do not release this level of detail. This project uses the **Freddie Mac Single-Family Loan-Level Dataset (SFLLD)**, a real, publicly available U.S. loan-level dataset, and layers Canadian regulatory logic on top:

- **TDS_approx** — mapped from Freddie Mac's original DTI field (closest available equivalent)
- **GDS_approx** — TDS_approx × 0.6 (industry rule-of-thumb ratio)
- **LTV risk tiers** — CMHC-style bands (≤65% / 65–80% / 80–95% / >95%)
- **stress_test_pass** — OSFI B-20-style qualifying rate test: `max(contract rate + 2%, 5.25%)`, requiring GDS ≤ 39% and TDS ≤ 44%

This is a methodological approximation, not a direct estimate of the Canadian market. See the final report, Section 2 and Section 12, for the full discussion of this design choice and its limitations.

---

## Project structure

```
mortgage-risk-project/
├── data/
│   ├── raw/            # Freddie Mac source files go here (not included — see Data Setup below)
│   └── processed/      # Cleaned/derived tables produced by the notebooks (not included — regenerate by running the pipeline)
├── notebooks/          # Sequential Python scripts, 01 through 13 (see Pipeline below)
├── outputs/            # Model outputs: scorecard tables, Power BI source data, stress test results
├── docs/
│   ├── Canadian_Mortgage_Default_Risk_Analysis_Project_Plan.docx    # Original 8-week project plan
│   └── Canadian_Mortgage_Default_Risk_Analysis_Final_Report.docx    # Full results, methodology, and discussion
├── requirements.txt
└── README.md
```

**Note on data:** Freddie Mac's data use agreement does not permit redistribution of the raw files, so `data/raw/` and `data/processed/` are excluded from this repository (see `.gitignore`). Follow the Data Setup steps below to regenerate them locally.

---

## Data setup

1. Register for free access at the [Freddie Mac Single-Family Loan-Level Dataset page](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset).
2. Under **SFLLD Data** → **Standard Dataset Download by Year**, download the **2022 sample file** (`sample_2022.zip`) — a 50,000-loan random sample, sufficient for this analysis. (The full standard file works too, but is several GB and will require re-tuning some of the scripts' assumptions.)
3. Unzip and place the two resulting files in `data/raw/`:
   - `sample_orig_2022.txt` (origination data)
   - `sample_svcg_2022.txt` (loan performance/servicing data)

---

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10–3.12 is recommended. (Note: `scorecardpy` was evaluated for this project but is incompatible with Python 3.14 due to a `pkg_resources`/`setuptools` conflict — WOE/IV and scorecard-point conversion are implemented from first principles in notebooks 04–09 instead, with no loss of functionality.)

---

## Pipeline (run in order from the `notebooks/` folder)

| # | Script | What it does |
|---|---|---|
| 01 | `01_load_data.py` | Loads origination data, cleans Freddie Mac sentinel values (credit_score=9999, orig_dti=999) |
| 02 | `02_build_target.py` | Builds the loan-level `default_flag` target from monthly performance data (90+ day delinquency / foreclosure-related) |
| 03 | `03_feature_engineering.py` | Builds TDS_approx, GDS_approx, LTV tiers, and the B-20 stress_test_pass flag |
| 04 | `04_scorecard_woe.py` | WOE/IV walkthrough for `credit_score` (single-variable example) |
| 05 | `05_ltv_woe.py` | WOE/IV for `orig_ltv` |
| 06 | `06_iv_summary.py` | WOE/IV for all four candidate variables, with a reusable function and final IV ranking |
| 07 | `07_scorecard_model.py` | Fits the logistic regression scorecard on WOE-transformed variables |
| 08 | `08_ablation_test.py` | Tests the marginal AUC contribution of `stress_test_pass` |
| 09 | `09_scorecard_points.py` | Converts model coefficients into a points-based scorecard (PDO=20, base score=600) |
| 10 | `10_xgboost_model.py` | Trains an XGBoost benchmark model with a held-out test set |
| 11 | `11_export_for_powerbi.py` | Fits both models and exports a Power BI-ready CSV |
| 12 | `12_stress_test_scenarios.py` | Runs the four interest-rate stress scenarios (Base / +100 / +200 / +300 bps) |
| 13 | `13_stress_test_by_segment.py` | Breaks the stress test down by LTV tier and credit score tier, with sensitivity ranking |

All scripts assume they are run from inside the `notebooks/` directory (they use relative paths like `../data/...`).

---

## Headline results

| Metric | Value |
|---|---|
| Sample size | 50,000 loans (2022 origination) |
| Overall default rate | 3.43% |
| Logistic regression scorecard AUC | 0.7396 |
| XGBoost benchmark AUC (held-out test set) | 0.7414 |
| B-20 stress test pass rate (baseline) | 39.98% |
| B-20 stress test pass rate (+300 bps scenario) | 17.80% |

The near-identical AUC between the interpretable scorecard and the black-box XGBoost model (a difference of only 0.0018) is the project's central finding on the interpretability/predictive-power tradeoff — see the final report, Section 9, for the full discussion.

---

## Dashboard

A three-page Power BI dashboard (Portfolio Overview / Risk Segmentation / Top Risk Watchlist) was built from `outputs/powerbi_loan_data.csv`. Screenshots and design notes are in the final report, Section 10.

---

## Known limitations

Full details in the final report, Section 12. Briefly:
- U.S. data with Canadian rules mapped on top (methodological approximation, not a direct Canadian estimate)
- `orig_ltv` shows very low standalone predictive power (IV = 0.0086), likely due to Freddie Mac's GSE purchase criteria pre-screening out the highest-LTV loans
- XGBoost's `predict_proba` output is not calibrated (due to `scale_pos_weight`) and should only be used for ranking, not as an absolute probability
- A missing-value handling artifact in XGBoost caused loans with missing `credit_score` to appear disproportionately at the top of the risk-ranked watchlist
- Segment sensitivity rankings should be checked against both absolute and relative framings to avoid base-rate effects (see Section 11.3)
