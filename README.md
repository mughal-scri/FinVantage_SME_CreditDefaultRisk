<div align="center">

# FinVantage SME Credit Default Risk

**End-to-End Machine Learning Solution — Capital Youth Expo 2026 (Qualification Round)**  
*Pak-China Friendship Center, Islamabad • 29 November 2026 • Built by **Team CodingWithAlooBiryani***

[![Python](https://img.shields.io/badge/Python-3.14.4-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7.0-2E7D32?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Nested CV Macro F1](https://img.shields.io/badge/Nested_CV_Macro_F1-0.81885-6D28D9?style=for-the-badge)](#-model-benchmark--validation-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F172A?style=for-the-badge)](LICENSE)

[Overview](#-overview) • [Pipeline Architecture](#-pipeline-architecture) • [Results](#-model-benchmark--validation-results) • [Repository](#-repository-structure) • [Quickstart](#-setup--reproduction) • [License](#-license)

</div>

---

## 📌 Overview

**FinVantage SME Credit Default Risk** is a reproducible tabular machine learning pipeline developed for the **Capital Youth Expo 2026 Qualification Round**. The objective is to predict whether a Small or Medium Enterprise (SME) working-capital loan application will default (`default_risk` $\in \{0, 1\}$), evaluated by **Macro F1 (`f1_macro`)**.

### Key Dataset Characteristics

- **Training Set (`DATA/train.csv`):** `8,000` applications $\times$ `24` columns (`id`, `22` raw features, `default_risk` target) with **`15.76%`** default prevalence and `0` duplicate rows.
- **Test Set (`DATA/test.csv`):** `2,000` applications $\times$ `23` columns (`0` ID overlap with training data).
- **Informative Missingness Signal:** Five features contain missing values, most notably `collateral_value` (`22.27%` missing in train, `21.00%` in test), where missing collateral strongly correlates with default risk:

| Feature | Train Missing % | Test Missing % | Default Rate (Missing) | Default Rate (Present) |
| :--- | :---: | :---: | :---: | :---: |
| `collateral_value` | `22.27%` | `21.00%` | **`34.46%`** | `10.41%` |
| `payment_delay_days_avg` | `7.72%` | `8.60%` | `15.21%` | `15.81%` |
| `credit_score` | `5.85%` | `5.65%` | `16.03%` | `15.75%` |
| `cash_reserve_months` | `4.34%` | `4.15%` | `15.27%` | `15.78%` |
| `overdraft_usage_frequency` | `3.79%` | `3.10%` | `17.49%` | `15.69%` |

---

## 🧭 Pipeline Architecture

The entire workflow lives in [`CodeNotebook.ipynb`](CodeNotebook.ipynb) (`14` streamlined cells) and enforces strict leakage-free preprocessing inside `scikit-learn` `Pipeline` objects.

```mermaid
flowchart LR
    A["Raw SME Data<br/>(22 Features)"] --> B["DomainFeatureEngineer<br/>(56 Features)"]
    B --> C["ColumnTransformer<br/>(Native NaN / Impute + Scale + OHE)"]
    C --> D["5×3 Nested Stratified CV<br/>(6 Candidate Pipelines)"]
    D --> E["Best Model Selection<br/>(LightGBM)"]
    E --> F["Full 8k OOF Calibration<br/>(thr = 0.395)"]
    F --> G["prediction.csv<br/>(2,000 Rows)"]
```

### Domain Feature Engineering (`22` $\rightarrow$ `56` Features)

`DomainFeatureEngineer` is a stateless, schema-validated `BaseEstimator` / `TransformerMixin` producing financial health, debt-service, liquidity, and distress indicators.

<details>
<summary><strong>View Engineered Feature Groups</strong></summary>

1. **Missingness Indicators (`6` features):** `is_collateral_missing`, `is_credit_score_missing`, `is_payment_delay_missing`, `is_cash_reserve_missing`, `is_overdraft_missing`, `total_missing_count`.
2. **Cashflow, Burn & Loan Burden (`12` features):** `monthly_revenue`, `burn_to_monthly_rev`, `burn_deficit`, `net_monthly_cashflow`, `loan_to_revenue`, `loan_to_capital`, `loan_to_bank_balance`, `monthly_loan_principal`, `loan_burden_to_monthly_rev`, `loan_burden_to_balance`, `cashflow_coverage_ratio`, `implied_annual_burn_to_capital`.
3. **Collateral & Liquidity Coverage (`4` features):** `collateral_coverage`, `unsecured_loan_amount`, `collateral_shortfall_ratio`, `balance_to_burn_months`.
4. **Operational Efficiency (`4` features):** `revenue_per_employee`, `capital_per_employee`, `capital_to_revenue`, `rev_per_year_op`.
5. **Ordinal Risk & Financial Distress Interactions (`8` features):** `overdraft_ord`, `tax_risk_ord`, `late_x_delay`, `debt_x_overdraft`, `debt_x_tax`, `distress_index`, `is_negative_margin`, `low_cash_reserve`.

</details>

---

## 📊 Model Benchmark & Validation Results

Models are evaluated on the `6,400`-row development split (`80%` stratified) using **True Nested Stratified Cross-Validation** (`5` outer folds $\times$ `3` inner folds), where the decision threshold optimizing `f1_macro` is tuned exclusively on inner out-of-fold probabilities over `[0.15, 0.80]`.

> **Dummy Majority Baseline Macro F1:** `0.45721`

| Rank | Model | Nested Macro F1 (Mean $\pm$ Std) | Nested F1 @ `0.50` | Nested ROC-AUC | Mean Inner Threshold | Selected |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **LightGBM (Engineered)** | **`0.81885 ± 0.01167`** | `0.81452` | **`0.92559`** | `0.399` | ✅ |
| 2 | Ensemble: Soft Voting (LGB + HistGB + RF) | `0.81458 ± 0.01055` | `0.81491` | `0.92333` | `0.422` | — |
| 3 | HistGradientBoosting (Engineered) | `0.81403 ± 0.01494` | `0.80220` | `0.92374` | `0.341` | — |
| 4 | Random Forest (Engineered) | `0.80485 ± 0.01424` | `0.78967` | `0.91131` | `0.605` | — |
| 5 | Logistic Regression (Engineered) | `0.79954 ± 0.01003` | `0.74720` | `0.90840` | `0.766` | — |
| 6 | Logistic Regression (Raw) | `0.75151 ± 0.00837` | `0.69081` | `0.84797` | `0.732` | — |

> Feature engineering boosts Logistic Regression Macro F1 by **`+0.04803`** (`0.75151` $\rightarrow$ `0.79954`), while `LightGBM (Engineered)` is selected over the soft-voting ensemble because the ensemble does not exceed `ENSEMBLE_MIN_GAIN = 0.001`.

### Holdout Split & Full-Data Calibration

| Evaluation Stage | Macro F1 | ROC-AUC | Threshold | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Holdout (`1,600` rows)** | `0.81484` | `0.91283` | `0.465` | vs `0.80503` @ `0.50` (`91%` overall accuracy) |
| **Full 8k 5-Fold OOF Calibration** | **`0.82151`** | — | `0.395` | Generates `277` predicted test defaults (`13.85%`) |

<details>
<summary><strong>Holdout Classification Report & Top Risk Drivers</strong></summary>

#### Holdout Classification Report (`1,600` samples, `thr = 0.465`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Solvent (0)` | `0.93` | `0.97` | `0.95` | `1,348` |
| `Default (1)` | `0.80` | `0.59` | `0.68` | `252` |
| **Macro Avg** | **`0.86`** | **`0.78`** | **`0.81`** | `1,600` |

#### Top 5 Holdout Permutation Importance Drivers (`f1_macro`)

| Rank | Raw Feature | Mean Importance |
| :---: | :--- | :---: |
| 1 | `debt_to_equity_ratio` | `0.144149` |
| 2 | `collateral_value` | `0.087057` |
| 3 | `credit_score` | `0.037252` |
| 4 | `tax_compliance_status` | `0.026755` |
| 5 | `loan_term_months` | `0.018949` |

</details>

---

## 📁 Repository Structure

```text
FinVantage_SME_CreditDefaultRisk/
├── CodeNotebook.ipynb            # End-to-end 14-cell Jupyter Notebook
├── DATA/
│   ├── problem_statement.pdf     # Official challenge specification
│   ├── train.csv                 # Labeled training dataset (8,000 rows)
│   ├── test.csv                  # Unlabeled test dataset (2,000 rows)
│   └── sample_submission.csv     # Submission format reference (2,000 rows)
├── requirements.txt              # Pinned Python dependencies
├── LICENSE                       # MIT License
└── README.md
```

---

## ⚙️ Setup & Reproduction

### 1. Environment Stack

Tested on **Python `3.14.4`** with pinned dependencies in [`requirements.txt`](requirements.txt):

| Package | Version | Purpose |
| :--- | :---: | :--- |
| `numpy` / `pandas` / `scipy` | `2.5.5` / `3.1.1` / `1.18.1` | Numerical & tabular processing |
| `scikit-learn` | `1.9.1` | Pipelines, nested CV, RF, HistGB, Logistic Regression |
| `lightgbm` | `4.7.0` | Final gradient-boosted classifier |
| `matplotlib` | `3.11.2` | Confusion matrix & feature-importance plots |
| `ipykernel` / `nbformat` / `nbconvert` | `7.4.0` / `5.11.1` / `7.17.2` | Headless notebook execution |

### 2. Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Execute the Notebook End-to-End

> **Note:** Cell 1 of `CodeNotebook.ipynb` reads from `AI_Challenge/*.csv`. Before running in this repository layout, either update `TRAIN_PATH`, `TEST_PATH`, and `SAMPLE_SUBMISSION_PATH` in Cell 1 to `DATA/...`, or create a symlink (`ln -s DATA AI_Challenge`).

```bash
./.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace CodeNotebook.ipynb --ExecutePreprocessor.timeout=300
```

<details>
<summary><strong>Quick Prediction Verification Snippet</strong></summary>

```bash
./.venv/bin/python -c "
import pandas as pd
sub = pd.read_csv('prediction.csv')
sample = pd.read_csv('DATA/sample_submission.csv')
assert sub.shape == (2000, 2)
assert list(sub.columns) == ['id', 'default_risk']
assert (sub['id'] == sample['id']).all()
assert sub['default_risk'].isna().sum() == 0
assert set(sub['default_risk'].unique()).issubset({0, 1})
print('Verified:', sub.shape, sub['default_risk'].value_counts().to_dict())
"
```

</details>

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.
