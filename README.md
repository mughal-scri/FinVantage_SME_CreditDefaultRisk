<div align="center">

# FinVantage SME Credit Default Risk

**End-to-End Machine Learning Solution for SME Working-Capital Default Prediction**  
Capital Youth Expo 2026 — Qualification Round • Pak-China Friendship Center, Islamabad • 29 November 2026  
Built by **Team CodingWithAlooBiryani**

[![Python](https://img.shields.io/badge/Python-3.14.4-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7.0-2E7D32?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Nested CV Macro F1](https://img.shields.io/badge/Nested_CV_Macro_F1-0.81885-6D28D9?style=for-the-badge)](#model-benchmark--validation)
[![Full OOF Macro F1](https://img.shields.io/badge/8k_OOF_Macro_F1-0.82151-0284C7?style=for-the-badge)](#holdout--calibration-performance)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F172A?style=for-the-badge)](LICENSE)

[Overview](#overview) • [Methodology](#methodology--pipeline) • [Benchmarks](#model-benchmark--validation) • [Visual Analysis](#visual-analysis) • [Repository](#repository-structure) • [Quickstart](#setup--reproduction)

</div>

---

## Overview

Small and Medium Enterprises (SMEs) seeking working-capital loans often exhibit complex financial signals—spanning cash burn, collateral gaps, tax compliance, and overdraft behavior—where class imbalance makes naive accuracy misleading. This repository presents a leak-free, reproducible tabular machine learning pipeline predicting `default_risk ∈ {0, 1}` and optimized specifically for **Macro F1 (`f1_macro`)**.

### Dataset Summary & Key Signal

| Split | Shape | Target / Notes |
| :--- | :--- | :--- |
| **Training (`DATA/train.csv`)** | `8,000 × 24` | `22` raw features, `0` duplicate rows, **`15.76%`** default rate |
| **Test (`DATA/test.csv`)** | `2,000 × 23` | `0` ID overlap with training data |
| **Submission (`prediction.csv`)** | `2,000 × 2` | `277` predicted defaults (**`13.85%`**), `0` nulls |

A critical early EDA finding is **informative missingness**: `collateral_value` is missing in `22.27%` of training applications (`21.00%` in test), and applications lacking collateral default at **`34.46%`** compared to **`10.41%`** when collateral is reported—more than a 3× risk jump.

| Feature with Missing Values | Train Missing % | Test Missing % | Default Rate (Missing) | Default Rate (Present) |
| :--- | :---: | :---: | :---: | :---: |
| `collateral_value` | `22.27%` | `21.00%` | **`34.46%`** | `10.41%` |
| `payment_delay_days_avg` | `7.72%` | `8.60%` | `15.21%` | `15.81%` |
| `credit_score` | `5.85%` | `5.65%` | `16.03%` | `15.75%` |
| `cash_reserve_months` | `4.34%` | `4.15%` | `15.27%` | `15.78%` |
| `overdraft_usage_frequency` | `3.79%` | `3.10%` | `17.49%` | `15.69%` |

---

## Methodology & Pipeline

The entire workflow is self-contained inside [`CodeNotebook.ipynb`](CodeNotebook.ipynb) (`14` cells) with every preprocessing and feature-generation step wrapped inside `scikit-learn` `Pipeline` objects to eliminate data leakage across cross-validation folds.

```mermaid
flowchart LR
    A["Raw Data<br/>(22 Features)"] --> B["DomainFeatureEngineer<br/>(56 Features)"]
    B --> C["ColumnTransformer<br/>(Native NaN / Impute + OHE)"]
    C --> D["5×3 Nested Stratified CV<br/>(6 Candidate Models)"]
    D --> E["Model Selection<br/>(LightGBM)"]
    E --> F["Full 8k OOF Thresholding<br/>(thr = 0.395)"]
    F --> G["prediction.csv<br/>(2,000 Predictions)"]
```

### Domain Feature Engineering (`22 → 56` Features)

`DomainFeatureEngineer` is a stateless, schema-validated `BaseEstimator` / `TransformerMixin` that adds `34` domain-grounded credit-risk features:

- **Missingness Flags (`6`):** Explicit binary indicators for all five nullable columns plus `total_missing_count`.
- **Cashflow, Burn & Debt Service (`12`):** `monthly_revenue`, `burn_to_monthly_rev`, `burn_deficit`, `net_monthly_cashflow`, `loan_to_revenue`, `loan_to_capital`, `loan_to_bank_balance`, `monthly_loan_principal`, `loan_burden_to_monthly_rev`, `loan_burden_to_balance`, `cashflow_coverage_ratio`, and `implied_annual_burn_to_capital`.
- **Collateral & Liquidity Coverage (`4`):** `collateral_coverage`, `unsecured_loan_amount`, `collateral_shortfall_ratio`, and `balance_to_burn_months`.
- **Operational Efficiency (`4`):** `revenue_per_employee`, `capital_per_employee`, `capital_to_revenue`, and `rev_per_year_op`.
- **Ordinal Risk & Composite Distress (`8`):** `overdraft_ord`, `tax_risk_ord`, `late_x_delay`, `debt_x_overdraft`, `debt_x_tax`, `distress_index`, `is_negative_margin`, and `low_cash_reserve`.

---

## Model Benchmark & Validation

All six candidate pipelines were evaluated on the `6,400`-row stratified development split (`80%`) via **True Nested Stratified Cross-Validation** (`5` outer folds × `3` inner folds). For each outer fold, the decision threshold maximizing `f1_macro` over `[0.15, 0.80]` was selected strictly from inner out-of-fold probabilities.

> **Dummy Majority Baseline Macro F1:** `0.45721`

| Rank | Model | Nested Macro F1 (Mean ± Std) | Nested F1 @ `0.50` | Nested ROC-AUC | Mean Inner Threshold | Selected |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **LightGBM (Engineered)** | **`0.81885 ± 0.01167`** | `0.81452` | **`0.92559`** | `0.399` | ✅ |
| 2 | Ensemble: Soft Voting (LGB + HistGB + RF) | `0.81458 ± 0.01055` | `0.81491` | `0.92333` | `0.422` | — |
| 3 | HistGradientBoosting (Engineered) | `0.81403 ± 0.01494` | `0.80220` | `0.92374` | `0.341` | — |
| 4 | Random Forest (Engineered) | `0.80485 ± 0.01424` | `0.78967` | `0.91131` | `0.605` | — |
| 5 | Logistic Regression (Engineered) | `0.79954 ± 0.01003` | `0.74720` | `0.90840` | `0.766` | — |
| 6 | Logistic Regression (Raw) | `0.75151 ± 0.00837` | `0.69081` | `0.84797` | `0.732` | — |

**Key Takeaways:**
- Domain feature engineering lifts Logistic Regression Macro F1 by **`+0.04803`** (`0.75151 → 0.79954`) and ROC-AUC from `0.84797` to `0.90840`.
- `LightGBM (Engineered)` achieves both the highest Nested Macro F1 (`0.81885`) and highest ROC-AUC (`0.92559`), outperforming the soft-voting ensemble (`ENSEMBLE_MIN_GAIN = 0.001` rule).

---

## Holdout & Calibration Performance

After model selection, the winning LightGBM pipeline was evaluated on the unseen `1,600`-row (`20%`) stratified holdout split using the `5`-fold OOF threshold learned on the `6,400`-row development split (`thr = 0.465`), then recalibrated on the full `8,000`-row training set (`thr = 0.395`) before generating `prediction.csv`.

| Evaluation Stage | Macro F1 | ROC-AUC | Threshold | Summary |
| :--- | :---: | :---: | :---: | :--- |
| **Holdout (`1,600` rows)** | `0.81484` | `0.91283` | `0.465` | Improves over `0.80503` @ `0.50` (`91%` overall accuracy) |
| **Full 8k 5-Fold OOF Calibration** | **`0.82151`** | — | `0.395` | Predicts `277 / 2,000` test defaults (`13.85%`) |

<details>
<summary><strong>Holdout Classification Report (1,600 samples, thr = 0.465)</strong></summary>

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Solvent (0)` | `0.93` | `0.97` | `0.95` | `1,348` |
| `Default (1)` | `0.80` | `0.59` | `0.68` | `252` |
| **Macro Avg** | **`0.86`** | **`0.78`** | **`0.81`** | `1,600` |
| **Weighted Avg** | `0.91` | `0.91` | `0.91` | `1,600` |

</details>

---

## Visual Analysis

### 1. Holdout Confusion Matrix (`thr = 0.465`)

On the `1,600`-row holdout set, the calibrated LightGBM model correctly identifies `1,311` solvent businesses (`97%` recall) and `149` defaults (`80%` precision), limiting false alarms to `37` solvent SMEs.

<p align="center">
  <img src="assets/confusion_matrix.png" alt="Holdout Confusion Matrix at threshold 0.465" width="480" />
</p>

### 2. Feature Importance: Permutation vs. LightGBM Split Gain

Comparing **holdout permutation importance** (raw input level) against **LightGBM split gain** (engineered feature level) confirms the value of the domain transformations:
- On raw inputs, `debt_to_equity_ratio` (`0.144149`), `collateral_value` (`0.087057`), `credit_score` (`0.037252`), and `tax_compliance_status` (`0.026755`) drive out-of-sample Macro F1.
- Inside LightGBM splits, the engineered composite **`distress_index`** dominates total split gain, complemented by `collateral_shortfall_ratio`, `debt_x_tax`, `collateral_coverage`, `unsecured_loan_amount`, and `balance_to_burn_months`.

<p align="center">
  <img src="assets/feature_importance.png" alt="Holdout Permutation Importance and LightGBM Split Gain" width="900" />
</p>

---

## Repository Structure

```text
FinVantage_SME_CreditDefaultRisk/
├── assets/
│   ├── confusion_matrix.png      # Holdout confusion matrix exported from notebook
│   └── feature_importance.png    # Holdout permutation & LightGBM split gain plots
├── DATA/
│   ├── problem_statement.pdf     # Official competition problem statement
│   ├── train.csv                 # Labeled training dataset (8,000 rows)
│   ├── test.csv                  # Unlabeled test dataset (2,000 rows)
│   └── sample_submission.csv     # Reference submission schema (2,000 rows)
├── CodeNotebook.ipynb            # End-to-end 14-cell ML notebook
├── prediction.csv                # Final test predictions (2,000 rows)
├── requirements.txt              # Pinned Python dependencies
├── LICENSE                       # MIT License
└── README.md
```

---

## Setup & Reproduction

### 1. Create Virtual Environment & Install Dependencies

Tested on **Python `3.14.4`** with exact package versions pinned in [`requirements.txt`](requirements.txt) (`numpy==2.5.5`, `pandas==3.1.1`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `lightgbm==4.7.0`, `matplotlib==3.11.2`, `ipykernel==7.4.0`, `nbformat==5.11.1`, `nbconvert==7.17.2`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the Notebook End-to-End

Execute [`CodeNotebook.ipynb`](CodeNotebook.ipynb) headlessly to reproduce validation metrics and regenerate [`prediction.csv`](prediction.csv):

```bash
./.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace CodeNotebook.ipynb --ExecutePreprocessor.timeout=300
```

<details>
<summary><strong>Verify Generated Submission Format</strong></summary>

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

## License

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.
