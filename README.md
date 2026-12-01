# Fraud Detection with Machine Learning

An explainable machine learning project investigating fraudulent e-commerce and credit card transactions, with an emphasis on leakage-aware feature engineering, imbalanced classification, robust evaluation, and model interpretability.

**Project status:** In active development

## 1. Project Overview

Fraud detection is an imbalanced classification problem. Fraudulent transactions represent a small proportion of overall activity, but failing to identify them can result in financial losses. At the same time, incorrectly flagging legitimate transactions creates unnecessary friction for customers.

This project investigates two fraud detection problems:

- **E-commerce fraud:** Identifying suspicious transactions using transaction, account, device, time, and geographic information.
- **Credit card fraud:** Detecting fraudulent card transactions using anonymized transaction features and transaction amounts.

The objective is to build and evaluate machine learning pipelines that identify fraudulent activity while accounting for the trade-off between fraud detection and false alarms.

## 2. Project Progress

| Component | Status |
|---|---|
| Data loading and validation | Implemented for current EDA |
| E-commerce data cleaning | Completed |
| E-commerce exploratory analysis | Completed |
| Time-based feature engineering | Implemented |
| Point-in-time device-sharing features | Implemented |
| Credit card exploratory analysis | In progress |
| Model development and comparison | Planned |
| Threshold optimization | Planned |
| Model explainability | Planned |
| Error analysis | Planned |
| API deployment | Future extension |

## 3. E-commerce Fraud: Exploratory Findings

The e-commerce dataset contains **151,112 transactions**, including 14,151 fraudulent transactions (9.36%).

Exploratory analysis identified two potentially informative fraud signals.

### 3.1 Time Since Signup

Transactions occurring within one hour of account signup show a reported fraud rate of **99.52%**, compared with approximately 3.9–4.6% for transactions occurring later.

This feature captures 53.73% of fraudulent transactions in the dataset.

### 3.2 Prior Device Sharing

Transactions involving devices previously used by multiple accounts show a reported fraud rate of **61.93%**, compared with 4.35% for transactions without prior device sharing.

Although only 8.7% of transactions involve previously shared devices, this group contains 57.58% of all fraudulent transactions.

The feature is designed using historical transaction information available before the current transaction, rather than global statistics calculated over the complete dataset.

### 3.3 Combined Screening Signals

| Screening rule | Precision | Fraud recall |
|---|---:|---:|
| Signup within one hour | 99.52% | 53.73% |
| Previously shared device | 61.93% | 57.58% |
| Either signal | 63.85% | 62.98% |
| Both signals | 100% | 48.34% |

These figures represent exploratory screening rules, not trained machine learning model performance.

The combined signals identify 62.98% of fraudulent transactions, leaving 37.02% undetected by these rules. This provides a useful motivation for subsequent model development.

### 3.4 Additional Findings

- Purchase value and age show limited individual correlation with fraud.
- Fraud rates vary across countries.
- Unknown IP locations have a slightly lower observed fraud rate than known locations.
- Traffic source, purchase hour, and weekday show smaller differences in fraud rates.

## 4. Feature Engineering

Reusable feature-engineering modules are maintained separately from exploratory notebooks.

| Module | Responsibility |
|---|---|
| `src/features/time_features.py` | Signup-to-purchase duration and calendar-based features |
| `src/features/velocity_features.py` | Historical device-sharing features |

Key engineering decisions:

- Preserve transaction timestamps.
- Calculate device reuse using prior transaction history.
- Avoid per-user transaction history features because every user ID is unique in this dataset.
- Preserve unknown geographic locations as a separate category.
- Avoid using future information when constructing historical features.

## 5. Modeling Strategy

The modeling stage will compare different approaches rather than assume that one algorithm or imbalance-handling technique is optimal.

Planned experiments include:

- Logistic Regression as an interpretable baseline.
- Random Forest and XGBoost as nonlinear model candidates.
- Class weighting, SMOTENC, and no-resampling baselines.
- Stratified cross-validation.
- Preprocessing and resampling restricted to training folds.
- Decision-threshold selection based on precision, recall, and false-positive/false-negative trade-offs.

### Evaluation Metrics

Accuracy will not be the primary evaluation metric because of class imbalance.

The main evaluation metrics will include:

- Precision
- Recall
- F1-score
- Area Under the Precision-Recall Curve (PR-AUC)
- ROC-AUC
- Confusion matrix
- False-positive and false-negative analysis

An additional evaluation will investigate model performance on transactions that do not trigger either of the two strongest exploratory signals.

## 6. Explainability and Error Analysis

The planned explainability stage will investigate:

- Global feature importance.
- Individual prediction explanations using SHAP.
- False-positive and false-negative cases.
- Model behavior across relevant transaction segments.

The goal is to understand not only how well the models perform, but also which transaction characteristics influence their predictions.

## 7. Project Structure

The following represents the current repository organization:

```text
Fraud-Detection-ML-V2/
│
├── Notebooks/
│   ├── 01_eda_ecommerce.ipynb
│   └── 02_02_eda_creditcard.ipynb
│
├── artifacts/
│   └── figures/
│
├── data/
│   └── raw/                 # Local datasets, not committed
│
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── explainability/
│   ├── features/
│   ├── models/
│   ├── preprocessing/
│   ├── resampling/
│   └── utils/
│
├── tests/
│   └── test_velocity_features.py
│
├── reports/
├── config.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

The structure will evolve as modeling, evaluation, and deployment components are implemented.

## 8. Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Matplotlib and Seaborn
- Jupyter Notebook
- SHAP
- Pytest

## 9. Getting Started

### Clone the repository

```bash
git clone https://github.com/ruhamds/Fraud-Detection-ML-V2.git
cd Fraud-Detection-ML-V2
```

### Create a virtual environment

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Prepare the datasets

Place the required datasets in `data/raw/`:

- `Fraud_Data.csv`
- `IpAddress_to_Country.csv`
- `creditcard.csv`

The raw datasets are excluded from this repository and must be obtained separately.

### Explore the notebooks

```bash
jupyter notebook
```

Start with the e-commerce exploratory analysis notebook.

## 10. Limitations and Considerations

- The e-commerce dataset contains unusually strong relationships between certain features and fraud labels. These patterns may reflect dataset-specific characteristics and should not automatically be generalized to real-world fraud systems.
- Transactions involving the same devices may be correlated. Random train/test splits could overestimate generalization performance.
- Approximately 14.54% of e-commerce IP addresses could not be matched to the supplied geographic lookup table.
- Historical feature generation must respect transaction ordering and the information available at prediction time.
- Exploratory screening results are not a substitute for evaluation on unseen data.

## 11. Repository

[GitHub: Fraud Detection ML V2](https://github.com/ruhamds/Fraud-Detection-ML-V2)