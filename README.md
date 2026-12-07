# BankAI – Intelligent Banking & Risk Analysis Platform

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Credit%20Risk-blue)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Final%20Model-green)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Project Overview

BankAI is an academic machine learning project designed to investigate credit risk and predict payment difficulties among loan applicants.

The project implements a comprehensive machine learning workflow, including data understanding, data cleaning, exploratory data analysis, preprocessing, feature engineering, baseline modelling, advanced model training, hyperparameter optimization, and final model evaluation.

Using the Home Credit Default Risk dataset, BankAI compares multiple classification algorithms and investigates the trade-off between overall classification accuracy and minority-class detection.

## Project Objectives

- Develop a machine learning workflow for credit risk prediction.
- Investigate financial and demographic factors associated with payment difficulties.
- Identify and address data-quality problems.
- Generate meaningful financial features through feature engineering.
- Investigate class imbalance and alternative classification thresholds.
- Compare baseline and advanced machine learning algorithms.
- Select a final model based on validation performance.
- Evaluate and interpret model performance using multiple classification metrics.

## Dataset

The project uses the publicly available Home Credit Default Risk dataset from Kaggle.

| Dataset Information | Value |
|---|---:|
| Total Applications | 307,511 |
| Original Dataset Columns | 122 |
| Cleaned Dataset Columns | 123 |
| Predictors After Cleaning | 121 |
| Positive Class Ratio | 8.07% |
| Negative Class Ratio | 91.93% |
| Training Samples | 215,257 |
| Validation Samples | 46,127 |
| Test Samples | 46,127 |

**Target Variable**

- TARGET = 0: No recorded payment difficulties.
- TARGET = 1: Recorded payment difficulties.

Dataset source: [Home Credit Default Risk – Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data)

## Project Workflow

### 1. Data Understanding and Cleaning

- Dataset structure and data-type analysis
- Missing-value investigation
- Duplicate and identifier validation
- Outlier analysis
- Employment anomaly detection
- Treatment of 55,374 special employment values
- Data integrity verification

### 2. Exploratory Data Analysis

- Target distribution and class imbalance
- Numerical and categorical feature distributions
- Financial variable analysis
- Age and employment analysis
- External credit score investigation
- Missing-value associations
- Correlation analysis
- Data visualizations and interpretation

### 3. Preprocessing and Feature Engineering

Model-specific preprocessing strategies were implemented to ensure consistent and reproducible transformations.

The preprocessing techniques include:

- Median imputation
- Categorical missing-value handling
- One-Hot Encoding
- StandardScaler for Logistic Regression
- ColumnTransformer
- Reusable preprocessing pipelines
- Training-only fitting to reduce data leakage

The project generated 19 additional engineered features and replaced day-based age and employment variables with year-based representations.

| Feature Category | Additional Features |
|---|---:|
| Financial and Employment Ratios | 6 |
| External Score Summaries | 4 |
| Missingness Features | 5 |
| Logarithmic Transformations | 4 |
| Total | 19 |

The engineered feature configuration contains 140 predictors, expanding to 270 transformed columns after one-hot encoding.

### 4. Machine Learning Models

The following model families and configurations were investigated:

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM
- CatBoost
- Soft Voting Ensemble

The experimental workflow includes class weighting, original-versus-engineered feature comparisons, stratified cross-validation, randomized hyperparameter search for selected models, and classification-threshold optimization.

## Model Comparison

The table below summarizes representative validation results from the recorded experiments at their selected operating thresholds.

| Model | Accuracy | Recall | ROC-AUC |
|---|---:|---:|---:|
| LightGBM Baseline | 85.03% | 43.07% | 0.7670 |
| XGBoost Tuned | 85.01% | 42.83% | 0.7666 |
| Soft Voting Ensemble | 85.01% | 42.64% | 0.7678 |
| CatBoost Baseline | 85.00% | 42.11% | 0.7639 |
| Logistic Regression Tuned | 85.02% | 40.33% | 0.7518 |
| Random Forest Tuned | 85.01% | 39.82% | 0.7502 |
| Decision Tree Balanced | 85.21% | 35.28% | 0.7194 |

LightGBM Baseline was selected as the final model because it achieved the highest validation recall among the evaluated configurations satisfying the minimum accuracy requirement of 85%.

Although the Soft Voting Ensemble achieved a slightly higher ROC-AUC, LightGBM provided a better recall and F2-score under the selected operating constraint.

## Final Model Performance

**Selected Model:** LightGBM Baseline

**Classification Threshold:** 0.1533

| Evaluation Metric | Final Test Result |
|---|---:|
| Accuracy | 84.86% |
| Precision | 24.73% |
| Recall | 42.80% |
| F1-Score | 0.3135 |
| F2-Score | 0.3734 |
| ROC-AUC | 0.7704 |
| Average Precision | 0.2574 |

### Initial Performance Objectives

| Metric | Target | Final Result |
|---|---:|---:|
| Accuracy | ≥ 85% | 84.86% |
| Recall | ≥ 60% | 42.80% |
| ROC-AUC | ≥ 0.78 | 0.7704 |

The final model demonstrated useful predictive performance, although the initial performance objectives were not achieved simultaneously or individually on the final recorded test evaluation.

## Key Findings

- Accuracy alone is insufficient for evaluating highly imbalanced credit risk datasets.
- Class weighting significantly improves minority-class detection but may reduce overall accuracy.
- Feature engineering provides modest improvements in predictive performance.
- Classification-threshold selection has a significant effect on recall and precision.
- LightGBM provided the best result under the project's selected validation criterion.
- CREDIT_ANNUITY_RATIO was the highest-ranked feature in the final LightGBM split-importance analysis.
- Feature importance describes model usage and does not establish causality.

## Project Structure

```text
BankAI/
│
├── 01_BankAI_Data_Understanding_and_Cleaning.ipynb
├── 02_BankAI_Exploratory_Data_Analysis.ipynb
├── 03_BankAI_Preprocessing_and_Baseline.ipynb
├── 04_BankAI_Model_Training_and_Tuning.ipynb
├── 05_BankAI_Model_Evaluation_and_Selection.ipynb
│
├── data/
├── artifacts/
│   ├── baseline/
│   ├── advanced/
│   └── final/
├── models/
│   ├── baseline/
│   └── advanced/
│
├── requirements.txt
└── README.md
```

## Technologies and Libraries

- Python
- Jupyter Notebook
- PyCharm
- NumPy
- Pandas
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- XGBoost
- LightGBM
- CatBoost
- Joblib

## Installation and Usage

Clone or download this repository.

Create a Python environment compatible with the project dependencies.

Install the required libraries:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Obtain the required dataset from Kaggle and place it in the appropriate data directory if it is not included in the repository.

The notebooks are organized in numerical order, representing the complete machine learning workflow.

**Important:** Notebook 04 contains computationally expensive historical training and hyperparameter-search experiments. Existing model artifacts and archived results should be reused where available to avoid unnecessary retraining. Some historical experiments are represented by saved metrics rather than fitted model objects.

Notebook 05 performs final evaluation using the saved selected model and configuration without additional model training.

## Project Contributions and Learning Outcomes

BankAI demonstrates an end-to-end approach to solving a realistic imbalanced classification problem.

Through this project, the team gained practical experience in:

- Data analysis and statistical interpretation
- Data cleaning and validation
- Feature engineering
- Reproducible preprocessing pipelines
- Class imbalance management
- Supervised machine learning
- Hyperparameter optimization
- Model comparison and selection
- Classification-threshold optimization
- Performance evaluation and interpretation
- Responsible and ethical machine learning

## Limitations and Future Work

Potential improvements include:

- Additional Home Credit historical data sources
- Alternative class imbalance techniques such as SMOTE or SMOTENC
- More extensive hyperparameter optimization
- Probability calibration
- SHAP-based model explanations
- Subgroup fairness evaluation
- Independent external validation
- Cost-sensitive classification
- Development of an interactive risk-analysis dashboard

Earlier inspection of test results during project development limits the independence of the final recorded test evaluation. Future experiments should preserve a completely untouched holdout dataset.

## Academic Information

**University:** Fatih Sultan Mehmet Vakıf University

**Faculty:** Faculty of Engineering

**Course:** Learning from Data

### Project Team

| Team Member | Primary Responsibility |
|---|---|
| Sevde Zeynep Sütçü | Data Understanding, Data Cleaning and EDA |
| Rümeysa Elif Koçak | Preprocessing, Feature Engineering and Baseline Modelling |
| Senanur Durdu | Advanced Model Training, Optimization and Evaluation |

## Responsible Use

BankAI was developed for academic and educational purposes. The current implementation is a machine learning prototype rather than a production-ready banking platform.

Its predictions should not be used as the sole basis for real-world lending decisions. Operational deployment would require additional validation, fairness assessment, privacy safeguards, regulatory review and human oversight.

## Acknowledgements

Home Credit Group and Kaggle for providing the dataset, and the open-source Python machine learning community for the libraries and technical resources used throughout the project.

ChatGPT was used to support technical explanations, conceptual understanding and documentation preparation.

---

**BankAI – Intelligent Banking & Risk Analysis Platform**

*An academic machine learning approach to data-driven credit risk analysis.*
