# Telecom Customer Churn Prediction

A machine learning project to analyze customer churn patterns and predict which customers are likely to leave a telecommunications company. Predicts telecom customer churn with logistic regression (ROC-AUC 0.841, 5-fold CV 0.845). Month-to-month customers churn at 42.7% versus 2.8% for two-year contracts; tenure under 12 months and electronic-check payment are the other highest churn segments.
## Overview

Customer churn occurs when customers stop using a company's services. Understanding the factors associated with churn can help businesses identify customers at risk and improve customer retention.

In this project, I explored the Telco Customer Churn dataset, performed exploratory data analysis (EDA), and built classification models using Scikit-learn.

The main objective was to understand customer churn behavior and compare Logistic Regression and Random Forest models, particularly their ability to identify customers who are likely to churn.

## Dataset

**Telco Customer Churn Dataset**

The dataset contains 7,043 customer records and 21 columns, including:

- Customer demographics
- Tenure
- Contract information
- Internet and phone services
- Payment methods
- Monthly and total charges
- Churn status

**Target variable:** `Churn`

- `Yes` — Customer left the company.
- `No` — Customer stayed with the company.

Dataset: [Telco Customer Churn – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Project Workflow

### 1. Data Loading and Inspection

- Loaded the dataset using Pandas.
- Inspected data types, dataset structure, and sample records.
- Examined invalid values in `TotalCharges`.

### 2. Data Cleaning

- Converted `TotalCharges` from object to numeric using `pd.to_numeric()`.
- Identified 11 invalid values.
- Found that these records had a customer tenure of zero.
- Replaced the resulting missing values with zero.
- Created a binary target column named `Churn_bin`:
  - `1` = Churn
  - `0` = No churn

### 3. Exploratory Data Analysis

Investigated the relationship between customer churn and different features using Pandas grouping, aggregation, filtering, and cross-tabulation.

Some important observations:

| Feature | Observation |
|---|---|
| Contract | Month-to-month customers had a churn rate of approximately 42.7%. |
| Contract | Two-year contract customers had a churn rate of approximately 2.8%. |
| Tenure | Customers with tenure up to 12 months had a churn rate of approximately 47.7%. |
| Payment method | Electronic check users had a churn rate of approximately 45.3%. |
| Internet service | Fiber optic customers had a churn rate of approximately 41.9%. |
| Technical support | Among fiber optic customers, churn was approximately 49.4% without technical support and 22.6% with technical support. |

These findings show associations between customer characteristics and churn, rather than proving that any particular feature causes churn.

### 4. Data Preprocessing

- Removed `customerID` and the original `Churn` column from the model features.
- Separated features (`X`) and target (`Y`).
- Converted categorical variables into numerical features using one-hot encoding.
- Used `drop_first=True` to remove one dummy category per categorical feature.
- Generated 30 model features.
- Split the data into training and testing sets using an 80:20 ratio.
- Used stratified sampling to preserve class proportions.

### 5. Model Training

Two classification algorithms were explored.

**Logistic Regression**

- Trained an initial baseline model.
- Used `StandardScaler` inside a Scikit-learn pipeline.
- Applied `class_weight='balanced'` to address class imbalance.

**Random Forest Classifier**

- Trained an initial baseline model.
- Also experimented with `class_weight='balanced'`.
- Classification threshold chosen from out-of-fold predictions on the training set to match logistic regression's ~79% recall, then applied once to the test set.

### 6. Model Evaluation

Models were evaluated using:

- Confusion Matrix
- Precision
- Recall
- F1-score
- ROC-AUC
- 5-fold cross-validation

Special attention was given to recall because identifying customers who are likely to churn is an important objective of this project.

## Results

### Balanced Models

Evaluation on the test set of 1,409 customers:

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Threshold (out-of-fold) |	0.516 |	0.23 |
| Accuracy | 74% | 72% |
| Churn Precision | 51% | 49% |
| Churn Recall | 78% | 81% |
| Churn F1-score | 62% | 61% |
| ROC-AUC | 0.8414 | 0.8224 |
| 5 Fold CV ROC-AUC | 0.845 ± 0.014 | 0.824 ± 0.012 |
|5-fold CV recall |	0.804 ± 0.021	| 0.474 ± 0.020 |

- Thresholds for both models were chosen on out-of-fold training predictions to target 79% recall (LR 0.516, RF 0.23), then applied once to the test set (1,409 customers). Test recall landed at 78% for LR and 81% for RF, with nearly identical precision (0.51 vs 0.49). RF catches 12 more churners (303 vs 291) at the cost of 43 more false alarms (320 vs 277).

- Logistic regression leads by about 0.02 ROC-AUC on average under 5-fold CV (0.845 vs 0.824). Fold-to-fold spread is 0.012-0.014, so the models are close.

- Note: 5-fold CV recall at the default 0.5 threshold is 0.804 ± 0.021 for LR and 0.474 ± 0.020 for RF. That gap reflects where each model's probabilities fall relative to 0.5, not ranking ability. At the tuned thresholds above, test recall is 0.78 vs 0.81.


![Confusion matrices](images/confusion_matrices.png)

## Feature Analysis

Logistic Regression coefficients were examined to understand how individual features relate to the model's predicted churn probability.

Some observations:

- `InternetService_Fiber optic` had a positive coefficient.
- `Contract_Two year` had a negative coefficient.
- `tenure` had a negative coefficient.
- `TechSupport_Yes` had a negative coefficient.

These coefficients describe relationships learned by the model and should not be interpreted as proof of causation.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Google Colab

## Repository Structure

```text
telecom-customer-churn
│
├── Telecom_customer_churn.ipynb
│
├── Data/
|  └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── README.md
├── requirements.txt
├── images
|    └── confusion_matrices   
└── .gitignore
```


## Author

**Saibul Islam**

GitHub: [@saibulislam](https://github.com/saibulislam)
