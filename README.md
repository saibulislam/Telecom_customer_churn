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
| Accuracy | 74% | 79% |
| Churn Precision | 51% | 49% |
| Churn Recall | 79% | 79% |
| Churn F1-score | 62% | 60% |
| ROC-AUC | 0.8414 | 0.8224 |
| 5 Fold CV ROC-AUC | 0.845 ± 0.011 | 0.822 ± 0.014 |

- LR at the default 0.5 threshold; RF at threshold 0.24, chosen to match LR's recall.
- At matched recall the two models have nearly identical precision. Logistic regression leads by about 0.02 ROC-AUC under 5-fold CV.

  <img width="900" height="750" alt="roc" src="https://github.com/user-attachments/assets/2d6b8b9b-1973-47e6-83da-3ceb1486c46c" />
![ROC curve](images/roc.png)

<img width="900" height="750" alt="pr_curve" src="https://github.com/user-attachments/assets/d09db415-126a-49b9-ae0a-fb179154252c" />
![Precision-recall curve](images/pr_curve.png)

<img width="1500" height="600" alt="confusion_matrices" src="https://github.com/user-attachments/assets/def0db49-3e7c-457f-81cd-5be3bb1a681b" />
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
- Jupyter Notebook
- Google Colab

## Repository Structure

```text
telecom-customer-churn
│
├── Telecom_customer_churn.ipynb
│
├── README.md
├── requirements.txt
└── .gitignore
```


## Author

**Saibul Islam**

GitHub: [@saibulislam](https://github.com/saibulislam)
