# Used Car Price Prediction using Random Forest Regression

## Project Overview

This project develops a machine learning solution for predicting the selling price of used cars using historical vehicle information. Multiple regression models were evaluated, and a tuned Random Forest Regressor achieved the best predictive performance.

The project demonstrates a complete machine learning workflow including data cleaning, exploratory data analysis, feature engineering, model development, hyperparameter tuning, feature importance analysis, and model evaluation.

---

## Business Problem

Determining a fair resale value for a used vehicle is often challenging due to multiple influencing factors such as vehicle age, showroom price, mileage, fuel type, transmission type, and ownership history.

The objective of this project is to build a predictive model capable of estimating the selling price of a used car based on these characteristics.

---

## Dataset

**Source:** Kaggle - Used Car Price Prediction

Dataset Link:

https://www.kaggle.com/datasets/pushpakhinglaspure/used-car-price-prediction

### Dataset Summary

| Attribute       | Value         |
| --------------- | ------------- |
| Records         | 301           |
| Features        | 9             |
| Target Variable | Selling_Price |

### Features

| Feature       | Description               |
| ------------- | ------------------------- |
| Car_Name      | Vehicle Model             |
| Year          | Manufacturing Year        |
| Selling_Price | Selling Price (Target)    |
| Present_Price | Current Showroom Price    |
| Kms_Driven    | Distance Driven           |
| Fuel_Type     | Fuel Type                 |
| Seller_Type   | Dealer / Individual       |
| Transmission  | Manual / Automatic        |
| Owner         | Number of Previous Owners |

---

## Project Workflow

### 1. Data Understanding

* Dataset inspection
* Data type validation
* Missing value analysis
* Duplicate detection

### 2. Data Cleaning

* Removed duplicate records
* Verified data quality

### 3. Exploratory Data Analysis

* Target variable distribution
* Categorical feature analysis
* Correlation analysis
* Relationship exploration

### 4. Feature Engineering

Created a new feature:

```python
Car_Age = Current_Year - Year
```

Removed:

```python
Year
```

Applied One-Hot Encoding for categorical variables.

### 5. Model Development

The following models were trained and evaluated:

* Linear Regression
* Decision Tree Regressor
* Random Forest Regressor

### 6. Hyperparameter Tuning

GridSearchCV with 5-Fold Cross Validation was used to optimize the Random Forest model.

Parameters tuned:

```python
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10, 15, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}
```

### 7. Model Evaluation

Evaluation metrics:

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* R² Score

---

## Project Structure

```text
used-car-price-prediction/

├── data
│   ├── raw
│   └── processed
│
├── notebooks
│   ├── 01_data_understanding_and_cleaning.ipynb
│   ├── 02_eda_and_feature_engineering.ipynb
│   ├── 03_preprocessing_and_baseline_models.ipynb
│   ├── 04_random_forest_model.ipynb
│   ├── 05_hyperparameter_tuning_and_feature_importance.ipynb
│   └── 06_final_evaluation.ipynb
│
├── reports
│
├── README.md
│
└── requirements.txt
```

---

## Model Performance

### Baseline Models

| Model                   | MAE    | RMSE   | R² Score |
| ----------------------- | ------ | ------ | -------- |
| Linear Regression       | 2.0349 | 3.0374 | 0.5995   |
| Decision Tree Regressor | 0.7220 | 1.2947 | 0.9272   |

### Random Forest Performance

| Model                   | MAE    | RMSE   | R² Score |
| ----------------------- | ------ | ------ | -------- |
| Random Forest Regressor | 0.6237 | 0.9007 | 0.9648   |

### Tuned Random Forest Performance

| Model               | MAE    | RMSE   | R² Score |
| ------------------- | ------ | ------ | -------- |
| Tuned Random Forest | 0.6222 | 0.8952 | 0.9652   |

---

## Feature Importance

Top predictors identified by the Random Forest model:

| Rank | Feature       | Importance |
| ---- | ------------- | ---------- |
| 1    | Present_Price | 0.8640     |
| 2    | Car_Age       | 0.0580     |
| 3    | Kms_Driven    | 0.0323     |
| 4    | Owner         | 0.0005     |

### Key Insight

The current showroom price of the vehicle is the strongest predictor of resale value, contributing over 86% of the model's predictive importance.

---

## Key Results

* Random Forest significantly outperformed Linear Regression.
* Hyperparameter tuning improved model performance.
* The final model achieved an R² score of **96.52%**.
* Present Price was identified as the dominant predictive feature.
* The model demonstrates strong predictive capability on unseen data.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/used-car-price-prediction.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run notebooks sequentially from:

```text
01 → 02 → 03 → 04 → 05 → 06
```

---

## Future Improvements

* Streamlit deployment
* XGBoost implementation
* LightGBM comparison
* SHAP explainability analysis
* Larger dataset evaluation
* Automated ML pipeline

---

## Author

**Muhammed Dhanish K**

M.Sc. Applied Statistics and Data Analytics

Machine Learning | Data Science | Statistics | AI

