# Heart Disease Prediction using Machine Learning

## Live Demo

Try the application:
https://heart-disease-lr.streamlit.app/

## Overview
A machine-learning classification project using the UCI Heart Disease dataset to compare models for predicting the presence of heart disease. This project is for educational purposes, not clinical use.

## Dataset
- Source: UCI Machine Learning Repository (Heart Disease dataset, repository ID 45)
- Rows: 303
- Features: 13
- Target: binary (`0`: no disease; `1`: disease present)

## Workflow
1. Data inspection and exploratory analysis
2. Missing-value handling and feature preprocessing
3. Stratified train/test split
4. Model training and comparison
5. Grid-search hyperparameter tuning
6. Repeated stratified cross-validation
7. Evaluation and error analysis
8. Permutation importance
9. Pipeline saving
    
## Project Visualizations

## Exploratory Data Analysis

### Target Distribution
![Target Distribution](images/target%20distribution.png)

### Numerical Feature Distributions
![Numerical Distributions](images/univariate%20numerical.png)

### Categorical Feature Distributions
![Categorical Distributions](images/unvariate%20categorical.png)

### Numerical Features vs Target
![Numerical vs Target](images/bivariate%20numerical%20vs%20target.png)

### Categorical Features vs Target
![Categorical vs Target](images/bivariate%20categorical%20vs%20target.png)

### Outliers
![Outliers](images/outliers.png)

### Correlation Heatmap
![Correlation Heatmap](images/correlation.png)

### Pairplot
![Pairplot](images/pairplot.png)

## Model Evaluation

### Model Comparison
![Model Comparison](images/model-comparison.png)

### Logistic Regression Confusion Matrix
![Confusion Matrix](images/lr-confusion-matrix.png)

### Logistic Regression ROC Curve
![ROC Curve](images/ROC.png)

### Random Forest Feature Importance
![Random Forest Feature Importance](images/random%20forest%20feature%20importance.png)

### Permutation Feature Importance
![Permutation Feature Importance](images/permutation%20feature%20importance.png)

## Models
Logistic Regression, KNN, SVM, Decision Tree, and Random Forest.

## Test-set results
| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| KNN | 90.16% | 86.7% | 92.9% | 89.7% |
| Random Forest | 88.52% | 83.9% | 92.9% | 88.1% |
| Logistic Regression | 86.89% | 83.3% | 89.3% | 86.2% |
| SVM | 85.25% | 78.8% | 92.9% | 85.2% |

Repeated stratified CV (5 folds x 3 repeats): Logistic Regression had the highest mean accuracy (82.23%). Test-set accuracy and CV performance are reported separately.

## Repository layout
- `notebooks/`: notebook workflow
- `models/`: saved pipelines (add locally after saving)
- `reports/`: documentation
- `images/`: exported figures
- `data/`: data files (add only if redistribution is permitted)

## Run
Install dependencies: `pip install -r requirements.txt`. Open the notebook in Jupyter or Kaggle.

## Disclaimer
This is an educational project. It is not a medical device and should not be used for diagnosis or clinical decisions.
