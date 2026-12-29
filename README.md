# EV Charging Demand Prediction

## Project Overview

The EV Charging Demand Prediction project focuses on analyzing electric vehicle charging session data and predicting electricity demand using Machine Learning, Time Series Forecasting, and Explainable AI techniques.

The project aims to understand EV charging behavior, predict charging demand, classify demand levels, and provide meaningful insights through an interactive Streamlit dashboard.

## Project Objectives

- Analyze historical EV charging session data.
- Perform data cleaning and preprocessing.
- Identify important patterns and trends using Exploratory Data Analysis.
- Predict EV charging demand using Regression models.
- Classify charging sessions into Normal Demand and High Demand.
- Forecast future charging demand using Time Series Analysis.
- Interpret model predictions using SHAP and LIME.
- Develop an interactive dashboard using Streamlit.

## Dataset Description

The project uses an EV charging session dataset containing 72,856 original records and 13 columns.

The dataset includes information such as:

- UserID
- ChargerID
- ChargerCompany
- Location
- ChargerType
- StartDay
- StartTime
- EndDay
- EndTime
- StartDatetime
- EndDatetime
- Duration
- Demand

After data cleaning, the final dataset contains 72,826 records.

## Data Preprocessing

The following preprocessing operations were performed:

- Duplicate record removal.
- Negative duration removal.
- Date and time conversion.
- Data quality verification.
- Feature engineering.
- Handling categorical and numerical features.

## Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand:

- EV charging demand distribution.
- Charging duration patterns.
- Charger company distribution.
- Charger type distribution.
- Location-based charging patterns.
- Relationships between charging duration and demand.
- Time-based charging behavior.

## Feature Engineering

Additional features were created to improve model performance:

- StartHour
- StartMonth
- StartYear
- DayOfWeek
- IsWeekend
- TimeOfDay
- DurationCategory

These features helped identify temporal patterns and charging behavior.

## Machine Learning Models

### Regression Models

The following algorithms were evaluated:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor
5. XGBoost Regressor
6. LightGBM Regressor

**Best Performing Model: LightGBM**

Evaluation Results:

| Metric | Score |
|---|---:|
| MAE | 3.3611 |
| MSE | 35.3120 |
| RMSE | 5.9424 |
| R² Score | 0.8040 |

The LightGBM regression model achieved an R² score of approximately 80.40%.

### Classification Models

The following classification algorithms were evaluated:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors
5. Support Vector Machine
6. XGBoost Classifier
7. LightGBM Classifier

The classification target was created using the median demand threshold of 14.1.

The two demand categories are:

- Normal Demand
- High Demand

**Selected Classification Model: LightGBM**

Classification Results:

| Metric | Score |
|---|---:|
| Accuracy | 89.64% |
| Precision | 89.86% |
| Recall | 89.64% |
| F1-Score | 89.63% |

## Hyperparameter Tuning

RandomizedSearchCV was used to optimize the LightGBM regression model.

- Parameter combinations: 20
- Cross-validation folds: 3
- Total model fits: 60
- Best Cross-Validation R² Score: 0.7991

The tuning process helped identify suitable model parameters and evaluate their impact on prediction performance.

## Time Series Analysis and Forecasting

Time Series Analysis was performed using daily aggregated EV charging demand.

The analysis included:

- Daily demand aggregation.
- Trend analysis.
- Moving average analysis.
- Weekly demand pattern analysis.
- Augmented Dickey-Fuller stationarity testing.
- First-order differencing.
- Forecasting model evaluation.

Three forecasting methods were evaluated:

1. Naive Forecasting
2. Moving Average Forecasting
3. Exponential Smoothing

**Best Forecasting Method: Naive Forecasting**

Best RMSE: 834.52

## Model Explainability

Explainable AI techniques were implemented to understand model predictions.

### SHAP

SHAP was used to analyze feature importance and understand the contribution of individual features to model predictions.

### LIME

LIME was used to explain individual predictions through local feature contributions.

These techniques improve model transparency and interpretability.

## Streamlit Dashboard

An interactive Streamlit dashboard was developed to integrate the project's analytical and predictive components.

The dashboard includes:

- Data Analysis and Visualization.
- Machine Learning Predictions.
- Regression Predictions.
- Classification Predictions.
- Time Series Forecasting.
- Model Explainability.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- LightGBM
- XGBoost
- SHAP
- LIME
- Statsmodels
- Streamlit
- Joblib
- Jupyter Notebook
- VS Code

## Model Saving

The trained machine learning models were saved using Joblib for future use.

Important model files include:

- best_lightgbm_model.pkl
- best_classification_model.pkl
- classification_preprocessor.pkl

## Project Structure

The project is organized into the following major directories:

- data/ – Dataset and processed data.
- notebooks/ – Data analysis, feature engineering, model development, and evaluation notebooks.
- models/ – Saved machine learning models.
- docs/ – Final project report.
- Streamlit application files – Interactive dashboard implementation.

## Conclusion

This project demonstrates how Machine Learning, Time Series Forecasting, and Explainable AI can be integrated to analyze and predict EV charging demand.

The developed regression and classification models achieved promising evaluation results. Time Series Analysis provided insights into daily charging demand patterns, while SHAP and LIME improved model interpretability.

The Streamlit dashboard brings these components together into an interactive application.

The project can serve as a foundation for further research and development in EV charging demand prediction and infrastructure planning.