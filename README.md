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
| ROC-AUC | 95.77% |

These classification values are taken from the primary LightGBM evaluation output in the classification notebook.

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

Forecasting Results:

| Forecasting Method | MAE | RMSE |
|---|---:|---:|
| Naive Forecasting | 514.19 | 834.52 |
| Moving Average | 581.47 | 892.02 |
| Exponential Smoothing | 568.89 | 881.84 |

**Best Forecasting Method: Naive Forecasting**

- **Best RMSE:** 834.52
- **Optimized Exponential Smoothing Alpha:** 0.25
- **Training Samples:** 336
- **Testing Samples:** 30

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

## Dashboard Preview

The Streamlit application provides an interactive interface for exploring the prepared EV charging dataset, generating predictions, reviewing forecasting outputs, and interpreting model behavior. A sidebar applies location, charger-type, and date filters across the dashboard.

### Dashboard Features

- **Overview Statistics**
  - Presents the total number of sessions, average charging demand, average charging duration, and active locations for the filtered dataset.

- **Demand Analysis**
  - Compares demand across locations and time-of-day categories, and summarizes weekday versus weekend demand using interactive charts and tables.

- **Machine Learning Predictions**
  - Provides forms for regression-based charging-demand prediction and classification of sessions as High Demand or Normal Demand using the saved LightGBM models.

- **Time Series Forecasting**
  - Displays daily charging-demand totals, an actual-versus-naive-forecast comparison, future demand forecasts, forecast performance metrics, and downloadable forecast data.

- **Model Explainability**
  - Includes regression and classification Feature Importance views, along with SHAP and LIME explanations for local and global interpretation of model predictions.

- **Data Explorer**
  - Displays the filtered dataset and its shape, and allows users to download the filtered records as a CSV file.

## Project Presentation

The final presentation summarizes the EV Charging Demand Prediction project, including the project methodology, model results, time series analysis, and Streamlit dashboard.

[Download Final Project Presentation](presentation/EV_Charging_Demand_Prediction_final.pptx)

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

```text
EV_Charging_Demand_Prediction/
├── dashboard/
│   └── app.py
├── data/
│   ├── raw/
│   │   └── ChargingRecords.csv
│   └── processed/
│       ├── ev_charger_cleaned.csv
│       └── ev_charger_feature_engineered.csv
├── docs/
│   └── EV_Charging_Demand_Final_Report.docx
├── models/
│   ├── best_classification_model.pkl
│   ├── best_lightgbm_model.pkl
│   └── classification_preprocessor.pkl
├── notebooks/
│   ├── 01_Data_Understanding.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_EDA.ipynb
│   ├── 04_Feature_Engineering.ipynb
│   ├── 05_Regression.ipynb
│   ├── 06_Classification.ipynb
│   ├── 07_Time_Series.ipynb
│   ├── MAE_comparison.png
│   ├── MSE_comparison.png
│   ├── R2_Score_comparison.png
│   ├── RMSE_comparison.png
│   └── regression_model_comparison.csv
├── presentation/
│   └── EV_Charging_Demand_Prediction_final.pptx
├── reports/
│   ├── classification_model_summary.csv
│   └── final_classification_comparison.csv
├── src/
├── README.md
└── requirements.txt
```

## Installation and Usage

### Prerequisites

- Git
- Python 3.12 (the project environment uses Python 3.12.10)
- Windows PowerShell

### Clone the Repository

```powershell
git clone https://github.com/vinothkumar3225-crypto/EV_Charging_Demand_Prediction.git
cd EV_Charging_Demand_Prediction
```

### Create and Activate a Virtual Environment

Create a virtual environment in the project directory:

```powershell
py -3.12 -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

Install the project dependencies listed in `requirements.txt`:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Launch the Streamlit Dashboard

From the project root, start the dashboard with its actual entry point:

```powershell
streamlit run dashboard/app.py
```

Open the local URL shown in the terminal, typically:

```text
http://localhost:8501
```

## Conclusion

This project demonstrates how Machine Learning, Time Series Forecasting, and Explainable AI can be integrated to analyze and predict EV charging demand.

The developed regression and classification models achieved promising evaluation results. Time Series Analysis provided insights into daily charging demand patterns, while SHAP and LIME improved model interpretability.

The Streamlit dashboard brings these components together into an interactive application.

The project can serve as a foundation for further research and development in EV charging demand prediction and infrastructure planning.