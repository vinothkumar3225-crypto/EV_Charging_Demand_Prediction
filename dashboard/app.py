
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from lime.lime_tabular import LimeTabularExplainer

from pathlib import Path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EV Intelligence Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

.main-title {
    font-size: 34px;
    font-weight: 750;
    letter-spacing: -1px;
}

.sub-title {
    color: #8B95A5;
    font-size: 15px;
    margin-bottom: 25px;
}

div[data-testid="stMetric"] {
    background-color: rgba(128, 128, 128, 0.07);
    border: 1px solid rgba(128, 128, 128, 0.15);
    padding: 20px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    font-size: 28px;
    font-weight: 700;
}

.section-heading {
    font-size: 22px;
    font-weight: 650;
    margin-top: 15px;
    margin-bottom: 12px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ev_charger_feature_engineered.csv"
)

# ==========================================
# 4. LOAD DATA
# ==========================================

@st.cache_data
def load_data(path):

    data = pd.read_csv(path)

    data["StartDatetime"] = pd.to_datetime(
        data["StartDatetime"],
        errors="coerce"
    )

    return data


if not DATA_PATH.exists():

    st.error("Processed dataset not found.")

    st.code(str(DATA_PATH))

    st.stop()


df = load_data(str(DATA_PATH))

# ==========================================
# 5. VALIDATE DATA
# ==========================================

required_columns = [
    "Demand",
    "Duration",
    "Location",
    "ChargerType",
    "StartDatetime"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(f"Missing columns: {missing_columns}")

    st.stop()


# ==========================================
# 6. SIDEBAR FILTERS
# ==========================================

st.sidebar.title("⚡ EV Intelligence")

st.sidebar.caption("Charging Analytics Platform")

st.sidebar.divider()

st.sidebar.subheader("Data Filters")

# Location Filter

locations = sorted(
    df["Location"].dropna().unique().tolist()
)

selected_locations = st.sidebar.multiselect(
    "Select Location",
    options=locations,
    default=locations
)

# Charger Type Filter

charger_types = sorted(
    df["ChargerType"].dropna().unique().tolist()
)

selected_chargers = st.sidebar.multiselect(
    "Select Charger Type",
    options=charger_types,
    default=charger_types
)

# Date Filter

valid_dates = df["StartDatetime"].dropna()

if not valid_dates.empty:

    min_date = valid_dates.min().date()
    max_date = valid_dates.max().date()

    selected_dates = st.sidebar.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

else:

    selected_dates = None


# ==========================================
# 7. APPLY FILTERS
# ==========================================

filtered_df = df.copy()

filtered_df = filtered_df[
    filtered_df["Location"].isin(selected_locations)
]

filtered_df = filtered_df[
    filtered_df["ChargerType"].isin(selected_chargers)
]

if (
    selected_dates
    and isinstance(selected_dates, (tuple, list))
    and len(selected_dates) == 2
):

    start_date, end_date = selected_dates

    filtered_df = filtered_df[
        filtered_df["StartDatetime"].dt.date.between(
            start_date,
            end_date
        )
    ]

st.sidebar.divider()

st.sidebar.caption(
    f"Showing {len(filtered_df):,} sessions"
)


# ==========================================
# 8. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">⚡ EV Charging Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'EV Charging Demand Prediction & Usage Pattern Analysis'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 9. EMPTY DATA VALIDATION
# ==========================================

if filtered_df.empty:

    st.warning(
        "No records found for the selected filters. "
        "Please change your filter selection."
    )

    st.stop()


# ==========================================
# 10. KPI METRICS
# ==========================================

st.markdown(
    '<div class="section-heading">Overview Statistics</div>',
    unsafe_allow_html=True
)

total_sessions = len(filtered_df)

average_demand = filtered_df["Demand"].mean()

average_duration = filtered_df["Duration"].mean()

total_locations = filtered_df["Location"].nunique()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Sessions",
        f"{total_sessions:,}"
    )

with col2:
    st.metric(
        "Average Demand",
        f"{average_demand:.2f}"
    )

with col3:
    st.metric(
        "Average Duration",
        f"{average_duration:.2f}"
    )

with col4:
    st.metric(
        "Active Locations",
        f"{total_locations:,}"
    )


st.divider()


# ==========================================
# 11. NAVIGATION TABS
# ==========================================

overview_tab, demand_tab, ml_tab, ts_tab, explain_tab, data_tab = (
    st.tabs([
        "📊 Overview",
        "📍 Demand Analysis",
        "🤖 ML Predictions",
        "📈 Time Series",
        "🔍 Explainability",
        "🗂️ Data Explorer"
    ])
)


# ==========================================
# 12. OVERVIEW TAB
# ==========================================

with overview_tab:

    st.subheader("Charging Demand Overview")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        st.markdown("**Demand by Location**")

        location_demand = (
            filtered_df.groupby("Location")["Demand"]
            .mean()
            .sort_values(ascending=True)
        )

        st.bar_chart(
            location_demand,
            horizontal=True,
            height=380
        )

    with chart_col2:

        st.markdown("**Charger Type Distribution**")

        charger_distribution = (
            filtered_df["ChargerType"]
            .value_counts()
            .sort_index()
        )

        st.bar_chart(
            charger_distribution,
            height=380
        )

    st.divider()

    st.markdown("**Monthly Charging Demand Trend**")

    monthly_data = (
        filtered_df.dropna(subset=["StartDatetime"])
        .set_index("StartDatetime")["Demand"]
        .resample("MS")
        .mean()
    )

    st.line_chart(
        monthly_data,
        height=350
    )


# ==========================================
# 13. DEMAND ANALYSIS TAB
# ==========================================

with demand_tab:

    st.subheader("Detailed Demand Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Demand by Location**")

        location_analysis = (
            filtered_df.groupby("Location")
            .agg(
                Average_Demand=("Demand", "mean"),
                Sessions=("Demand", "count")
            )
            .sort_values(
                "Average_Demand",
                ascending=False
            )
        )

        st.dataframe(
            location_analysis,
            use_container_width=True
        )

    with col2:

        st.markdown("**Demand by Time of Day**")

        if "TimeOfDay" in filtered_df.columns:

            time_analysis = (
                filtered_df.groupby("TimeOfDay")["Demand"]
                .mean()
                .sort_values(ascending=False)
            )

            st.bar_chart(time_analysis)

        else:

            st.info("TimeOfDay column not available.")

    st.divider()

    st.markdown("**Weekday vs Weekend Demand**")

    if "IsWeekend" in filtered_df.columns:

        weekend_analysis = (
            filtered_df.groupby("IsWeekend")["Demand"]
            .mean()
        )

        weekend_analysis.index = [
            "Weekday" if value == 0 else "Weekend"
            for value in weekend_analysis.index
        ]

        st.bar_chart(weekend_analysis)

    else:

        st.info("IsWeekend column not available.")



# ==========================================
# 14. ML PREDICTIONS TAB
# ==========================================

import joblib
import pandas as pd
from datetime import date

with ml_tab:

    st.subheader("Machine Learning Predictions")

    # --------------------------------------
    # LOAD SAVED MODELS
    # --------------------------------------

    @st.cache_resource
    def load_ml_models():

        model_folder = PROJECT_ROOT / "models"

        regression_model = joblib.load(
            model_folder / "best_lightgbm_model.pkl"
        )

        classification_model = joblib.load(
            model_folder / "best_classification_model.pkl"
        )

        classification_preprocessor = joblib.load(
            model_folder / "classification_preprocessor.pkl"
        )

        return (
            regression_model,
            classification_model,
            classification_preprocessor
        )

    try:

        (
            regression_model,
            classification_model,
            classification_preprocessor
        ) = load_ml_models()

        st.success("All Machine Learning Models Loaded Successfully!")

        # --------------------------------------
        # PREDICTION TABS
        # --------------------------------------

        regression_tab, classification_tab = st.tabs(
            ["Demand Prediction", "Demand Classification"]
        )

        # ======================================
        # REGRESSION PREDICTION
        # ======================================

        with regression_tab:

            st.markdown("### EV Charging Demand Prediction")

            st.write(
                "Predict the expected charging demand "
                "using the trained LightGBM Regression Model."
            )

            with st.form("regression_prediction_form"):

                col1, col2 = st.columns(2)

                with col1:

                    reg_company = st.selectbox(
                        "Charger Company",
                        [0, 1],
                        key="reg_company"
                    )

                    reg_location = st.selectbox(
                        "Location",
                        [
                            "accommodation",
                            "apartment",
                            "bus garage",
                            "camping",
                            "company",
                            "golf",
                            "hotel",
                            "market",
                            "public area",
                            "public institution",
                            "public parking lot",
                            "resort",
                            "restaurant",
                            "sightseeing"
                        ],
                        key="reg_location"
                    )

                    reg_charger_type = st.selectbox(
                        "Charger Type",
                        [0, 1],
                        key="reg_charger_type"
                    )

                    reg_duration = st.number_input(
                        "Charging Duration (Minutes)",
                        min_value=0,
                        max_value=1573,
                        value=185,
                        key="reg_duration"
                    )

                with col2:

                    reg_start_date = st.date_input(
                        "Charging Start Date",
                        value=date(2022, 9, 15),
                        key="reg_start_date"
                    )

                    reg_start_hour = st.slider(
                        "Charging Start Hour",
                        min_value=0,
                        max_value=23,
                        value=20,
                        key="reg_start_hour"
                    )

                    reg_time_of_day = st.selectbox(
                        "Time of Day",
                        ["Morning", "Afternoon", "Evening", "Night"],
                        index=2,
                        key="reg_time_of_day"
                    )

                reg_submit = st.form_submit_button(
                    "Predict Charging Demand",
                    use_container_width=True
                )

            if reg_submit:

                regression_input = pd.DataFrame([{

                    "ChargerCompany": reg_company,
                    "Location": reg_location,
                    "ChargerType": reg_charger_type,
                    "Duration": reg_duration,
                    "StartDay": reg_start_date.day,
                    "StartHour": reg_start_hour,
                    "StartMonth": reg_start_date.month,
                    "StartYear": reg_start_date.year,
                    "DayOfWeek": reg_start_date.weekday(),
                    "IsWeekend": int(reg_start_date.weekday() >= 5),
                    "TimeOfDay": reg_time_of_day

                }])

                try:

                    predicted_demand = regression_model.predict(
                        regression_input
                    )[0]

                    st.markdown("### Prediction Result")

                    st.metric(
                        "Predicted Charging Demand",
                        f"{predicted_demand:.2f}"
                    )

                    st.success(
                        "Regression prediction completed successfully!"
                    )

                except Exception as e:

                    st.error(f"Regression Prediction Error: {e}")

        # ======================================
        # CLASSIFICATION PREDICTION
        # ======================================

        with classification_tab:

            st.markdown("### EV Charging Demand Classification")

            st.write(
                "Classify the expected charging demand "
                "as High Demand or Normal Demand."
            )

            with st.form("classification_prediction_form"):

                col1, col2 = st.columns(2)

                with col1:

                    clf_company = st.selectbox(
                        "Charger Company",
                        [0, 1],
                        key="clf_company"
                    )

                    clf_location = st.selectbox(
                        "Location",
                        [
                            "accommodation",
                            "apartment",
                            "bus garage",
                            "camping",
                            "company",
                            "golf",
                            "hotel",
                            "market",
                            "public area",
                            "public institution",
                            "public parking lot",
                            "resort",
                            "restaurant",
                            "sightseeing"
                        ],
                        key="clf_location"
                    )

                    clf_charger_type = st.selectbox(
                        "Charger Type",
                        [0, 1],
                        key="clf_charger_type"
                    )

                    clf_duration = st.number_input(
                        "Charging Duration (Minutes)",
                        min_value=0,
                        max_value=1573,
                        value=185,
                        key="clf_duration"
                    )

                with col2:

                    clf_start_date = st.date_input(
                        "Charging Start Date",
                        value=date(2022, 9, 15),
                        key="clf_start_date"
                    )

                    clf_end_date = st.date_input(
                        "Charging End Date",
                        value=date(2022, 9, 15),
                        key="clf_end_date"
                    )

                    clf_start_hour = st.slider(
                        "Charging Start Hour",
                        min_value=0,
                        max_value=23,
                        value=20,
                        key="clf_start_hour"
                    )

                    clf_time_of_day = st.selectbox(
                        "Time of Day",
                        ["Morning", "Afternoon", "Evening", "Night"],
                        index=2,
                        key="clf_time_of_day"
                    )

                clf_submit = st.form_submit_button(
                    "Classify Charging Demand",
                    use_container_width=True
                )

            if clf_submit:

                # Automatically calculate DurationCategory

                if clf_duration == 0:
                    duration_category = "Zero"

                elif clf_duration <= 59:
                    duration_category = "Short"

                elif clf_duration <= 180:
                    duration_category = "Medium"

                else:
                    duration_category = "Long"

                classification_input = pd.DataFrame([{

                    "ChargerCompany": clf_company,
                    "Location": clf_location,
                    "ChargerType": clf_charger_type,
                    "StartDay": clf_start_date.day,
                    "EndDay": clf_end_date.strftime("%Y-%m-%d"),
                    "Duration": clf_duration,
                    "StartHour": clf_start_hour,
                    "StartMonth": clf_start_date.month,
                    "StartYear": clf_start_date.year,
                    "DayOfWeek": clf_start_date.weekday(),
                    "IsWeekend": int(clf_start_date.weekday() >= 5),
                    "TimeOfDay": clf_time_of_day,
                    "DurationCategory": duration_category

                }])

                try:

                    # Apply classification preprocessing

                    processed_input = classification_preprocessor.transform(
                        classification_input
                    )

                    # Predict demand class

                    prediction = classification_model.predict(
                        processed_input
                    )[0]

                    st.markdown("### Classification Result")

                    if prediction == 1:

                        st.error(
                            "Predicted Demand: HIGH DEMAND"
                        )

                    else:

                        st.success(
                            "Predicted Demand: NORMAL DEMAND"
                        )

                    st.info(
                        f"Duration Category: {duration_category}"
                    )

                    st.success(
                        "Classification completed successfully!"
                    )

                except Exception as e:

                    st.error(f"Classification Prediction Error: {e}")

        # --------------------------------------
        # SAVED MODEL FILES
        # --------------------------------------

        st.divider()

        with st.expander("View Saved Model Files"):

            model_folder = PROJECT_ROOT / "models"

            if model_folder.exists():

                for model_file in model_folder.glob("*.pkl"):

                    st.success(model_file.name)

            else:

                st.warning("Models folder not found.")

    except Exception as e:

        st.error(f"Unable to load Machine Learning Models: {e}")



# ==========================================
# 15. TIME SERIES TAB
# ==========================================

with ts_tab:

    st.subheader("Time Series Demand Analysis")

    # --------------------------------------
    # DAILY DEMAND
    # --------------------------------------

    daily_demand = (
        filtered_df.dropna(subset=["StartDatetime"])
        .set_index("StartDatetime")["Demand"]
        .resample("D")
        .sum()
        .sort_index()
    )

    st.markdown("### Daily Charging Demand")

    st.line_chart(
        daily_demand,
        height=400
    )

    st.caption(
        "Daily demand is calculated by summing session demand."
    )

    # --------------------------------------
    # FORECAST MODEL INFORMATION
    # --------------------------------------

    st.divider()

    st.markdown("### Forecast Model Performance")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Best Forecast Model",
            "Naive Forecast"
        )

    with col2:

        st.metric(
            "Test RMSE",
            "834.52"
        )

    st.info(
        "Naive Forecast achieved the lowest RMSE "
        "among the evaluated forecasting methods."
    )

    # --------------------------------------
    # ACTUAL VS FORECAST
    # --------------------------------------

    st.markdown("### Actual vs Forecast Comparison")

    if len(daily_demand) > 30:

        test_actual = daily_demand.iloc[-30:]

        # Naive forecast:
        # Each forecast value equals the last training value.

        train_data = daily_demand.iloc[:-30]

        naive_value = train_data.iloc[-1]

        forecast_values = pd.Series(
            [naive_value] * len(test_actual),
            index=test_actual.index,
            name="Naive Forecast"
        )

        comparison_df = pd.DataFrame({

            "Actual Demand": test_actual,
            "Naive Forecast": forecast_values

        })

        st.line_chart(
            comparison_df,
            height=400
        )

        st.caption(
            "The chart compares the final 30 daily observations "
            "with a constant naive forecast based on the "
            "preceding day's demand."
        )

        st.markdown("**Forecast Comparison Data**")

        st.dataframe(
            comparison_df,
            use_container_width=True
        )

    else:

        st.warning(
            "At least 31 days of daily demand data are required "
            "for a 30-day comparison."
        )

    # --------------------------------------
    # FUTURE DEMAND FORECAST
    # --------------------------------------

    st.divider()

    st.markdown("### Future Demand Forecast")

    if len(daily_demand) > 0:

        forecast_days = st.slider(
            "Select Forecast Days",
            min_value=7,
            max_value=30,
            value=7,
            key="ts_forecast_days"
        )

        last_demand = daily_demand.iloc[-1]

        future_dates = pd.date_range(
            start=daily_demand.index[-1] + pd.Timedelta(days=1),
            periods=forecast_days,
            freq="D"
        )

        future_forecast = pd.Series(
            [last_demand] * forecast_days,
            index=future_dates,
            name="Forecast Demand"
        )

        st.markdown("**Future Forecast Chart**")

        st.line_chart(
            future_forecast,
            height=350
        )

        st.metric(
            "Forecast Daily Demand",
            f"{last_demand:.2f}"
        )

        st.dataframe(
            future_forecast.rename(
                "Predicted Demand"
            ).to_frame(),
            use_container_width=True
        )

        forecast_csv = future_forecast.rename(
            "Predicted Demand"
        ).to_csv().encode("utf-8")

        st.download_button(
            "Download Forecast CSV",
            data=forecast_csv,
            file_name="ev_demand_forecast.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "No daily demand data available for forecasting."
        )




# ==========================================
# 16. EXPLAINABILITY TAB
# ==========================================

with explain_tab:

    st.subheader("Model Explainability")

    st.write(
        "Understand which features influence "
        "the EV Charging Demand predictions."
    )

    # --------------------------------------
    # EXPLAINABILITY TABS
    # --------------------------------------

    regression_exp, classification_exp = st.tabs(
        ["Regression Feature Importance",
         "Classification Feature Importance"]
    )

    # ======================================
    # REGRESSION FEATURE IMPORTANCE
    # ======================================

    with regression_exp:

        st.markdown("### Regression Model")

        try:

            regression_preprocessor = (
                regression_model.named_steps["preprocessor"]
            )

            regression_estimator = (
                regression_model.named_steps["regressor"]
            )

            regression_names = (
                regression_preprocessor.get_feature_names_out()
            )

            regression_importance = (
                regression_estimator.feature_importances_
            )

            regression_importance_df = pd.DataFrame({

                "Feature": regression_names,
                "Importance": regression_importance

            }).sort_values(
                by="Importance",
                ascending=False
            ).head(15)

            st.markdown("**Top 15 Important Features**")

            st.bar_chart(
                regression_importance_df.set_index("Feature"),
                horizontal=True
            )

            st.dataframe(
                regression_importance_df,
                use_container_width=True
            )

        except Exception as e:

            st.error(
                f"Regression Feature Importance Error: {e}"
            )

    # ======================================
    # CLASSIFICATION FEATURE IMPORTANCE
    # ======================================

    with classification_exp:

        st.markdown("### Classification Model")

        try:

            classification_names = (
                classification_preprocessor.get_feature_names_out()
            )

            classification_importance = (
                classification_model.feature_importances_
            )

            classification_importance_df = pd.DataFrame({

                "Feature": classification_names,
                "Importance": classification_importance

            }).sort_values(
                by="Importance",
                ascending=False
            ).head(15)

            st.markdown("**Top 15 Important Features**")

            st.bar_chart(
                classification_importance_df.set_index("Feature"),
                horizontal=True
            )

            st.dataframe(
                classification_importance_df,
                use_container_width=True
            )

        except Exception as e:

            st.error(
                f"Classification Feature Importance Error: {e}"
            )

    # --------------------------------------
    # SHAP AND LIME STATUS
    # --------------------------------------

    st.divider()

    st.markdown("### Advanced Model Explainability")

    
    # --------------------------------------
    # SHAP AND LIME EXPLAINABILITY
    # --------------------------------------

    st.markdown("### SHAP Analysis")

    shap_model_tab, shap_class_tab = st.tabs(
        ["Regression SHAP", "Classification SHAP"]
    )

    # ======================================
    # REGRESSION SHAP
    # ======================================

    with shap_model_tab:

        st.markdown("#### Regression SHAP Summary")

        st.write(
            "Understand how input features influence "
            "EV charging demand predictions."
        )

        try:

            regression_features = [
                "ChargerCompany",
                "Location",
                "ChargerType",
                "Duration",
                "StartDay",
                "StartHour",
                "StartMonth",
                "StartYear",
                "DayOfWeek",
                "IsWeekend",
                "TimeOfDay"
            ]

            regression_X = df[regression_features].sample(
                n=min(200, len(df)),
                random_state=42
            )

            regression_preprocessor = (
                regression_model.named_steps["preprocessor"]
            )

            regression_estimator = (
                regression_model.named_steps["regressor"]
            )

            regression_transformed = (
                regression_preprocessor.transform(regression_X)
            )

            regression_explainer = shap.TreeExplainer(
                regression_estimator
            )

            regression_shap_values = (
                regression_explainer.shap_values(
                    regression_transformed
                )
            )

            regression_feature_names = (
                regression_preprocessor.get_feature_names_out()
            )

            fig, ax = plt.subplots(figsize=(10, 7))

            shap.summary_plot(
                regression_shap_values,
                regression_transformed,
                feature_names=regression_feature_names,
                show=False
            )

            st.pyplot(fig)
            plt.close(fig)

            st.success("Regression SHAP Analysis Completed!")

        except Exception as e:

            st.error(f"Regression SHAP Error: {e}")

    # ======================================
    # CLASSIFICATION SHAP
    # ======================================

    with shap_class_tab:

        st.markdown("#### Classification SHAP Summary")

        st.write(
            "Understand which features influence "
            "High Demand and Normal Demand predictions."
        )

        try:

            classification_features = [
                "ChargerCompany",
                "Location",
                "ChargerType",
                "StartDay",
                "EndDay",
                "Duration",
                "StartHour",
                "StartMonth",
                "StartYear",
                "DayOfWeek",
                "IsWeekend",
                "TimeOfDay",
                "DurationCategory"
            ]

            classification_X = df[
                classification_features
            ].sample(
                n=min(200, len(df)),
                random_state=42
            )

            classification_transformed = (
                classification_preprocessor.transform(
                    classification_X
                )
            )

            # Convert Sparse Matrix to Dense Array
            if hasattr(classification_transformed, "toarray"):
                classification_transformed = classification_transformed.toarray()

            classification_explainer = shap.TreeExplainer(
                classification_model
            )

            classification_shap_values = (
                classification_explainer.shap_values(
                    classification_transformed
                )
            )

            classification_feature_names = (
                classification_preprocessor.get_feature_names_out()
            )

            if isinstance(classification_shap_values, list):
                classification_shap_values = (
                    classification_shap_values[1]
                )

            elif (
                isinstance(classification_shap_values, np.ndarray)
                and classification_shap_values.ndim == 3
            ):
                classification_shap_values = (
                    classification_shap_values[:, :, 1]
                )

            fig, ax = plt.subplots(figsize=(12, 8))

            shap.summary_plot(
                classification_shap_values,
                classification_transformed,
                feature_names=classification_feature_names,
                show=False
            )

            st.pyplot(fig)
            plt.close(fig)

            st.success("Classification SHAP Analysis Completed!")

        except Exception as e:

            st.error(f"Classification SHAP Error: {e}")

    st.divider()

    st.markdown("### LIME Analysis")

    lime_regression_tab, lime_classification_tab = st.tabs(
        ["Regression LIME", "Classification LIME"]
    )

    # ======================================
    # REGRESSION LIME
    # ======================================

    with lime_regression_tab:

        st.markdown("#### Regression LIME Explanation")

        st.write(
            "Understand the local feature contributions "
            "for one EV charging demand prediction."
        )

        try:

            regression_lime_features = [
                "ChargerCompany",
                "Location",
                "ChargerType",
                "Duration",
                "StartDay",
                "StartHour",
                "StartMonth",
                "StartYear",
                "DayOfWeek",
                "IsWeekend",
                "TimeOfDay"
            ]

            regression_lime_background = df[
                regression_lime_features
            ].sample(
                n=min(500, len(df)),
                random_state=42
            )

            regression_lime_preprocessor = (
                regression_model.named_steps["preprocessor"]
            )

            regression_lime_estimator = (
                regression_model.named_steps["regressor"]
            )

            regression_lime_training = (
                regression_lime_preprocessor.transform(
                    regression_lime_background
                )
            )

            if hasattr(regression_lime_training, "toarray"):
                regression_lime_training = (
                    regression_lime_training.toarray()
                )

            regression_lime_training = np.asarray(
                regression_lime_training
            )

            regression_lime_feature_names = (
                regression_lime_preprocessor.get_feature_names_out()
            )

            regression_lime_explainer = LimeTabularExplainer(
                training_data=regression_lime_training,
                feature_names=regression_lime_feature_names,
                mode="regression",
                random_state=42
            )

            regression_lime_instance = (
                regression_lime_training[0]
            )

            regression_lime_explanation = (
                regression_lime_explainer.explain_instance(
                    regression_lime_instance,
                    regression_lime_estimator.predict,
                    num_features=10
                )
            )

            regression_lime_items = (
                regression_lime_explanation.as_list()
            )

            regression_lime_df = pd.DataFrame(
                regression_lime_items,
                columns=["Feature", "Contribution"]
            )

            regression_lime_prediction = (
                regression_lime_estimator.predict(
                    regression_lime_instance.reshape(1, -1)
                )[0]
            )

            st.markdown(
                f"**Predicted Demand:** "
                f"{regression_lime_prediction:.2f}"
            )

            regression_lime_df["Absolute Contribution"] = (
                regression_lime_df["Contribution"].abs()
            )

            fig, ax = plt.subplots(figsize=(10, 6))

            regression_lime_plot_df = (
                regression_lime_df.sort_values(
                    by="Absolute Contribution",
                    ascending=True
                )
            )

            ax.barh(
                regression_lime_plot_df["Feature"],
                regression_lime_plot_df["Contribution"]
            )

            ax.set_title("Regression LIME Feature Contributions")
            ax.set_xlabel("Contribution")
            ax.set_ylabel("Feature")
            fig.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            st.markdown("**Feature Contribution Table**")

            st.dataframe(
                regression_lime_df[
                    ["Feature", "Contribution"]
                ],
                use_container_width=True
            )

            st.success("Regression LIME Analysis Completed!")

        except Exception as e:

            st.error(f"Regression LIME Error: {e}")

    # ======================================
    # CLASSIFICATION LIME
    # ======================================

    with lime_classification_tab:

        st.markdown("#### Classification LIME Explanation")

        st.write(
            "Understand the local feature contributions "
            "for Normal Demand and High Demand predictions."
        )

        try:

            classification_lime_features = [
                "ChargerCompany",
                "Location",
                "ChargerType",
                "StartDay",
                "EndDay",
                "Duration",
                "StartHour",
                "StartMonth",
                "StartYear",
                "DayOfWeek",
                "IsWeekend",
                "TimeOfDay",
                "DurationCategory"
            ]

            classification_lime_background = df[
                classification_lime_features
            ].sample(
                n=min(500, len(df)),
                random_state=42
            )

            classification_lime_training = (
                classification_preprocessor.transform(
                    classification_lime_background
                )
            )

            if hasattr(classification_lime_training, "toarray"):
                classification_lime_training = (
                    classification_lime_training.toarray()
                )

            classification_lime_training = np.asarray(
                classification_lime_training
            )

            classification_lime_feature_names = (
                classification_preprocessor.get_feature_names_out()
            )

            classification_lime_explainer = LimeTabularExplainer(
                training_data=classification_lime_training,
                feature_names=classification_lime_feature_names,
                class_names=["Normal Demand", "High Demand"],
                mode="classification",
                random_state=42
            )

            classification_lime_instance = (
                classification_lime_training[0]
            )

            classification_lime_probabilities = (
                classification_model.predict_proba(
                    classification_lime_instance.reshape(1, -1)
                )[0]
            )

            classification_lime_predicted_class = int(
                np.argmax(classification_lime_probabilities)
            )

            classification_lime_explanation = (
                classification_lime_explainer.explain_instance(
                    classification_lime_instance,
                    classification_model.predict_proba,
                    labels=[classification_lime_predicted_class],
                    num_features=10
                )
            )

            classification_lime_items = (
                classification_lime_explanation.as_list(
                    label=classification_lime_predicted_class
                )
            )

            classification_lime_df = pd.DataFrame(
                classification_lime_items,
                columns=["Feature", "Contribution"]
            )

            predicted_class_name = (
                "Normal Demand"
                if classification_lime_predicted_class == 0
                else "High Demand"
            )

            st.markdown(
                f"**Predicted Class:** {predicted_class_name}"
            )

            st.markdown(
                "**Class Probabilities:** "
                f"Normal Demand: "
                f"{classification_lime_probabilities[0]:.4f}, "
                f"High Demand: "
                f"{classification_lime_probabilities[1]:.4f}"
            )

            classification_lime_df["Absolute Contribution"] = (
                classification_lime_df["Contribution"].abs()
            )

            fig, ax = plt.subplots(figsize=(10, 6))

            classification_lime_plot_df = (
                classification_lime_df.sort_values(
                    by="Absolute Contribution",
                    ascending=True
                )
            )

            ax.barh(
                classification_lime_plot_df["Feature"],
                classification_lime_plot_df["Contribution"]
            )

            ax.set_title(
                "Classification LIME Feature Contributions"
            )
            ax.set_xlabel("Contribution")
            ax.set_ylabel("Feature")
            fig.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            st.markdown("**Feature Contribution Table**")

            st.dataframe(
                classification_lime_df[
                    ["Feature", "Contribution"]
                ],
                use_container_width=True
            )

            st.success("Classification LIME Analysis Completed!")

        except Exception as e:

            st.error(f"Classification LIME Error: {e}")




# ==========================================
# 17. DATA EXPLORER TAB
# ==========================================

with data_tab:

    st.subheader("Dataset Explorer")

    st.write(
        "Filtered Dataset Shape:",
        filtered_df.shape
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=450
    )

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Filtered Dataset",
        data=csv_data,
        file_name="ev_charging_filtered_data.csv",
        mime="text/csv"
    )


# ==========================================
# 18. FOOTER
# ==========================================

st.divider()

st.caption(
    "EV Charging Demand Prediction Project | "
    "Machine Learning | Time Series | Explainable AI"
)
