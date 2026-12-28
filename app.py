import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Crop Yield Prediction",
    page_icon="🌾",
    layout="centered",
)

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

@st.cache_resource
def load_model():
    df_train = pd.read_csv("crop_yield_clean.csv")
    cat_cols = ["region", "crop_type"]
    num_cols = [
        "rainfall_mm",
        "temperature_c",
        "soil_nitrogen",
        "soil_phosphorus",
        "soil_potassium",
        "irrigation_hours_week",
    ]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )
    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", GradientBoostingRegressor(random_state=42)),
        ]
    )
    pipe.fit(df_train[cat_cols + num_cols], df_train["yield_tonnes_hectare"])
    return pipe

@st.cache_data
def load_data():
    df = pd.read_csv("crop_yield_clean.csv")
    with open("models/metrics.json") as f:
        metrics = json.load(f)
    preds = pd.read_csv("models/test_predictions.csv")
    return df, metrics, preds

model = load_model()
df, metrics, preds_df = load_data()

st.title("🌾 Crop Yield Prediction")
st.caption("Estimate crop yield (tonnes/hectare) from agricultural conditions. Data is synthetic — for estimation only.")

tab_predict, tab_metrics, tab_insights = st.tabs(
    ["Predict Yield", "Model Performance", "Data Insights"]
)

with tab_predict:
    st.subheader("Enter Growing Conditions")
    col1, col2 = st.columns(2)

    with col1:
        region = st.selectbox("Region", sorted(df["region"].unique()))
        crop_type = st.selectbox("Crop Type", sorted(df["crop_type"].unique()))
        rainfall_mm = st.number_input(
            "Rainfall (mm)",
            min_value=float(df["rainfall_mm"].min()),
            max_value=float(df["rainfall_mm"].max()),
            value=float(df["rainfall_mm"].median()),
        )
        temperature_c = st.number_input(
            "Temperature (°C)",
            min_value=float(df["temperature_c"].min()),
            max_value=float(df["temperature_c"].max()),
            value=float(df["temperature_c"].median()),
        )

    with col2:
        soil_n = st.number_input(
            "Soil Nitrogen (N)",
            min_value=float(df["soil_nitrogen"].min()),
            max_value=float(df["soil_nitrogen"].max()),
            value=float(df["soil_nitrogen"].median()),
        )
        soil_p = st.number_input(
            "Soil Phosphorus (P)",
            min_value=float(df["soil_phosphorus"].min()),
            max_value=float(df["soil_phosphorus"].max()),
            value=float(df["soil_phosphorus"].median()),
        )
        soil_k = st.number_input(
            "Soil Potassium (K)",
            min_value=float(df["soil_potassium"].min()),
            max_value=float(df["soil_potassium"].max()),
            value=float(df["soil_potassium"].median()),
        )
        irrigation = st.number_input(
            "Irrigation (hours/week)",
            min_value=float(df["irrigation_hours_week"].min()),
            max_value=float(df["irrigation_hours_week"].max()),
            value=float(df["irrigation_hours_week"].median()),
        )

    if st.button("Predict Crop Yield", type="primary", use_container_width=True):
        input_df = pd.DataFrame(
            [
                {
                    "region": region,
                    "crop_type": crop_type,
                    "rainfall_mm": rainfall_mm,
                    "temperature_c": temperature_c,
                    "soil_nitrogen": soil_n,
                    "soil_phosphorus": soil_p,
                    "soil_potassium": soil_k,
                    "irrigation_hours_week": irrigation,
                }
            ]
        )
        prediction = model.predict(input_df)[0]
        crop_avg = df[df["crop_type"] == crop_type]["yield_tonnes_hectare"].mean()
        diff = prediction - crop_avg

        st.success(f"### Estimated Yield: **{prediction:.2f} tonnes/hectare**")
        st.metric(
            label=f"Compared to average {crop_type} yield ({crop_avg:.2f} t/ha)",
            value=f"{prediction:.2f} t/ha",
            delta=f"{diff:+.2f} t/ha",
        )

with tab_metrics:
    st.subheader(f"Best Model: {metrics['best_model']}")
    results_df = pd.DataFrame(metrics["results"])[["model", "r2", "rmse", "mae"]]
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    st.markdown("**R² Score Comparison**")
    st.bar_chart(results_df.set_index("model")["r2"])

    st.markdown("**Actual vs Predicted Yield (Test Sample)**")
    fig, ax = plt.subplots()
    ax.scatter(preds_df["actual"], preds_df["predicted"], alpha=0.6)
    min_val = min(preds_df["actual"].min(), preds_df["predicted"].min())
    max_val = max(preds_df["actual"].max(), preds_df["predicted"].max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal Fit")
    ax.set_xlabel("Actual Yield (t/ha)")
    ax.set_ylabel("Predicted Yield (t/ha)")
    ax.legend()
    st.pyplot(fig)

with tab_insights:
    st.subheader("Dataset Overview")
    avg_by_crop = df.groupby("crop_type")["yield_tonnes_hectare"].mean().sort_values(ascending=False)
    st.markdown("**Average Yield by Crop Type**")
    st.bar_chart(avg_by_crop)

    st.markdown("**Rainfall vs Yield**")
    fig2, ax2 = plt.subplots()
    ax2.scatter(df["rainfall_mm"], df["yield_tonnes_hectare"], alpha=0.3, s=15)
    ax2.set_xlabel("Rainfall (mm)")
    ax2.set_ylabel("Yield (t/ha)")
    st.pyplot(fig2)
