import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="AIRCARE AI | Abuja", page_icon="🌍", layout="wide")
st.title("🌍 AIRCARE AI")
st.subheader("Environmental Intelligence Dashboard — Abuja, Nigeria")
st.caption("Research prototype | Historical study period: 2018–2025")

with st.sidebar:
    st.header("Upload research data")
    integrated_file = st.file_uploader("Integrated data CSV", type=["csv"])
    predictions_file = st.file_uploader("Predictions CSV (optional)", type=["csv"])
    st.info("This prototype displays uploaded research data; it is not a live monitoring feed.")

if integrated_file is None:
    st.warning("Upload AIRCARE_AI_Integrated_Data.csv to begin.")
    st.markdown("""
    1. Open your Google Drive folder `AIRCARE_AI_Abuja_Research`.
    2. Download `AIRCARE_AI_Integrated_Data.csv`.
    3. Upload it using the sidebar.
    """)
    st.stop()

@st.cache_data
def load_csv(file):
    return pd.read_csv(file)

df = load_csv(integrated_file)
date_col = next((c for c in ["date", "datetime", "time"] if c in df.columns), None)
if date_col is None:
    st.error("The CSV must contain a date, datetime, or time column.")
    st.stop()

df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
df = df.dropna(subset=[date_col]).sort_values(date_col)

rename = {}
for col in df.columns:
    key = col.lower().replace("_", "").replace(".", "")
    if key in ("pm25", "pm2p5", "pm25ugm3"):
        rename[col] = "PM2.5"
    elif key in ("pm10", "pm10ugm3"):
        rename[col] = "PM10"
df = df.rename(columns=rename)

for col in ["PM2.5", "PM10"]:
    if col in df:
        df[col] = pd.to_numeric(df[col], errors="coerce")

min_d, max_d = df[date_col].min().date(), df[date_col].max().date()
date_range = st.date_input("Analysis period", value=(min_d, max_d),
                           min_value=min_d, max_value=max_d)
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_d, end_d = date_range
else:
    start_d, end_d = min_d, max_d
view = df[(df[date_col].dt.date >= start_d) & (df[date_col].dt.date <= end_d)].copy()

a, b, c, d = st.columns(4)
a.metric("Records", f"{len(view):,}")
b.metric("Mean PM2.5", f"{view['PM2.5'].mean():.2f} µg/m³" if "PM2.5" in view else "Not available")
c.metric("Mean PM10", f"{view['PM10'].mean():.2f} µg/m³" if "PM10" in view else "Not available")
d.metric("Variables", len(view.columns))

t1, t2, t3, t4 = st.tabs(["Air quality", "Weather", "Seasonal analysis", "Predictions"])
with t1:
    pm = [x for x in ["PM2.5", "PM10"] if x in view]
    if pm:
        long = view[[date_col] + pm].melt(id_vars=date_col, var_name="Pollutant", value_name="Concentration (µg/m³)")
        st.plotly_chart(px.line(long, x=date_col, y="Concentration (µg/m³)", color="Pollutant"), use_container_width=True)
        st.dataframe(view[pm].describe().T, use_container_width=True)
    else:
        st.info("PM2.5/PM10 columns were not detected in this file.")
with t2:
    weather = [x for x in ["temperature_c", "humidity_percent", "precipitation_mm", "pressure_hpa", "cloud_cover_percent", "wind_speed_kmh", "wind_direction_degrees", "boundary_layer_height_m"] if x in view]
    if weather:
        selected = st.selectbox("Weather variable", weather)
        st.plotly_chart(px.line(view, x=date_col, y=selected, title=selected), use_container_width=True)
    else:
        st.info("No recognised weather variables found.")
with t3:
    if "month" not in view:
        view["month"] = view[date_col].dt.month
    view["season"] = np.where(view["month"].isin([11, 12, 1, 2, 3, 4]), "Dry Season", "Rainy Season")
    pm = [x for x in ["PM2.5", "PM10"] if x in view]
    if pm:
        seasonal = view.groupby("season")[pm].mean().reset_index()
        st.dataframe(seasonal, use_container_width=True)
        long = seasonal.melt(id_vars="season", var_name="Pollutant", value_name="Mean concentration (µg/m³)")
        st.plotly_chart(px.bar(long, x="season", y="Mean concentration (µg/m³)", color="Pollutant", barmode="group"), use_container_width=True)
    else:
        st.info("PM2.5/PM10 columns are required for seasonal analysis.")
with t4:
    if predictions_file is not None:
        pred = load_csv(predictions_file)
        st.dataframe(pred.head(100), use_container_width=True)
        pred_date = next((x for x in ["date", "datetime", "time"] if x in pred), None)
        if pred_date:
            pred[pred_date] = pd.to_datetime(pred[pred_date], errors="coerce")
            for pollutant in ["PM2.5", "PM10"]:
                actual, forecast = f"Actual_{pollutant}", f"Predicted_{pollutant}"
                if actual in pred and forecast in pred:
                    st.plotly_chart(px.line(pred, x=pred_date, y=[actual, forecast], title=f"{pollutant}: actual vs predicted"), use_container_width=True)
    else:
        st.info("Upload AIRCARE_AI_Predictions.csv to show model predictions.")

st.subheader("Data preview")
st.dataframe(view.head(100), use_container_width=True)
st.download_button("Download filtered CSV", view.to_csv(index=False).encode("utf-8"),
                   "AIRCARE_AI_filtered_data.csv", "text/csv")
st.caption("CAMS and ERA5 are reanalysis/model datasets, not direct measurements at every location. Exposure screening is not a clinical diagnosis or proof of health outcomes.")
