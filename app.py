import json
from datetime import date, datetime, time, timedelta

import pandas as pd
import streamlit as st
import xgboost as xgb

from model_utils import (
    METADATA_PATH,
    MODEL_PATH,
    TARGET,
    create_features,
    load_energy_data,
)


st.set_page_config(page_title="PJME Energy Forecast", layout="wide")


@st.cache_resource
def load_model() -> xgb.XGBRegressor:
    model = xgb.XGBRegressor()
    model.load_model(MODEL_PATH)
    return model


@st.cache_data
def load_data() -> pd.DataFrame:
    return load_energy_data()


@st.cache_data
def load_metadata() -> dict:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def predict(index: pd.DatetimeIndex) -> pd.DataFrame:
    predictions = load_model().predict(create_features(index))
    return pd.DataFrame({"Predicted PJME demand (MW)": predictions}, index=index)


st.title("PJME Energy Demand Forecast")
st.caption("Hourly demand estimates from the saved XGBoost model")

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.error("Model files are missing. Run `python train_model.py` first.")
    st.stop()

metadata = load_metadata()
history = load_data()

metric_1, metric_2, metric_3 = st.columns(3)
metric_1.metric("Historical records", f"{metadata['rows']:,}")
metric_2.metric("Test RMSE", f"{metadata['test_rmse_mw']:,.0f} MW")
metric_3.metric("Test MAE", f"{metadata['test_mae_mw']:,.0f} MW")

single_tab, range_tab, history_tab = st.tabs(
    ["Single prediction", "Forecast range", "Historical data"]
)

with single_tab:
    col_date, col_hour = st.columns(2)
    selected_date = col_date.date_input("Date", value=date.today())
    selected_hour = col_hour.slider("Hour", 0, 23, datetime.now().hour)
    selected_datetime = datetime.combine(selected_date, time(selected_hour))
    result = predict(pd.DatetimeIndex([selected_datetime]))

    st.metric(
        "Predicted demand",
        f"{result.iloc[0, 0]:,.0f} MW",
        help="Prediction based on calendar and hour features.",
    )

with range_tab:
    col_start, col_days = st.columns(2)
    start_date = col_start.date_input(
        "Forecast start", value=date.today() + timedelta(days=1)
    )
    days = col_days.number_input("Number of days", 1, 31, 7)
    forecast_index = pd.date_range(start=start_date, periods=int(days) * 24, freq="h")
    forecast = predict(forecast_index)

    st.line_chart(forecast, use_container_width=True)
    st.dataframe(forecast, use_container_width=True)
    st.download_button(
        "Download forecast CSV",
        forecast.to_csv().encode("utf-8"),
        file_name="pjme_forecast.csv",
        mime="text/csv",
    )

with history_tab:
    default_start = history.index.max().date() - timedelta(days=30)
    date_range = st.date_input(
        "Historical range",
        value=(default_start, history.index.max().date()),
        min_value=history.index.min().date(),
        max_value=history.index.max().date(),
    )
    if len(date_range) == 2:
        start, end = date_range
        historical_slice = history.loc[str(start) : str(end), [TARGET]]
        st.line_chart(historical_slice, use_container_width=True)
        st.dataframe(historical_slice.tail(200), use_container_width=True)

st.caption(
    f"Training data: {metadata['data_start'][:10]} to "
    f"{metadata['data_end'][:10]}. Forecasts outside this period are extrapolations."
)
