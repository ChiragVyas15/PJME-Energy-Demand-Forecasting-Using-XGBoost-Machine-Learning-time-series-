from pathlib import Path

import pandas as pd


FEATURES = ["dayofyear", "hour", "dayofweek", "quarter", "month", "year"]
TARGET = "PJME_MW"
DATA_PATH = Path(__file__).resolve().parent / "PJME_hourly.csv"
MODEL_PATH = Path(__file__).resolve().parent / "pjme_xgb_model.json"
METADATA_PATH = Path(__file__).resolve().parent / "model_metadata.json"


def create_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    index = pd.DatetimeIndex(index)
    return pd.DataFrame(
        {
            "dayofyear": index.dayofyear,
            "hour": index.hour,
            "dayofweek": index.dayofweek,
            "quarter": index.quarter,
            "month": index.month,
            "year": index.year,
        },
        index=index,
    )[FEATURES]


def load_energy_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH, parse_dates=["Datetime"])
    return data.set_index("Datetime").sort_index()
