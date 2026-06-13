import json

import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

from model_utils import (
    FEATURES,
    METADATA_PATH,
    MODEL_PATH,
    TARGET,
    create_features,
    load_energy_data,
)


def main() -> None:
    data = load_energy_data().dropna(subset=[TARGET])
    split_date = "2015-01-01"
    train = data.loc[data.index < split_date]
    test = data.loc[data.index >= split_date]

    evaluation_model = xgb.XGBRegressor(
        n_estimators=700,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    evaluation_model.fit(create_features(train.index), train[TARGET])
    test_predictions = evaluation_model.predict(create_features(test.index))

    deployment_model = xgb.XGBRegressor(
        n_estimators=700,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    deployment_model.fit(create_features(data.index), data[TARGET])
    deployment_model.save_model(MODEL_PATH)

    metadata = {
        "features": FEATURES,
        "target": TARGET,
        "data_start": data.index.min().isoformat(),
        "data_end": data.index.max().isoformat(),
        "rows": int(len(data)),
        "split_date": split_date,
        "test_rmse_mw": float(
            np.sqrt(mean_squared_error(test[TARGET], test_predictions))
        ),
        "test_mae_mw": float(mean_absolute_error(test[TARGET], test_predictions)),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved model to {MODEL_PATH.name}")
    print(f"Saved metadata to {METADATA_PATH.name}")
    print(f"Test RMSE: {metadata['test_rmse_mw']:.2f} MW")
    print(f"Test MAE: {metadata['test_mae_mw']:.2f} MW")


if __name__ == "__main__":
    main()
