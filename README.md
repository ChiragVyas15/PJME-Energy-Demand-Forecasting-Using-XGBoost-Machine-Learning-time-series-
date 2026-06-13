# PJME-Energy-Demand-Forecasting-Using-XGBoost-Machine-Learning-time-series-
This project is a machine learning-based energy demand forecasting system that predicts future electricity consumption for the PJM East (PJME) power region. The system uses historical energy demand data and time-based features such as hour, day, month, quarter, and year to forecast electricity load in megawatts (MW).

# PJME Energy Demand Forecasting Using XGBoost

## Overview

This project is a Machine Learning-based Energy Demand Forecasting System that predicts electricity consumption (in MW) for the PJM East (PJME) region using the XGBoost Regression algorithm. The model learns historical energy consumption patterns and forecasts future electricity demand based on time-related features such as hour, day, month, quarter, and year.

An interactive Streamlit web application is provided for generating real-time predictions, viewing historical trends, and forecasting future energy demand.

---

## Features

* Hourly electricity demand prediction
* Future demand forecasting for multiple days
* Interactive Streamlit dashboard
* Historical demand visualization
* CSV export for forecast results
* Pre-trained XGBoost model deployment
* Fast and accurate predictions

---

## Project Structure

```text
PJME-Energy-Forecasting/
│
├── app.py
├── train_model.py
├── model_utils.py
├── pjme_xgb_model.json
├── model_metadata.json
├── PJME_hourly.csv
├── requirements.txt
└── README.md
```

---

## Dataset

The project uses the PJME Hourly Energy Consumption Dataset.

### Target Variable

```text
PJME_MW
```

Represents hourly electricity demand in megawatts (MW).

### Features Used

| Feature   | Description        |
| --------- | ------------------ |
| dayofyear | Day number in year |
| hour      | Hour of day (0–23) |
| dayofweek | Day of week (0–6)  |
| quarter   | Quarter of year    |
| month     | Month number       |
| year      | Year value         |

---

## Machine Learning Model

### Algorithm

```text
XGBoost Regressor
```

### Model Parameters

```python
n_estimators = 700
max_depth = 3
learning_rate = 0.03
subsample = 0.9
colsample_bytree = 0.9
objective = "reg:squarederror"
```

### Why XGBoost?

* High prediction accuracy
* Handles nonlinear relationships
* Fast training and inference
* Robust to overfitting
* Excellent performance on tabular datasets

---

## Performance Metrics

| Metric          | Value       |
| --------------- | ----------- |
| Total Records   | 145,366     |
| Training Period | 2002 – 2014 |
| Testing Period  | 2015 – 2018 |
| RMSE            | 3755.97 MW  |
| MAE             | 2859.61 MW  |

---

## Installation

### Clone Repository

```bash
git clone https://github.com/your-username/pjme-energy-forecasting.git
cd pjme-energy-forecasting
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Requirements

```text
pandas>=1.5
scikit-learn>=1.2
streamlit>=1.25
xgboost>=1.7
```

---

## Training the Model

Run the training script:

```bash
python train_model.py
```

This will:

* Load historical energy data
* Generate time-based features
* Train the XGBoost model
* Evaluate model performance
* Save the trained model
* Save metadata and evaluation metrics

Generated files:

```text
pjme_xgb_model.json
model_metadata.json
```

---

## Running the Application

Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## Application Features

### Single Prediction

Predict electricity demand for a specific:

* Date
* Hour

Example:

```text
Date : 25-Dec-2026
Hour : 18:00
```

Output:

```text
Predicted Demand : 43,000 MW
```

---

### Forecast Range

Generate predictions for:

* Multiple future days
* Hourly intervals

Includes:

* Interactive line chart
* Forecast table
* CSV download option

---

### Historical Data Analysis

View historical energy demand trends.

Features:

* Custom date range selection
* Interactive charts
* Historical demand records

---

## Workflow

```text
Historical Energy Data
            │
            ▼
     Feature Engineering
            │
            ▼
      XGBoost Training
            │
            ▼
      Model Evaluation
            │
            ▼
       Save Model
            │
            ▼
    Streamlit Dashboard
            │
            ▼
 Future Energy Forecasts
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* XGBoost
* Streamlit

---

## Future Improvements

* Integrate weather data
* Add LSTM and Transformer models
* Hyperparameter optimization
* Real-time API integration
* Multi-region energy forecasting
* Advanced visualization dashboards

---

## Applications

* Power generation planning
* Smart grid management
* Load balancing
* Energy resource allocation
* Demand forecasting for utilities
* Renewable energy integration

---

## Conclusion

This project demonstrates how machine learning can be used to accurately forecast electricity demand using historical consumption data. By leveraging XGBoost and time-based feature engineering, the system provides reliable demand predictions that can support efficient energy planning and operational decision-making.

---

## Author

**Chirag Vyas**
M.Tech (Artificial Intelligence & Data Science)
Indian Institute of Information Technology, Kota

---

## License

This project is intended for educational and research purposes.

