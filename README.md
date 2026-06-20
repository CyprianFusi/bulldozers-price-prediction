<div align="center">
  <img src="https://raw.githubusercontent.com/CyprianFusi/bulldozers-price-prediction/main/assets/binati_logo.png" alt="BINATI AI Logo" width="75"/><strong></strong>

# Bulldozer Auction Price Predictor 🚜

  _By **BINATI AInalytics**_
</div>

A machine learning web application that predicts the hammer price of heavy construction equipment at auction. Built with scikit-learn and Streamlit.

---

## Screenshots

### Single Prediction
![Single Prediction — form top](https://raw.githubusercontent.com/CyprianFusi/bulldozers-price-prediction/main/assets/ui_1.png)
![Single Prediction — form bottom](https://raw.githubusercontent.com/CyprianFusi/bulldozers-price-prediction/main/assets/ui_2.png)

### Batch Prediction
![Batch Prediction — CSV upload](https://raw.githubusercontent.com/CyprianFusi/bulldozers-price-prediction/main/assets/ui_6.png)
![Batch Prediction — results table](https://raw.githubusercontent.com/CyprianFusi/bulldozers-price-prediction/main/assets/ui_7.png)

---

## Quick Start

Run the app locally:

```bash
.venv\Scripts\streamlit.exe run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Overview

| | |
|---|---|
| **Model** | `HistGradientBoostingRegressor` |
| **Metric** | RMSLE (Root Mean Squared Log Error) |
| **Training rows** | 412,698 auction records |
| **Features** | 47 (numeric + categorical) |
| **Prediction target** | `SalePrice` (USD) |

---

## Project Structure

```
bulldozers-price-prediction/
├── app.py                    # Streamlit web application
├── train.py                  # Training pipeline
├── model.joblib              # Serialised model artifact (generated)
├── model_metadata.joblib     # Stats & category lists (generated)
├── Train/
│   └── Train.csv
├── Valid/
│   └── Valid.csv
├── TrainAndValid/
│   └── TrainAndValid.csv
├── ValidSolution.csv
├── Machine_Appendix.csv
├── Data Dictionary.xlsx
└── .venv/                    # Virtual environment (Python 3.14)
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- The dataset CSV files (see [Data](#data) section)

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/bulldozers-price-prediction.git
   cd bulldozers-price-prediction
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv .venv

   # Windows
   .venv\Scripts\Activate.ps1

   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install scikit-learn==1.9.0 numpy pandas joblib streamlit plotly
   ```

### Train the model

```bash
python train.py
```

This reads `TrainAndValid.csv` and `Valid.csv`, trains the model, evaluates against the validation set, and writes `model.joblib` and `model_metadata.joblib` to the project root.

### Run the app

```bash
# Using the venv directly (no activation needed)
.venv\Scripts\streamlit.exe run app.py

# Or after activating the venv
streamlit run app.py
```

> **Important:** Always run the app with the same virtual environment used for training. Using a different Python environment with mismatched scikit-learn or numpy versions will cause a loading error.

---

## Model

### Algorithm

`HistGradientBoostingRegressor` — a histogram-based gradient boosting tree ensemble that natively handles missing values and large datasets efficiently.

### Feature Engineering

| Step | Detail |
|---|---|
| Date parsing | `saledate` → `saleYear`, `saleMonth`, `saleDay`, `saleDayOfWeek` |
| Year clipping | `YearMade` clipped to ≥ 1900 to remove invalid entries |
| Categorical fill | Missing strings replaced with `"Unknown"` |
| Encoding | `OrdinalEncoder` with `unknown_value=-1` for unseen categories |
| Cat. splits | Low-cardinality columns (≤ 255 uniques) use native categorical splits |

### Hyperparameters

```python
HistGradientBoostingRegressor(
    max_iter=300,
    learning_rate=0.05,
    max_depth=7,
    min_samples_leaf=20,
    l2_regularization=0.1,
    random_state=42,
)
```

### Target Transformation

Sale prices are `log1p`-transformed before training and `expm1`-transformed at inference to penalise relative errors equally across the price range.

### Evaluation Metric

$$\text{RMSLE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(\log(1+\hat{y}_i) - \log(1+y_i)\right)^2}$$

RMSLE is scale-invariant and penalises under-prediction more than over-prediction — well suited to auction price data that spans several orders of magnitude.

---

## Data

The dataset comes from the **[Blue Book for Bulldozers](https://www.kaggle.com/c/bluebook-for-bulldozers/data)** Kaggle competition.

| File | Description |
|---|---|
| `TrainAndValid.csv` | Full labelled training set (412,698 rows) |
| `Valid.csv` | Validation set (without prices) |
| `ValidSolution.csv` | Validation set ground-truth prices |
| `Test.csv` | Held-out test set |
| `Machine_Appendix.csv` | Machine specification reference |
| `Data Dictionary.xlsx` | Column definitions |

---

## App Features

- **Single prediction** — fill in equipment details via a form and get an instant price estimate with a gauge chart
- **Batch prediction** — upload a CSV file and download predictions for all rows
- **Model info sidebar** — training/validation RMSLE and training-set price distribution at a glance

---

## Dependencies

| Package | Version |
|---|---|
| `scikit-learn` | 1.9.0 |
| `numpy` | 2.4.6 |
| `pandas` | latest |
| `joblib` | latest |
| `streamlit` | latest |
| `plotly` | latest |

---

## License

This project is released under the [MIT License](LICENSE).
