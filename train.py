"""
Bulldozer Price Prediction — Training Pipeline
Model: HistGradientBoostingRegressor
Metric: RMSLE (Root Mean Squared Log Error)
"""
import pandas as pd
import numpy as np
import joblib, os
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.preprocessing import OrdinalEncoder

BASE         = os.path.dirname(os.path.abspath(__file__))
TRAIN_CSV    = os.path.join(BASE, "TrainAndValid.csv")
VALID_CSV    = os.path.join(BASE, "Valid.csv")
VALID_SOL    = os.path.join(BASE, "ValidSolution.csv")
MODEL_OUT    = os.path.join(BASE, "model.joblib")
METADATA_OUT = os.path.join(BASE, "model_metadata.joblib")

NUMERIC_FEATURES = [
    "YearMade","MachineHoursCurrentMeter",
    "saleYear","saleMonth","saleDayOfWeek","saleDay",
]

# All categorical columns (will be ordinal-encoded; high-cardinality ones
# treated as continuous int by HistGB — still valid signal)
CATEGORICAL_FEATURES = [
    "UsageBand","ProductGroup","ProductGroupDesc","ProductSize",
    "fiBaseModel","fiSecondaryDesc","fiModelSeries","fiModelDescriptor",
    "fiProductClassDesc","state","Drive_System","Enclosure","Forks",
    "Pad_Type","Ride_Control","Stick","Transmission","Turbocharged",
    "Blade_Extension","Blade_Width","Enclosure_Type","Engine_Horsepower",
    "Hydraulics","Pushblock","Ripper","Scarifier","Tip_Control","Tire_Size",
    "Coupler","Coupler_System","Grouser_Tracks","Hydraulics_Flow",
    "Track_Type","Undercarriage_Pad_Width","Stick_Length","Thumb",
    "Pattern_Changer","Grouser_Type","Backhoe_Mounting","Blade_Type",
    "Travel_Controls","Differential_Type","Steering_Controls",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "SalePrice"
# Columns with <= 255 unique values — HistGB can use native categorical splits
LOW_CARD_CATS = {
    "UsageBand","ProductGroup","ProductGroupDesc","ProductSize",
    "fiSecondaryDesc","fiModelSeries","fiModelDescriptor",
    "fiProductClassDesc","state","Drive_System","Enclosure","Forks",
    "Pad_Type","Ride_Control","Stick","Transmission","Turbocharged",
    "Blade_Extension","Blade_Width","Enclosure_Type","Engine_Horsepower",
    "Hydraulics","Pushblock","Ripper","Scarifier","Tip_Control","Tire_Size",
    "Coupler","Coupler_System","Grouser_Tracks","Hydraulics_Flow",
    "Track_Type","Undercarriage_Pad_Width","Stick_Length","Thumb",
    "Pattern_Changer","Grouser_Type","Backhoe_Mounting","Blade_Type",
    "Travel_Controls","Differential_Type","Steering_Controls",
}


def engineer_features(df):
    df = df.copy()
    df["saledate"]      = pd.to_datetime(df["saledate"])
    df["saleYear"]      = df["saledate"].dt.year
    df["saleMonth"]     = df["saledate"].dt.month
    df["saleDay"]       = df["saledate"].dt.day
    df["saleDayOfWeek"] = df["saledate"].dt.dayofweek
    df["YearMade"]      = df["YearMade"].clip(lower=1900)
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str)
        else:
            df[col] = "Unknown"
    return df


def rmsle(y_true, y_pred):
    return np.sqrt(mean_squared_log_error(y_true, np.clip(y_pred, 0, None)))


def main():
    print("Loading data...")
    train_df  = pd.read_csv(TRAIN_CSV, low_memory=False)
    valid_df  = pd.read_csv(VALID_CSV,  low_memory=False)
    valid_sol = pd.read_csv(VALID_SOL,  low_memory=False)
    valid_df  = valid_df.merge(valid_sol[["SalesID","SalePrice"]], on="SalesID")
    print(f"  Train: {train_df.shape}  Valid: {valid_df.shape}")

    print("Engineering features...")
    train_df = engineer_features(train_df)
    valid_df = engineer_features(valid_df)

    X_train_raw = train_df[ALL_FEATURES]
    y_train     = np.log1p(train_df[TARGET])
    X_valid_raw = valid_df[ALL_FEATURES]
    y_valid_raw = valid_df[TARGET]

    # Build per-column categories (include "Unknown" for unseen values)
    print("Building OrdinalEncoder...")
    cat_categories = []
    cat_options    = {}
    for col in CATEGORICAL_FEATURES:
        cats = sorted(X_train_raw[col].unique().tolist())
        if "Unknown" not in cats:
            cats = ["Unknown"] + cats
        cat_categories.append(cats)
        cat_options[col] = [c for c in cats if c != "Unknown"]

    enc = OrdinalEncoder(
        categories=cat_categories,
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )

    X_train_cat = enc.fit_transform(X_train_raw[CATEGORICAL_FEATURES])
    X_valid_cat = enc.transform(X_valid_raw[CATEGORICAL_FEATURES])

    X_train_num = X_train_raw[NUMERIC_FEATURES].to_numpy(dtype=float)
    X_valid_num = X_valid_raw[NUMERIC_FEATURES].to_numpy(dtype=float)

    X_train_enc = np.hstack([X_train_num, X_train_cat])
    X_valid_enc = np.hstack([X_valid_num, X_valid_cat])

    # Indices of low-cardinality categoricals (safe to treat as native cats)
    num_numeric = len(NUMERIC_FEATURES)
    cat_indices = [
        num_numeric + i
        for i, col in enumerate(CATEGORICAL_FEATURES)
        if col in LOW_CARD_CATS
    ]

    print("Training HistGradientBoostingRegressor...")
    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_depth=7,
        min_samples_leaf=20,
        l2_regularization=0.1,
        random_state=42,
        categorical_features=cat_indices,
    )
    model.fit(X_train_enc, y_train)

    print("Evaluating...")
    train_pred = np.expm1(model.predict(X_train_enc))
    valid_pred = np.expm1(model.predict(X_valid_enc))

    train_rmsle = rmsle(np.expm1(y_train), train_pred)
    valid_rmsle = rmsle(y_valid_raw, valid_pred)
    print(f"  Train RMSLE: {train_rmsle:.4f}")
    print(f"  Valid RMSLE: {valid_rmsle:.4f}")

    print("Saving artifacts...")
    artifact = {
        "model":               model,
        "enc":                 enc,
        "numeric_features":    NUMERIC_FEATURES,
        "categorical_features":CATEGORICAL_FEATURES,
        "all_features":        ALL_FEATURES,
        "cat_indices":         cat_indices,
    }
    joblib.dump(artifact, MODEL_OUT)

    metadata = {
        "train_rmsle":  train_rmsle,
        "valid_rmsle":  valid_rmsle,
        "cat_options":  cat_options,
        "numeric_stats":{
            col: {
                "min":    float(X_train_raw[col].min()),
                "max":    float(X_train_raw[col].max()),
                "median": float(X_train_raw[col].median()),
            }
            for col in NUMERIC_FEATURES
        },
        "sale_price_stats": {
            "min":    float(np.expm1(y_train).min()),
            "max":    float(np.expm1(y_train).max()),
            "mean":   float(np.expm1(y_train).mean()),
            "median": float(np.expm1(y_train).median()),
        },
    }
    joblib.dump(metadata, METADATA_OUT)
    print(f"  model.joblib      → {MODEL_OUT}")
    print(f"  model_metadata.joblib → {METADATA_OUT}")
    print("Done!")


if __name__ == "__main__":
    main()
