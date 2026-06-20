"""
Bulldozer Auction Price Predictor — Streamlit App
"""
import os, datetime
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bulldozer Auction Price Predictor",
    page_icon="🚜",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Load model & metadata ────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    artifact = joblib.load(os.path.join(BASE, "model.joblib"))
    metadata = joblib.load(os.path.join(BASE, "model_metadata.joblib"))
    return artifact, metadata

try:
    artifact, metadata = load_model()
except FileNotFoundError:
    st.error("❌ Model not found. Run `python train.py` first to train the model.")
    st.stop()

model        = artifact["model"]
enc          = artifact["enc"]
num_features = artifact["numeric_features"]
cat_features = artifact["categorical_features"]
cat_indices  = artifact["cat_indices"]
cat_options  = metadata["cat_options"]
num_stats    = metadata["numeric_stats"]
price_stats  = metadata["sale_price_stats"]
train_rmsle  = metadata["train_rmsle"]
valid_rmsle  = metadata["valid_rmsle"]


# ─── Predict helper ───────────────────────────────────────────────────────────
def predict(inputs: dict) -> float:
    """inputs: dict of {feature_name: value} for ALL_FEATURES (after date engineering)"""
    num_vals = np.array([[inputs[c] for c in num_features]], dtype=float)
    cat_vals = pd.DataFrame([[inputs[c] for c in cat_features]], columns=cat_features)
    cat_enc  = enc.transform(cat_vals)
    X = np.hstack([num_vals, cat_enc])
    log_pred = model.predict(X)[0]
    return float(np.expm1(log_pred))


# ─── Sidebar: model info ───────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/emoji/96/bulldozer.png", width=80)
    st.title("🚜 Bulldozer\nPrice Predictor")
    st.divider()
    st.subheader("Model Performance")
    col1, col2 = st.columns(2)
    col1.metric("Train RMSLE", f"{train_rmsle:.4f}")
    col2.metric("Valid RMSLE", f"{valid_rmsle:.4f}", help="Lower is better")
    st.caption(
        "Model: Histogram-based Gradient Boosting Regressor  \n"
        "Trained on 412,698 auction records  \n"
        "Metric: Root Mean Squared Log Error"
    )
    st.divider()
    st.subheader("Price Distribution (Training)")
    st.write(f"Min: **${price_stats['min']:,.0f}**")
    st.write(f"Median: **${price_stats['median']:,.0f}**")
    st.write(f"Mean: **${price_stats['mean']:,.0f}**")
    st.write(f"Max: **${price_stats['max']:,.0f}**")


# ─── Main content ─────────────────────────────────────────────────────────────
st.title("🚜 Bulldozer Auction Price Predictor")
st.markdown(
    "Predict the sale price of heavy equipment at auction based on **usage**, "
    "**equipment type**, and **configuration**. Fill in the fields below and click **Predict**."
)

tab_predict, tab_batch, tab_about = st.tabs(["🔮 Single Prediction", "📋 Batch Prediction", "ℹ️ About"])


# ═══════════════════════════════════════════════════════════════
# TAB 1 — Single Prediction
# ═══════════════════════════════════════════════════════════════
with tab_predict:
    with st.form("prediction_form"):

        st.subheader("📅 Sale Information")
        col_a, col_b, col_c = st.columns(3)
        sale_date   = col_a.date_input("Sale Date", value=datetime.date(2012, 1, 1),
                                        min_value=datetime.date(1990, 1, 1),
                                        max_value=datetime.date(2030, 12, 31))
        state_val   = col_b.selectbox("State / Region", ["Unknown"] + cat_options.get("state", []))
        auc_group   = col_c.selectbox("Product Group",
                                       cat_options.get("ProductGroup", ["WL"]),
                                       help="Main category of equipment")

        st.divider()
        st.subheader("🔧 Equipment Identity")
        col1, col2, col3 = st.columns(3)
        product_size    = col1.selectbox("Product Size",
                                          ["Unknown"] + cat_options.get("ProductSize", []))
        product_group_desc = col2.selectbox("Product Group Desc",
                                             ["Unknown"] + cat_options.get("ProductGroupDesc", []))
        fi_class_desc   = col3.selectbox("Class Description",
                                          ["Unknown"] + cat_options.get("fiProductClassDesc", []))

        col4, col5, col6 = st.columns(3)
        fi_base_model   = col4.selectbox("Base Model",
                                          ["Unknown"] + cat_options.get("fiBaseModel", [])[:200],
                                          help="Model family (showing first 200)")
        fi_sec_desc     = col5.selectbox("Secondary Description",
                                          ["Unknown"] + cat_options.get("fiSecondaryDesc", []))
        fi_model_series = col6.selectbox("Model Series",
                                          ["Unknown"] + cat_options.get("fiModelSeries", []))

        fi_model_descriptor = st.selectbox("Model Descriptor",
                                            ["Unknown"] + cat_options.get("fiModelDescriptor", []))

        st.divider()
        st.subheader("⏱️ Usage")
        col7, col8, col9 = st.columns(3)
        year_made    = col7.number_input("Year Made", min_value=1920, max_value=2014,
                                          value=int(num_stats["YearMade"]["median"]))
        machine_hrs  = col8.number_input("Machine Hours (current meter)",
                                          min_value=0, max_value=100000,
                                          value=int(num_stats["MachineHoursCurrentMeter"]["median"]))
        usage_band   = col9.selectbox("Usage Band",
                                       ["Unknown"] + cat_options.get("UsageBand", []),
                                       help="Low / Medium / High relative to comparable machines")

        st.divider()
        st.subheader("⚙️ Configuration")
        cfg_cols = st.columns(4)
        drive_system  = cfg_cols[0].selectbox("Drive System",  ["Unknown"] + cat_options.get("Drive_System", []))
        enclosure     = cfg_cols[1].selectbox("Enclosure",     ["Unknown"] + cat_options.get("Enclosure", []))
        hydraulics    = cfg_cols[2].selectbox("Hydraulics",    ["Unknown"] + cat_options.get("Hydraulics", []))
        transmission  = cfg_cols[3].selectbox("Transmission",  ["Unknown"] + cat_options.get("Transmission", []))

        cfg_cols2 = st.columns(4)
        forks        = cfg_cols2[0].selectbox("Forks",         ["Unknown"] + cat_options.get("Forks", []))
        ride_control = cfg_cols2[1].selectbox("Ride Control",  ["Unknown"] + cat_options.get("Ride_Control", []))
        stick        = cfg_cols2[2].selectbox("Stick",         ["Unknown"] + cat_options.get("Stick", []))
        turbocharged = cfg_cols2[3].selectbox("Turbocharged",  ["Unknown"] + cat_options.get("Turbocharged", []))

        with st.expander("➕ Additional Configuration"):
            adv_cols = st.columns(4)
            blade_ext   = adv_cols[0].selectbox("Blade Extension",  ["Unknown"] + cat_options.get("Blade_Extension", []))
            blade_width = adv_cols[1].selectbox("Blade Width",      ["Unknown"] + cat_options.get("Blade_Width", []))
            enc_type    = adv_cols[2].selectbox("Enclosure Type",   ["Unknown"] + cat_options.get("Enclosure_Type", []))
            eng_hp      = adv_cols[3].selectbox("Engine Horsepower",["Unknown"] + cat_options.get("Engine_Horsepower", []))

            adv_cols2 = st.columns(4)
            pushblock  = adv_cols2[0].selectbox("Pushblock",    ["Unknown"] + cat_options.get("Pushblock", []))
            ripper     = adv_cols2[1].selectbox("Ripper",       ["Unknown"] + cat_options.get("Ripper", []))
            scarifier  = adv_cols2[2].selectbox("Scarifier",    ["Unknown"] + cat_options.get("Scarifier", []))
            tip_ctrl   = adv_cols2[3].selectbox("Tip Control",  ["Unknown"] + cat_options.get("Tip_Control", []))

            adv_cols3 = st.columns(4)
            tire_size  = adv_cols3[0].selectbox("Tire Size",       ["Unknown"] + cat_options.get("Tire_Size", []))
            coupler    = adv_cols3[1].selectbox("Coupler",         ["Unknown"] + cat_options.get("Coupler", []))
            coupler_sys= adv_cols3[2].selectbox("Coupler System",  ["Unknown"] + cat_options.get("Coupler_System", []))
            gsr_tracks = adv_cols3[3].selectbox("Grouser Tracks",  ["Unknown"] + cat_options.get("Grouser_Tracks", []))

            adv_cols4 = st.columns(4)
            hyd_flow   = adv_cols4[0].selectbox("Hydraulics Flow", ["Unknown"] + cat_options.get("Hydraulics_Flow", []))
            track_type = adv_cols4[1].selectbox("Track Type",      ["Unknown"] + cat_options.get("Track_Type", []))
            uc_pad_w   = adv_cols4[2].selectbox("Undercarriage Pad Width", ["Unknown"] + cat_options.get("Undercarriage_Pad_Width", []))
            stick_len  = adv_cols4[3].selectbox("Stick Length",    ["Unknown"] + cat_options.get("Stick_Length", []))

            adv_cols5 = st.columns(4)
            thumb       = adv_cols5[0].selectbox("Thumb",          ["Unknown"] + cat_options.get("Thumb", []))
            pat_changer = adv_cols5[1].selectbox("Pattern Changer",["Unknown"] + cat_options.get("Pattern_Changer", []))
            gsr_type    = adv_cols5[2].selectbox("Grouser Type",   ["Unknown"] + cat_options.get("Grouser_Type", []))
            bh_mount    = adv_cols5[3].selectbox("Backhoe Mounting",["Unknown"] + cat_options.get("Backhoe_Mounting", []))

            adv_cols6 = st.columns(4)
            blade_type  = adv_cols6[0].selectbox("Blade Type",      ["Unknown"] + cat_options.get("Blade_Type", []))
            travel_ctrl = adv_cols6[1].selectbox("Travel Controls", ["Unknown"] + cat_options.get("Travel_Controls", []))
            diff_type   = adv_cols6[2].selectbox("Differential Type",["Unknown"] + cat_options.get("Differential_Type", []))
            steer_ctrl  = adv_cols6[3].selectbox("Steering Controls",["Unknown"] + cat_options.get("Steering_Controls", []))

            pad_type    = adv_cols6[3] if False else st.selectbox(
                "Pad Type", ["Unknown"] + cat_options.get("Pad_Type", []))

        submitted = st.form_submit_button("🔮 Predict Auction Price", use_container_width=True, type="primary")

    if submitted:
        sale_dt = pd.Timestamp(sale_date)
        inputs = {
            # Numeric
            "YearMade":                  int(year_made),
            "MachineHoursCurrentMeter":  float(machine_hrs),
            "saleYear":                  sale_dt.year,
            "saleMonth":                 sale_dt.month,
            "saleDay":                   sale_dt.day,
            "saleDayOfWeek":             sale_dt.dayofweek,
            # Categorical
            "UsageBand":             usage_band,
            "ProductGroup":          auc_group,
            "ProductGroupDesc":      product_group_desc,
            "ProductSize":           product_size,
            "fiBaseModel":           fi_base_model,
            "fiSecondaryDesc":       fi_sec_desc,
            "fiModelSeries":         fi_model_series,
            "fiModelDescriptor":     fi_model_descriptor,
            "fiProductClassDesc":    fi_class_desc,
            "state":                 state_val,
            "Drive_System":          drive_system,
            "Enclosure":             enclosure,
            "Forks":                 forks,
            "Pad_Type":              pad_type,
            "Ride_Control":          ride_control,
            "Stick":                 stick,
            "Transmission":          transmission,
            "Turbocharged":          turbocharged,
            "Blade_Extension":       blade_ext,
            "Blade_Width":           blade_width,
            "Enclosure_Type":        enc_type,
            "Engine_Horsepower":     eng_hp,
            "Hydraulics":            hydraulics,
            "Pushblock":             pushblock,
            "Ripper":                ripper,
            "Scarifier":             scarifier,
            "Tip_Control":           tip_ctrl,
            "Tire_Size":             tire_size,
            "Coupler":               coupler,
            "Coupler_System":        coupler_sys,
            "Grouser_Tracks":        gsr_tracks,
            "Hydraulics_Flow":       hyd_flow,
            "Track_Type":            track_type,
            "Undercarriage_Pad_Width": uc_pad_w,
            "Stick_Length":          stick_len,
            "Thumb":                 thumb,
            "Pattern_Changer":       pat_changer,
            "Grouser_Type":          gsr_type,
            "Backhoe_Mounting":      bh_mount,
            "Blade_Type":            blade_type,
            "Travel_Controls":       travel_ctrl,
            "Differential_Type":     diff_type,
            "Steering_Controls":     steer_ctrl,
        }

        predicted_price = predict(inputs)

        st.divider()
        col_res, col_gauge = st.columns([1, 2])

        with col_res:
            st.success(f"### 💰 Predicted Auction Price")
            st.metric(
                label="Estimated Sale Price",
                value=f"${predicted_price:,.0f}",
                delta=f"${predicted_price - price_stats['median']:+,.0f} vs. median",
            )
            st.caption(
                f"Trained median: **${price_stats['median']:,.0f}** | "
                f"Model RMSLE: **{valid_rmsle:.4f}**"
            )
            pct = min(predicted_price / price_stats["max"], 1.0) * 100
            st.progress(int(pct), text=f"{pct:.0f}% of max observed price")

        with col_gauge:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=predicted_price,
                number={"prefix": "$", "valueformat": ",.0f"},
                title={"text": "Predicted Auction Price"},
                gauge={
                    "axis": {"range": [0, price_stats["max"]]},
                    "bar": {"color": "#FF6B35"},
                    "steps": [
                        {"range": [0, price_stats["median"]*0.5], "color": "#e8f4f8"},
                        {"range": [price_stats["median"]*0.5, price_stats["median"]], "color": "#b8dff0"},
                        {"range": [price_stats["median"], price_stats["mean"]], "color": "#88c6e8"},
                        {"range": [price_stats["mean"], price_stats["max"]], "color": "#5aaee0"},
                    ],
                    "threshold": {
                        "line": {"color": "green", "width": 4},
                        "thickness": 0.75,
                        "value": price_stats["median"],
                    },
                },
            ))
            fig.update_layout(height=280, margin=dict(t=30, b=0, l=30, r=30))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("🟢 Green line = training set median price")


# ═══════════════════════════════════════════════════════════════
# TAB 2 — Batch Prediction (CSV upload)
# ═══════════════════════════════════════════════════════════════
with tab_batch:
    st.subheader("Upload a CSV for batch predictions")
    st.markdown(
        "Upload a CSV with the same columns as the training data "
        "(no `SalePrice` column needed). The app will add a `PredictedSalePrice` column."
    )

    sample_cols = ["YearMade","MachineHoursCurrentMeter","UsageBand","saledate",
                   "ProductGroup","ProductSize","state","Enclosure","Hydraulics"]
    st.caption(f"Required columns include: `{', '.join(sample_cols)}` ...")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        try:
            df_upload = pd.read_csv(uploaded, low_memory=False)
            st.write(f"Loaded {len(df_upload):,} rows × {len(df_upload.columns)} columns")

            # Engineer features
            from train import engineer_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES, ALL_FEATURES
            df_eng = engineer_features(df_upload)

            # Encode
            X_num = df_eng[NUMERIC_FEATURES].to_numpy(dtype=float)
            X_cat = enc.transform(df_eng[CATEGORICAL_FEATURES].astype(str).fillna("Unknown"))
            X_enc = np.hstack([X_num, X_cat])

            preds = np.expm1(model.predict(X_enc))
            df_upload["PredictedSalePrice"] = preds.round(2)

            st.success(f"✅ Predictions complete for {len(df_upload):,} rows")
            st.dataframe(df_upload[["PredictedSalePrice"] + [c for c in df_upload.columns if c != "PredictedSalePrice"]].head(50))

            csv_out = df_upload.to_csv(index=False).encode()
            st.download_button(
                label="⬇️ Download predictions CSV",
                data=csv_out,
                file_name="bulldozer_predictions.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Error processing file: {e}")


# ═══════════════════════════════════════════════════════════════
# TAB 3 — About
# ═══════════════════════════════════════════════════════════════
with tab_about:
    st.subheader("About this project")
    st.markdown("""
### Bulldozer Auction Price Prediction

This app demonstrates a machine learning model trained on **412,698 auction records**
of heavy construction equipment. The model predicts the hammer price a piece of equipment 
would achieve at auction.

#### Data
- Source: Historical auction result postings
- Target: `SalePrice` (USD)
- Features: Equipment type, configuration, usage metrics, sale date & location

#### Model
- **Algorithm**: Histogram-based Gradient Boosting Regressor (`HistGradientBoostingRegressor`)
- Targets are log-transformed (`log1p`) before training and back-transformed at prediction time
- Categorical features are ordinal-encoded; high-cardinality columns (>255 unique values)
  are treated as continuous ordered variables

#### Evaluation Metric
> **RMSLE** — Root Mean Squared Log Error  
> `RMSLE = √( mean( (log(1+ŷ) − log(1+y))² ) )`
>
> RMSLE penalizes under-prediction more than over-prediction and is scale-invariant,
> making it ideal for price data spanning a wide range.

| Split | RMSLE |
|-------|-------|
| Training | {train_rmsle:.4f} |
| Validation | {valid_rmsle:.4f} |

#### Key Features (by importance)
Features that most drive the predicted price:
- **YearMade** — newer machines sell for more
- **saleYear** — market conditions over time
- **MachineHoursCurrentMeter** — usage/wear indicator
- **ProductGroup / ProductSize** — equipment category
- **Enclosure type**, **Hydraulics** — configuration quality

#### How to retrain
```bash
cd bulldozers-price-prediction/
python train.py
```
Then restart the Streamlit app.
""".format(train_rmsle=train_rmsle, valid_rmsle=valid_rmsle))
