import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -----------------------------
# Page setup and model loading
# -----------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "selected_model.joblib"
CHURN_THRESHOLD = 0.70
FEATURES = ["Recency", "Frequency", "Monetary"]

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("Customer Churn Prediction Dashboard")
st.write(
    "Predict customer churn using the final XGBoost RFM model. "
    "A customer is classified as high churn risk when the predicted "
    "churn probability is at least 0.70."
)

try:
    model = load_model()
except Exception as error:
    st.error(
        "The model could not be loaded. Make sure "
        "'selected_model.joblib' is in the same folder as app.py."
    )
    st.exception(error)
    st.stop()

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("Model information")
st.sidebar.write("**Model:** XGBoost Classifier")
st.sidebar.write("**Features:** Recency, Frequency, Monetary")
st.sidebar.write(f"**Churn threshold:** {CHURN_THRESHOLD:.2f}")
st.sidebar.caption(
    "Class 1 = churn; Class 0 = non-churn. "
    "The threshold is applied by this app."
)

# -----------------------------
# Single customer prediction
# -----------------------------
st.header("1. Predict an individual customer")

st.write(
    "Enter the customer's purchase behavior using the same units "
    "and calculation method used when creating the model features."
)

with st.form("single_customer_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        recency = st.number_input(
            "Recency (days)",
            min_value=0.0,
            value=30.0,
            step=1.0
        )

    with col2:
        frequency = st.number_input(
            "Frequency (number of invoices)",
            min_value=0.0,
            value=3.0,
            step=1.0
        )

    with col3:
        monetary = st.number_input(
            "Monetary (£)",
            min_value=0.0,
            value=500.0,
            step=10.0
        )

    submitted = st.form_submit_button("Predict churn")

if submitted:
    input_data = pd.DataFrame(
        [[recency, frequency, monetary]],
        columns=FEATURES
    )

    probability = float(model.predict_proba(input_data)[0][1])
    prediction = int(probability >= CHURN_THRESHOLD)

    left, right = st.columns(2)
    left.metric("Predicted churn probability", f"{probability:.1%}")
    right.metric(
        "Classification",
        "High churn risk" if prediction == 1 else "Low churn risk"
    )

    if prediction == 1:
        st.warning(
            "This customer is classified as high churn risk "
            "because the predicted probability is at least 70%."
        )
    else:
        st.success(
            "This customer is classified as low churn risk "
            "because the predicted probability is below 70%."
        )

# -----------------------------
# Batch prediction
# -----------------------------
st.header("2. Predict churn for multiple customers")

st.write(
    "Upload a CSV containing the three model features. "
    "The column names must be exactly: Recency, Frequency, Monetary."
)

uploaded_file = st.file_uploader(
    "Upload customer feature CSV",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        customer_data = pd.read_csv(uploaded_file)

        missing_columns = [
            column for column in FEATURES
            if column not in customer_data.columns
        ]

        if missing_columns:
            st.error(
                "Missing required columns: " + ", ".join(missing_columns)
            )
        elif customer_data.empty:
            st.error("The uploaded CSV has no customer records.")
        else:
            feature_data = customer_data[FEATURES].copy()

            for column in FEATURES:
                feature_data[column] = pd.to_numeric(
                    feature_data[column], errors="coerce"
                )

            if feature_data.isna().any().any():
                st.error(
                    "The three feature columns must contain valid numeric "
                    "values with no missing entries."
                )
            elif (feature_data < 0).any().any():
                st.error("RFM feature values cannot be negative.")
            else:
                probabilities = model.predict_proba(feature_data)[:, 1]

                results = customer_data.copy()
                results["Churn_Probability"] = probabilities
                results["Predicted_Churn"] = (
                    results["Churn_Probability"] >= CHURN_THRESHOLD
                ).astype(int)
                results["Risk_Level"] = results["Predicted_Churn"].map(
                    {1: "High Risk", 0: "Low Risk"}
                )

                st.subheader("Prediction summary")

                total_customers = len(results)
                predicted_churners = int(
                    results["Predicted_Churn"].sum()
                )
                predicted_non_churners = (
                    total_customers - predicted_churners
                )

                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Customers", f"{total_customers:,}")
                metric2.metric(
                    "Predicted churners", f"{predicted_churners:,}"
                )
                metric3.metric(
                    "Predicted non-churners",
                    f"{predicted_non_churners:,}"
                )

                st.subheader("Customer predictions")
                st.dataframe(results, use_container_width=True)

                # Historical spending exposure, not confirmed future loss.
                if "Monetary" in results.columns:
                    predicted_churner_spend = results.loc[
                        results["Predicted_Churn"] == 1, "Monetary"
                    ].sum()

                    weighted_exposure = (
                        results["Monetary"] *
                        results["Churn_Probability"]
                    ).sum()

                    st.subheader("Historical spending exposure")
                    exp1, exp2 = st.columns(2)
                    exp1.metric(
                        "Historical spending of predicted churners",
                        f"£{predicted_churner_spend:,.2f}"
                    )
                    exp2.metric(
                        "Probability-weighted spending estimate",
                        f"£{weighted_exposure:,.2f}"
                    )
                    st.caption(
                        "These figures describe historical spending in the "
                        "uploaded data. They are model-based exposure "
                        "estimates, not confirmed future revenue losses."
                    )

                csv_data = results.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download prediction results",
                    data=csv_data,
                    file_name="customer_churn_predictions.csv",
                    mime="text/csv"
                )

    except Exception as error:
        st.error("The CSV could not be processed.")
        st.exception(error)

st.divider()
st.caption(
    "Academic project demonstration. Predictions support analysis and "
    "should not be treated as certainty about future customer behavior."
)
