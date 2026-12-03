
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -----------------------------
# 1. Page setup and model loading
# -----------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "selected_model.joblib"
TEST_DATA_PATH = Path(__file__).parent / "test_data.csv"

CHURN_THRESHOLD = 0.70

# The selected XGBoost RFM model uses only 3 features
FEATURES = [
    "Recency",
    "Frequency",
    "Monetary"
]

# Complete test dataset: 8 columns
TEST_COLUMNS = [
    "Customer ID",
    "Snapshot",
    "Recency",
    "Frequency",
    "Monetary",
    "ActiveMonths",
    "AverageOrderValue",
    "Churn"
]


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
# 2. Prediction function
# -----------------------------

def predict_churn_probabilities(feature_data):

    # Get the feature names used during model training
    expected_features = getattr(
        model,
        "feature_names_in_",
        None
    )

    if expected_features is None:
        expected_features = model.get_booster().feature_names

    if expected_features is None:
        expected_features = FEATURES

    expected_features = list(expected_features)

    # Check that the model uses the correct RFM features
    if set(expected_features) != set(FEATURES):
        raise ValueError(
            "The model features do not match the dashboard features. "
            f"Model expects: {expected_features}"
        )

    # Create a DataFrame with explicit feature names
    feature_data = pd.DataFrame(
        feature_data,
        columns=FEATURES
    )

    # Arrange features in the exact training order
    feature_data = feature_data[expected_features]

    # Predict probabilities
    probabilities = model.predict_proba(
        feature_data,
        validate_features=False
    )

    # Identify the probability columns for each class
    classes = list(model.classes_)

    class_0_index = classes.index(0)
    class_1_index = classes.index(1)

    non_churn_probability = probabilities[:, class_0_index]
    churn_probability = probabilities[:, class_1_index]

    return non_churn_probability, churn_probability


# -----------------------------
# 3. Sidebar
# -----------------------------

st.sidebar.header("Model Information")

st.sidebar.write("**Model:** XGBoost Classifier")
st.sidebar.write("**Features:** Recency, Frequency, Monetary")
st.sidebar.write(f"**Churn threshold:** {CHURN_THRESHOLD:.2f}")

st.sidebar.caption(
    "Class 0 = Non-churn | Class 1 = Churn"
)


# -----------------------------
# 4. Individual customer prediction
# -----------------------------

st.header("1. Individual Customer Prediction")

st.write(
    "Enter the customer's purchasing behavior to predict "
    "their churn probability."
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

    try:
        non_churn_prob, churn_prob = (
            predict_churn_probabilities(input_data)
        )

        non_churn_prob = float(non_churn_prob[0])
        churn_prob = float(churn_prob[0])

        prediction = int(
            churn_prob >= CHURN_THRESHOLD
        )

        st.subheader("Prediction Probabilities")

        col1, col2 = st.columns(2)

        col1.metric(
            "Non-churn probability (Class 0)",
            f"{non_churn_prob:.2%}"
        )

        col2.metric(
            "Churn probability (Class 1)",
            f"{churn_prob:.2%}"
        )

        st.subheader("Final Prediction")

        if prediction == 1:

            st.warning(
                "High churn risk. The predicted churn probability "
                "is at least 70%."
            )

        else:

            st.success(
                "Low churn risk. The predicted churn probability "
                "is below 70%."
            )

        st.caption(
            "The actual churn outcome is unknown for manually "
            "entered customers, so this section cannot verify "
            "whether the prediction is correct."
        )

    except Exception as error:
        st.error("The individual prediction failed.")
        st.exception(error)


# -----------------------------
# 5. Batch customer prediction
# -----------------------------

st.divider()

st.header("2. Batch Customer Prediction")

st.write(
    "Upload a customer CSV containing the model features. "
    "The dashboard also accepts your complete 8-column test dataset."
)

uploaded_file = st.file_uploader(
    "Upload customer CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        customer_data = pd.read_csv(uploaded_file)

        missing_columns = [
            col for col in FEATURES
            if col not in customer_data.columns
        ]

        if missing_columns:

            st.error(
                "Missing required model features: "
                + ", ".join(missing_columns)
            )

        elif customer_data.empty:

            st.error("The uploaded CSV has no customer records.")

        else:

            feature_data = customer_data[FEATURES].copy()

            for col in FEATURES:
                feature_data[col] = pd.to_numeric(
                    feature_data[col],
                    errors="coerce"
                )

            if feature_data.isna().any().any():

                st.error(
                    "RFM feature columns must contain valid numeric "
                    "values without missing entries."
                )

            elif (feature_data < 0).any().any():

                st.error("RFM feature values cannot be negative.")

            else:

                non_churn_prob, churn_prob = (
                    predict_churn_probabilities(feature_data)
                )

                results = customer_data.copy()

                results["Non_Churn_Probability"] = non_churn_prob
                results["Churn_Probability"] = churn_prob

                results["Predicted_Churn"] = (
                    results["Churn_Probability"]
                    >= CHURN_THRESHOLD
                ).astype(int)

                results["Risk_Level"] = (
                    results["Predicted_Churn"].map(
                        {
                            1: "High Risk",
                            0: "Low Risk"
                        }
                    )
                )

                # Prediction summary
                st.subheader("Prediction Summary")

                total_customers = len(results)

                predicted_churners = int(
                    results["Predicted_Churn"].sum()
                )

                predicted_non_churners = (
                    total_customers - predicted_churners
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total customers",
                    f"{total_customers:,}"
                )

                col2.metric(
                    "Predicted churners",
                    f"{predicted_churners:,}"
                )

                col3.metric(
                    "Predicted non-churners",
                    f"{predicted_non_churners:,}"
                )

                # Display results
                st.subheader("Customer Predictions")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                # Historical spending exposure
                monetary_values = pd.to_numeric(
                    results["Monetary"],
                    errors="coerce"
                )

                if monetary_values.notna().all():

                    predicted_churner_spend = monetary_values[
                        results["Predicted_Churn"] == 1
                    ].sum()

                    weighted_exposure = (
                        monetary_values * results["Churn_Probability"]
                    ).sum()

                    st.subheader("Historical Spending Exposure")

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
                        "These figures describe historical spending "
                        "in the uploaded data. They are exposure "
                        "estimates, not confirmed future revenue losses."
                    )

                # Download results
                csv_data = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download prediction results",
                    data=csv_data,
                    file_name="customer_churn_predictions.csv",
                    mime="text/csv"
                )

    except Exception as error:

        st.error("The CSV could not be processed.")
        st.exception(error)


# -----------------------------
# 6. Test customer prediction and verification
# -----------------------------

st.divider()

st.header("3. Test Customer Prediction & Verification")

st.write(
    "Select a customer observation from the unseen test dataset. "
    "The model will predict churn using the three RFM features "
    "and compare its prediction with the actual churn outcome."
)

if TEST_DATA_PATH.exists():

    try:
        test_data = pd.read_csv(TEST_DATA_PATH)

        # Support both Snapshot and SnapshotDate column names
        if "SnapshotDate" in test_data.columns and "Snapshot" not in test_data.columns:
            test_data = test_data.rename(
                columns={"SnapshotDate": "Snapshot"}
            )

        missing_columns = [
            col for col in TEST_COLUMNS
            if col not in test_data.columns
        ]

        if missing_columns:

            st.error(
                "Test dataset is missing these columns: "
                + ", ".join(missing_columns)
            )

        elif test_data.empty:

            st.error("The test dataset contains no customer records.")

        else:

            test_data = test_data.copy()

            # Convert numerical columns
            numeric_columns = [
                "Recency",
                "Frequency",
                "Monetary",
                "ActiveMonths",
                "AverageOrderValue",
                "Churn"
            ]

            for col in numeric_columns:
                test_data[col] = pd.to_numeric(
                    test_data[col],
                    errors="coerce"
                )

            # Remove rows with missing required values
            valid_rows = test_data[TEST_COLUMNS].notna().all(axis=1)

            removed_rows = int((~valid_rows).sum())

            test_data = test_data.loc[valid_rows].copy()
            test_data = test_data.reset_index(drop=True)

            if removed_rows > 0:

                st.warning(
                    f"{removed_rows} rows with missing or invalid "
                    "required values were excluded."
                )

            if test_data.empty:

                st.error("No valid customer records were found.")

            elif not test_data["Churn"].isin([0, 1]).all():

                st.error(
                    "The Churn column must contain only 0 or 1."
                )

            elif (
                test_data[
                    [
                        "Recency",
                        "Frequency",
                        "Monetary",
                        "ActiveMonths",
                        "AverageOrderValue"
                    ]
                ] < 0
            ).any().any():

                st.error("Feature values cannot be negative.")

            else:

                # Select customer by Customer ID and Snapshot
                selected_index = st.selectbox(
                    "Select a test customer and snapshot",
                    options=test_data.index.tolist(),
                    format_func=lambda i: (
                        f"Customer {test_data.loc[i, 'Customer ID']} "
                        f"| Snapshot: {test_data.loc[i, 'Snapshot']}"
                    )
                )

                customer = test_data.loc[selected_index]

                # Use only the 3 RFM features for prediction
                customer_features = pd.DataFrame(
                    [[customer[col] for col in FEATURES]],
                    columns=FEATURES
                )

                non_churn_prob, churn_prob = (
                    predict_churn_probabilities(customer_features)
                )

                non_churn_prob = float(non_churn_prob[0])
                churn_prob = float(churn_prob[0])

                predicted_churn = int(
                    churn_prob >= CHURN_THRESHOLD
                )

                actual_churn = int(customer["Churn"])

                # Customer information
                st.subheader("Customer Information")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Customer ID",
                    str(customer["Customer ID"])
                )

                col2.metric(
                    "Snapshot",
                    str(customer["Snapshot"])
                )

                col3.metric(
                    "Recency",
                    f"{customer['Recency']:.0f} days"
                )

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Frequency",
                    f"{customer['Frequency']:.0f}"
                )

                col2.metric(
                    "Monetary",
                    f"£{customer['Monetary']:,.2f}"
                )

                col3.metric(
                    "Active Months",
                    f"{customer['ActiveMonths']:.0f}"
                )

                col4.metric(
                    "Average Order Value",
                    f"£{customer['AverageOrderValue']:,.2f}"
                )

                st.caption(
                    "ActiveMonths and AverageOrderValue are displayed "
                    "for reference. The selected RFM model does not "
                    "use them for prediction."
                )

                # Prediction probabilities
                st.subheader("Prediction Probabilities")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Non-churn probability (Class 0)",
                    f"{non_churn_prob:.2%}"
                )

                col2.metric(
                    "Churn probability (Class 1)",
                    f"{churn_prob:.2%}"
                )

                # Predicted and actual outcomes
                st.subheader("Prediction Verification")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Predicted outcome",
                    "Churn" if predicted_churn == 1
                    else "Non-churn"
                )

                col2.metric(
                    "Actual outcome",
                    "Churn" if actual_churn == 1
                    else "Non-churn"
                )

                # Compare prediction with actual outcome
                if predicted_churn == actual_churn:

                    st.success(
                        "Correct prediction! The model's prediction "
                        "matches the actual churn outcome."
                    )

                else:

                    st.error(
                        "Incorrect prediction! The model's prediction "
                        "does not match the actual churn outcome."
                    )

                st.caption(
                    "The actual Churn label is used only for verification "
                    "after the model makes its prediction."
                )

    except Exception as error:

        st.error("Could not process the test customer.")
        st.exception(error)

else:

    st.info(
        "The test customer verification feature is not available yet. "
        "Please add test_data.csv to the same folder as app.py."
    )


# -----------------------------
# 7. Footer
# -----------------------------

st.divider()

st.caption(
    "Academic project demonstration. Predictions support analysis "
    "and should not be treated as certainty about future customer behavior."
)
