import streamlit as st
import pandas as pd
import joblib
import csv
import io
from pathlib import Path

import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

st.set_page_config(
    page_title="Fraud Detector",
    page_icon="💳",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_artifact():
    # Only load the trusted model shipped with this repository.
    return joblib.load(Path(__file__).resolve().parent / 'fraud_detector.pkl')


artifact = load_artifact()

model = artifact['model']
scaler = artifact['scaler']
threshold = artifact['threshold']
features = artifact['features']
scaled_features = artifact['scaled_features']

st.title("Credit Card Fraud Detection")
st.write("Upload transaction data to identify potentially fraudulent transactions.")
st.caption("Portfolio demonstration. Use synthetic or approved anonymised data only; do not upload personal or payment-card details.")

with st.expander("CSV format and demonstration data"):
    st.write("Required columns: Time, V1–V28, Amount. Supply unscaled numeric features. Optional Class labels must be 0 or 1.")
    st.write("The example is entirely synthetic and has no ground-truth labels. Use it to try the interface, not to evaluate accuracy.")
    st.download_button(
        "Download demonstration CSV",
        (Path(__file__).resolve().parent / 'data' / 'demo_transactions.csv').read_bytes(),
        file_name="demo_transactions.csv",
        mime="text/csv"
    )

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:

    try:
        raw_csv = uploaded_file.getvalue().decode('utf-8-sig')
        rows = csv.reader(io.StringIO(raw_csv), strict=True)
        header = next(rows, [])
        if len(header) != len(set(header)):
            st.error("CSV column names must be unique.")
            st.stop()
        if any(row and len(row) != len(header) for row in rows):
            st.error("Each CSV row must have the same number of fields as the header.")
            st.stop()
        df = pd.read_csv(io.StringIO(raw_csv), on_bad_lines='error')
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, csv.Error):
        st.error("Please upload a non-empty, valid UTF-8 CSV file.")
        st.stop()

    missing = [col for col in features if col not in df.columns]

    if missing:
        st.error(f"Missing required columns: {missing}")

    elif df.empty:
        st.warning("The uploaded file contains no transactions.")

    else:

        # Preprocessing
        try:
            x = df[features].apply(pd.to_numeric, errors='raise').astype(float)
        except (ValueError, TypeError, OverflowError):
            st.error("All required features must contain numeric values.")
            st.stop()

        if not np.isfinite(x.to_numpy()).all():
            st.error("Required features cannot contain missing or infinite values.")
            st.stop()

        if 'Class' in df.columns:
            labels = pd.to_numeric(df['Class'], errors='coerce')
            if not labels.isin([0, 1]).all():
                st.error("Optional Class labels must contain only 0 (legitimate) or 1 (fraud), with no missing values.")
                st.stop()
            df['Class'] = labels.astype(int)

        x[scaled_features] = scaler.transform(x[scaled_features])

        # Generate predictions
        probabilities = model.predict_proba(x)[:, 1]
        predictions = (probabilities >= threshold).astype(int)

        df['Fraud Probability'] = probabilities

        df['Prediction'] = pd.Series(predictions).map({
            0: 'Legitimate',
            1: 'Potential Fraud'
        })

        # Transaction overview
        st.subheader("Transaction Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Transactions", len(df))

        col2.metric(
            "Flagged Transactions",
            int(predictions.sum())
        )

        col3.metric(
            "Flagged Rate",
            f"{predictions.mean():.2%}"
        )

        # Model performance
        if 'Class' in df.columns:

            st.divider()
            st.subheader("Model Performance")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Precision",
                f"{precision_score(df['Class'], predictions, zero_division=0):.2%}"
            )

            c2.metric(
                "Recall",
                f"{recall_score(df['Class'], predictions, zero_division=0):.2%}"
            )

            c3.metric(
                "F1-score",
                f"{f1_score(df['Class'], predictions, zero_division=0):.4f}"
            )

            st.caption("Performance metrics are based on the uploaded dataset.")

            # Confusion matrix
            st.subheader("Confusion Matrix")

            cm = confusion_matrix(
                df['Class'], predictions, labels=[0, 1]
            )

            st.table(pd.DataFrame(
                cm,
                index=['Actual Legitimate', 'Actual Fraud'],
                columns=['Predicted Legitimate', 'Predicted Fraud']
            ))

        # Risk distribution
        st.divider()
        st.subheader("Fraud Risk Distribution")

        risk_bins = pd.cut(
            probabilities,
            bins=[0, 0.2, 0.4, 0.6, 0.8, 1],
            labels=[
                '0-20%', '20-40%', '40-60%',
                '60-80%', '80-100%'
            ],
            include_lowest=True
        )

        risk_counts = pd.Series(risk_bins).value_counts().sort_index()

        st.bar_chart(risk_counts)

        # Flagged transactions
        st.divider()
        st.subheader("Flagged Transactions")

        flagged = df[df['Prediction'] == 'Potential Fraud']

        if flagged.empty:
            st.success("No potentially fraudulent transactions detected.")

        else:
            st.warning(f"{len(flagged)} transactions flagged for review.")

            st.dataframe(
                flagged.sort_values(
                    'Fraud Probability',
                    ascending=False
                )
            )

        # Complete transaction results
        st.subheader("All Transaction Results")

        st.dataframe(df)

        # Download results
        st.download_button(
            "Download Results",
            df.to_csv(index=False),
            file_name="fraud_predictions.csv",
            mime="text/csv"
        )
