# Credit Card Fraud Detection

[Live app](https://credit-card-fraud-3za2ycgnvmv9cgwdxh2g5q.streamlit.app/)

A fraud detection project built with Python, scikit-learn and Streamlit. It compares models on imbalanced data and flags possible fraud through a CSV dashboard.

## Data

The [ULB credit card dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) has 284,807 transactions, including 492 fraud cases. The notebook loads it from a [Hugging Face mirror](https://huggingface.co/datasets/jyunyilin/credit-card-fraud-detection).

`V1`–`V28` are anonymised PCA features. Other columns are `Time`, `Amount` and `Class` (0 = legitimate, 1 = fraud). The full dataset is not included; check its terms before reuse.

## Approach

- Stratified train/validation/test split: 64% / 16% / 20%, with seed 42.
- Scale `Time` and `Amount` using training data only.
- Compare Logistic Regression and Gaussian Naive Bayes, with and without SMOTE. SMOTE uses training data only.
- Tune the threshold on validation F1. Use SHAP to explain the model in the notebook.

The app uses Logistic Regression without SMOTE, the saved scaler and a threshold of **0.052072**.

## Results

Test results from the [completed notebook](credit_card_fraud_detection.ipynb), rounded to four decimal places.

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9991 | 0.8243 | 0.6224 | 0.7093 |
| Gaussian Naive Bayes | 0.9762 | 0.0582 | 0.8469 | 0.1089 |
| Logistic Regression + SMOTE | 0.9743 | 0.0576 | 0.9082 | 0.1083 |
| Gaussian Naive Bayes + SMOTE | 0.9735 | 0.0543 | 0.8776 | 0.1023 |
| Logistic Regression, tuned threshold | 0.9989 | 0.6583 | 0.8061 | 0.7248 |

Threshold tuning improved recall and F1, with lower precision. SMOTE caught more fraud but raised false alarms.

Models were compared on the same test set. A fresh holdout and time-based testing would strengthen the evaluation. Live performance is not established.

## Run locally

Use **Python 3.11** and **scikit-learn 1.6.1**, matching the saved model.

```powershell
git clone https://github.com/hzblab/credit-card-fraud.git
cd credit-card-fraud
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS/Linux, use `python3.11 -m venv .venv` and `.venv/bin/python`. Open `http://localhost:8501`.

## Use the app

Upload a UTF-8 CSV with `Time`, `V1`–`V28` and `Amount`. Values must be unscaled, numeric and finite. Use unique headers. Limit: **10 MB**.

Optional `Class` labels must be 0 or 1. With labels, the app shows precision, recall, F1 and a confusion matrix. Download predictions using **Download Results**.

Try [demo_transactions.csv](data/demo_transactions.csv): 20 synthetic rows without labels. Use it to try the app, not measure accuracy. Upload only synthetic or approved anonymised data.

## Notebook and tests

Install `requirements-notebook.txt` for the notebook. Skip Colab download calls locally. Retraining overwrites the model; use a separate copy. The original training environment was not fully recorded, so exact historical results are not guaranteed.

Run the 12 application checks:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests cover model loading, predictions, metrics and CSV validation. Only load trusted model files.

## Deployment

Hosted on Streamlit Community Cloud. To redeploy, use branch `main`, file `app.py` and Python **3.11**. No secrets or training job needed.

Portfolio demo only. Flags need review; scores are not verified as calibrated fraud probabilities.
