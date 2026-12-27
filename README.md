# Credit Card Fraud Detection

A Python machine learning project investigating fraud detection under severe class imbalance, with a Streamlit dashboard for batch inference. The notebook compares Logistic Regression and Gaussian Naive Bayes, experiments with SMOTE, selects a decision threshold using validation F1, and explains the selected linear model with SHAP.

The dashboard uses the saved Logistic Regression model, its fitted scaler and its optimised threshold. It provides transaction summaries, risk distributions, flagged transactions, downloadable predictions and evaluation metrics when ground-truth labels are supplied. SHAP analysis is available in the notebook.

## Objective

Identify potentially fraudulent transactions while making the trade-off between missed fraud and false alarms explicit. Accuracy alone is misleading when fraud is rare; precision, recall, F1 and precision–recall curves are used to compare approaches.

## Dataset and responsible use

The completed notebook loads `hf://datasets/jyunyilin/credit-card-fraud-detection/creditcard.csv` from a [Hugging Face mirror](https://huggingface.co/datasets/jyunyilin/credit-card-fraud-detection) of the [ULB Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

Recorded notebook counts: **284,807 transactions**, including **492 fraud cases** and **284,315 legitimate cases** (approximately 0.173% fraud). The dataset describes European card transactions over two days in September 2013. `V1`–`V28` are anonymised PCA features; `Time` and `Amount` retain their original meanings. `Class` is the target: `0` legitimate, `1` fraud.

The full dataset and extracted real transaction CSVs are excluded from this repository. Obtain the dataset from its source and review the applicable licence and attribution terms before reuse; a mirror's metadata alone does not establish upstream redistribution rights. The notebook retains existing dataset summaries and plots.

[`data/demo_transactions.csv`](data/demo_transactions.csv) contains 20 entirely synthetic feature rows generated with seed 42, with no customer information and no copied dataset records. It has no ground-truth labels and is intended only for exercising the interface. Its scores, flagged rate and feature distribution do not demonstrate real-world model quality. See [data documentation](data/README.md).

Use only synthetic or approved anonymised inputs in the public app. The application processes uploaded data in memory and does not intentionally write uploads to disk. Downloaded results include uploaded columns. This is a portfolio demonstration, not a payment authorisation system; predictions require human review. Scores have not been established as calibrated real-world fraud probabilities.

## Methodology

1. Split data using stratified sampling and `random_state=42`: 80% development / 20% test, then 80% / 20% of development for training / validation (approximately 64% / 16% / 20% overall).
2. Fit `StandardScaler` on training `Time` and `Amount` only; transform validation and test with the same scaler. Preserve all 30 feature columns in training order.
3. Train Logistic Regression (`max_iter=1000`, `random_state=42`) and Gaussian Naive Bayes baselines.
4. Apply SMOTE (`random_state=42`) to training data only, then train both models again. Recorded training counts change from 181,961 legitimate / 315 fraud to 181,961 / 181,961.
5. Select the original, non-SMOTE Logistic Regression model and optimise its threshold on validation predictions by maximising F1. Recorded threshold: **0.052072046776210815**; validation F1: **0.7581699345905762**.
6. Evaluate the selected threshold on test data. Use `shap.LinearExplainer` for the selected model, with 500 sampled training background rows and the first 1,000 test rows. The recorded SHAP warning indicates the background was internally subsampled to 100 rows.
7. Export the fitted model, scaler, threshold, feature order and scaled-column names together in `fraud_detector.pkl`.

SMOTE is an experimental comparison; it is **not** part of deployed inference. The dashboard uses raw feature values, applies the saved scaler once and predicts fraud when `predict_proba(X)[:, 1] >= threshold`.

## Recorded evaluation results

These values are transcribed from the **existing outputs** in [`credit_card_fraud_detection.ipynb`](credit_card_fraud_detection.ipynb), specifically the final comparison table (original cell index 21, zero-based). They were not recomputed during deployment preparation. All entries below are rounded to four decimal places, as in that table; accuracy, precision and recall are proportions.

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9991 | 0.8243 | 0.6224 | 0.7093 |
| Gaussian Naive Bayes | 0.9762 | 0.0582 | 0.8469 | 0.1089 |
| Logistic Regression + SMOTE | 0.9743 | 0.0576 | 0.9082 | 0.1083 |
| Gaussian Naive Bayes + SMOTE | 0.9735 | 0.0543 | 0.8776 | 0.1023 |
| Logistic Regression, optimised threshold | 0.9989 | 0.6583 | 0.8061 | 0.7248 |

The optimised threshold increases recorded recall from 0.6224 to 0.8061 while reducing precision from 0.8243 to 0.6583. SMOTE increases recall but produces substantially more false positives in these experiments.

Threshold selection uses validation data, and scaling and SMOTE use training data only. However, multiple candidate models are compared on the test set, so a fresh untouched holdout or nested evaluation would strengthen any future model-selection claims. The split is random rather than temporal, and the historical anonymised dataset does not establish performance on live transactions. No confidence intervals or independently reproduced test results are claimed. Dashboard metrics describe only the uploaded labelled CSV; the notebook's later 950/50 test sample deliberately changes class prevalence and is not representative of the original dataset.

## Repository

```text
app.py                              Streamlit entry point
fraud_detector.pkl                  Original trusted trained artifact
credit_card_fraud_detection.ipynb    Original analysis, outputs and export code
requirements.txt                    Pinned inference dependencies
requirements-notebook.txt           Additional analysis dependencies
.streamlit/config.toml              Headless server, upload limit and telemetry setting
data/demo_transactions.csv          Synthetic, unlabelled interface demonstration
data/README.md                      Data provenance and CSV schema
tests/test_app.py                   Model and dashboard regression checks
docs/REVIEW.md                      Review findings and validation evidence
docs/DEPLOYMENT.md                  GitHub and Streamlit Community Cloud guide
```

## Installation and local use

Use **Python 3.11**. The artifact embeds **scikit-learn 1.6.1**; its version must match inference. The original folder's `.venv` uses Python 3.14 and scikit-learn 1.10.0 and should not be used for this artifact. [scikit-learn does not support loading persisted models across versions](https://scikit-learn.org/stable/model_persistence.html).

From PowerShell in the project directory:

```powershell
py -3.11 -m venv .venv-deploy
.\.venv-deploy\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-deploy\Scripts\python.exe -m streamlit run app.py
```

If Python 3.11 is unavailable through `py`, install it first, or use `uv venv --python 3.11 .venv-deploy` with [uv](https://docs.astral.sh/uv/). On macOS/Linux use `python3.11 -m venv .venv-deploy` and `.venv-deploy/bin/python` for the commands above. Open `http://localhost:8501`, download the demonstration CSV from the app, then upload it.

CSV inputs must contain `Time`, `V1` through `V28`, and `Amount`, with finite numeric values and unique column names. Supply **unscaled** inputs in the original feature space. Column order in the CSV may vary; the app restores training order. Optional `Class` must contain only `0` and `1`, with no missing labels. Do not add invented labels to the demonstration data. Upload limit: 10 MB. Export predictions with **Download Results**.

Run the regression checks:

```powershell
.\.venv-deploy\Scripts\python.exe -m unittest discover -s tests -v
```

Only load the trusted model supplied with the project: joblib/pickle files can execute code. The app accepts CSV uploads, never uploaded model files.

## Notebook reproduction

```powershell
.\.venv-deploy\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv-deploy\Scripts\python.exe -m jupyterlab
```

Run the notebook from top to bottom. Its final `google.colab.files` download steps are Colab-specific: skip those download calls locally; the preceding `joblib.dump` and `to_csv` already save files. The notebook's code and outputs have been preserved.

The original complete Colab environment and a dataset revision/hash were not saved. Only the scikit-learn version can be recovered from the artifact. The other package pins define a compatible deployment environment rather than reconstructing the entire historical training environment. The optional notebook dependency set is provided for reruns; exact historical metrics are not guaranteed and the notebook has not been retrained as part of packaging. Before a future retrain, record the dataset revision, Python version and full dependency lock, and keep an untouched final evaluation set. A rerun exports over the model file, so work on a branch or back it up first.

## Publishing and deployment

Follow [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) to publish to GitHub and deploy on Streamlit Community Cloud. Use repository-root `app.py`, `requirements.txt` and Python **3.11** in the deployment's **Advanced settings**. The app requires no credentials, runtime dataset download, SHAP installation or training job.

Review [`docs/REVIEW.md`](docs/REVIEW.md) for necessary fixes and validation limits. Add your live app URL and an actual dashboard screenshot after deployment. Choose a code licence before adding a `LICENSE` file; no licence or dataset redistribution permission is assumed here.
