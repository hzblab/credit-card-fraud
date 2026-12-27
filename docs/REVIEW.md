# Review and validation

Reviewed on 27 December 2026. Scope: the existing `app.py`, the 29-cell completed notebook, the supplied trained artifact and the local Python environment. No retraining was performed, and the notebook and artifact were not modified.

## Necessary changes

| Finding | Resolution |
| --- | --- |
| Artifact embeds scikit-learn 1.6.1; original `.venv` contains scikit-learn 1.10.0 on Python 3.14.3 | Pin scikit-learn 1.6.1 and validate in a separate Python 3.11.15 `.venv-deploy`. Preserve the original environment. |
| Relative artifact path depends on launch directory | Resolve paths relative to `app.py`. |
| The artifact is deserialised on every Streamlit rerun | Cache the trusted local artifact with `st.cache_resource`. |
| Empty, malformed, non-UTF-8 or duplicate-header CSVs can fail or be interpreted unexpectedly | Validate CSV headers and record widths, handle parse errors and stop with a clear message. |
| Non-numeric, missing or infinite model inputs crash preprocessing or inference | Validate the required features before scaling. |
| Invalid optional `Class` labels crash or misrepresent evaluation | Require complete binary 0/1 labels when the column exists. |
| No included shareable example | Add 20 entirely synthetic unlabelled rows, document generation and provide an app download. |
| No deployment documentation or dependency specification | Add README, inference and optional notebook dependencies, ignore rules, cloud settings, publishing instructions and CI. |

The existing dashboard sections remain in place. The only interface additions are input guidance, error messages and the synthetic-data download. Scaling columns, feature order, `predict_proba`, threshold comparison, model parameters and metrics are preserved. The upload limit is explicitly set to 10 MB for the public demonstration. Uploaded CSVs and prediction downloads are not written to disk by the app.

## Evidence

- **12 unittest/AppTest checks passed** on Windows with Python **3.11.15** and the packages in `requirements.txt`.
- The original model loads with `InconsistentVersionWarning` promoted to an error, and no version mismatch occurs.
- Artifact schema agrees with model and scaler feature names; classifier class ordering is `[0, 1]`; the threshold matches the notebook.
- Demo dashboard probabilities agree exactly with direct saved-model inference (`rtol=0`, `atol=0`). Decision labels use the same saved threshold.
- AppTest exercises startup, uploads with and without labels, column reordering, empty and header-only CSVs, invalid encoding/quoting, duplicate headers, wrong row widths, missing columns, non-numeric/missing/infinite feature values and invalid labels. Arbitrary labels in tests verify metric wiring only and are not project performance results.
- `uv pip check --python .venv-deploy/Scripts/python.exe` reports all **40 installed packages compatible**.
- The real Streamlit server starts at `http://localhost:8501`. Both `/` and `/_stcore/health` return **HTTP 200**; the health response is `ok`.
- A GitHub Actions workflow is included to run dependency checks and tests on Ubuntu/Python 3.11 after publication. That remote workflow has not yet run.

Streamlit AppTest emits bare-mode context warnings; Streamlit's internal Altair usage emits a deprecation warning with Altair 5.5.0. These do not fail the tests or affect the verified predictions. No scikit-learn version warning is suppressed.

AppTest supplies uploads through an in-memory mock because its uploader has no public interaction driver. These tests execute the dashboard script and inspect its tables and metrics. A manual browser upload/download and the eventual cloud deployment remain separate checks; no browser visual inspection or cloud success is claimed.

## Preserved artifact identity

SHA-256 of `fraud_detector.pkl` before and after preparation:

```text
2aabd6f4213a62421860cddd88272f57a55ece802776ad28ff172f7630eab582
```

The unchanged notebook's SHA-256 at the end of review:

```text
995a0d982863dbcbb2a3ee439da362046f0237835375af03de813e191c062024
```

## Research and reproducibility limits

The README's performance table is copied from saved notebook outputs, not a new evaluation. The full training dataset is absent locally. The original complete Colab environment, Python version and immutable dataset revision/hash are not available, so exact historical retraining reproducibility cannot be claimed. Only scikit-learn 1.6.1 is directly recovered from the estimator's metadata; other dependency versions were selected for deployment compatibility.

The optional notebook dependencies are separate from deployment requirements. The full notebook has not been rerun in this environment. Its Colab download cells require Colab and should be skipped locally. Its SHAP background sampling warning is documented rather than changing the completed analysis.

Model comparison examines test performance for several alternatives. Validation-only threshold selection is correct, but a fresh final holdout would strengthen subsequent selection claims. The random split does not measure temporal drift. The notebook's 950 legitimate / 50 fraud export is a deliberately enriched sample and should not be represented as the original class distribution. No extracted real-record CSV is included here.

The inference dependency pins are validated together; they are not a full historical training lock. Future retraining should record all transitive dependencies, dataset identity and a reference prediction set. Pickle/joblib remains a trusted-artifact format; do not replace the committed artifact with an untrusted download.

The GitHub repository is [hzblab/credit-card-fraud](https://github.com/hzblab/credit-card-fraud). No live app URL exists yet, and the owner has not selected a code licence. Follow `DEPLOYMENT.md` to deploy and check the live service.
