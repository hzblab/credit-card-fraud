# Publish to GitHub and Streamlit Community Cloud

The project's public repository is [hzblab/credit-card-fraud](https://github.com/hzblab/credit-card-fraud). For deployment, use that repository, branch `main`, entry point `app.py` and Python **3.11**. The initial-publication instructions below are retained for reference and for publishing a separate copy.

## 1. Review the local project

Run the installation and tests in the README. Confirm that only the synthetic demo CSV is included, and inspect the notebook before publishing its outputs. Keep `fraud_detector.pkl` in the repository: it is required at startup. Choose a code licence yourself; do not apply that licence to third-party data by implication.

## 2. Create the GitHub repository

Sign in to GitHub and [create a new repository](https://github.com/new), for example `credit-card-fraud`. Choose public visibility for a public portfolio. Leave README, .gitignore and licence initialisation unchecked because the local files already exist.

In PowerShell:

```powershell
Set-Location C:\Users\alabi\Downloads\streamlit
git init -b main
git add .gitignore .github .streamlit/config.toml README.md requirements.txt requirements-notebook.txt app.py fraud_detector.pkl credit_card_fraud_detection.ipynb data docs tests
git diff --cached --stat
git status --short
git commit -m "Prepare fraud detection portfolio and deployment"
git remote add origin https://github.com/YOUR-USERNAME/credit-card-fraud.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your account. Complete GitHub's authentication when prompted. If this folder is already a Git repository, inspect `git status` and `git remote -v` first and reuse its branch/remote instead of reinitialising it. Never commit `.venv`, `.venv-deploy`, secrets or raw transaction data. If Git requests author identity, configure your own name and preferred GitHub email before committing.

## 3. Deploy

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) using GitHub and authorise access to this repository.
2. Create an app from the existing repository. Select your repository, branch `main` and main file path `app.py`.
3. Open **Advanced settings** and select **Python 3.11**. No secrets are required. Save and deploy.
4. Watch the build logs. Community Cloud installs the root `requirements.txt`; `requirements-notebook.txt` is for local analysis only.
5. Open the live app, download and upload the demonstration CSV, check the transaction count and results download, and confirm there is no performance section without `Class` labels.
6. Put the actual app URL in the GitHub repository's About/Website field and README. Add a screenshot from the deployed application if desired.

Official references: [deployment settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), [dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) and [GitHub's existing-project guide](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github).

## Troubleshooting and updates

- **InconsistentVersionWarning:** ensure the deployed requirements install scikit-learn **1.6.1**. Do not silence the warning or resave under a different version to disguise the mismatch.
- **No compatible wheel / dependency installation fails:** confirm Python **3.11** in Advanced settings and inspect build logs. Python 3.14 is unsuitable for these older binary pins.
- **Model file missing:** check that `fraud_detector.pkl` was committed at the repository root. Paths are resolved relative to `app.py`.
- **Upload rejected:** use finite numeric raw features, UTF-8 CSV, unique headers and valid optional binary labels. Keep the upload below 10 MB.
- **Need to update dependencies:** change pins in a branch, test loading the existing model and dashboard, and inspect the diff before merging. Changes pushed to the deployed branch trigger updates. Scikit-learn upgrades require a deliberate retraining and evaluation plan.

Cloud deployment itself must still be verified in the live service; a local test does not prove that a remote build or browser session succeeded.
