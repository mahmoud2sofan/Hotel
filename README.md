# HotelSense

We compare five machine learning models to predict hotel booking cancellations before arrival.

[Try the website](https://hotelsense.onrender.com)

## Run locally

From the project root:

```bash
pip install -r requirements.txt
python app.py
```

## Rebuild the study

Use Python 3.12 and the versions in requirements.txt. Install the notebook tools:

```bash
pip install nbconvert ipykernel
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=2400 01_Preparation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=2400 02_Models.ipynb
```

The first notebook creates the cleaned data and plots. The second trains the five models and saves the test results and fitted pipelines. The web_export.py helper builds models/study.json for Flask.

Run `python scripts/verify_site.py` to check the study and website locally. The GitHub Actions workflow can rebuild and verify these artifacts before committing them. The test split has been used in earlier experiments, so it is not a new independent test.
