# HotelSense

HotelSense predicts whether a hotel booking will be canceled, including no-shows. The Flask app lets you explore two hotels, train or load five classifiers, compare results and edit a sample booking. Both notebooks include the outputs from the study.

**[Earlier public demo](https://hotelsense-ml.pointybrook5.chatgpt.site)** · Run locally for V10.

**Machine Learning 10672311 · An-Najah National University**

## Run the app

Use Python 3.12. On Linux or macOS, run these commands.

```sh
git clone https://github.com/mahmoud2sofan/Hotel.git
cd Hotel
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

On Windows, use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell for the environment steps. Open [HotelSense on your computer](http://127.0.0.1:5000/). Stop the app with Ctrl+C. The checked-in pipelines are ready to use. The tested environment is Linux x86-64.

## Try a booking

Open Prediction to edit a reservation. Check the recorded arrival week when changing dates. Agent and company IDs are categorical strings, with 0 for missing IDs. Training creates temporary models in memory. Evaluation always shows the saved study.

## Reproduce V10

Install JupyterLab with `python -m pip install jupyterlab` in the same environment. Start `jupyter lab` from the repository root and run both notebooks in order.

1. [Preparation](01_Preparation.ipynb) reads the original CSV in `data/` and generates cleaned data, audit tables and plots under the ignored `outputs/` directory.
2. [Models](02_Models.ipynb) creates the train and test CSVs, runs five-fold validation and tuning, and saves five fitted pipelines. It packages the dashboard metrics and charts in `models/study.json`. Restart Flask after regenerating the files.

## Study results

Of 119,390 rows, 182 failed guest-count or daily-rate checks. Removing 34,999 repeated rows after feature selection (including the label) left 84,209 rows with 23,443 cancellations and no-shows (27.84%). The stratified split with seed 42 produced 58,946 training and 25,263 test rows.

Each fold learns imputation and one-hot encoding on its training rows. Only the linear SVM scales numeric inputs. The 26 predictors include ADR, deposit type, arrival week, agent and company. The ranking averages validation accuracy and cancellation F1.

| Classifier | CV accuracy | CV F1 | CV average | Test accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.7744 | 0.6638 | 0.7191 | 0.7765 | 0.5699 | 0.8038 | 0.6669 | 0.8683 |
| XGBoost | 0.8029 | 0.6128 | 0.7078 | 0.8068 | 0.6847 | 0.5672 | 0.6204 | 0.8747 |
| Decision Tree | 0.7764 | 0.6004 | 0.6884 | 0.7795 | 0.5950 | 0.6514 | 0.6219 | 0.8404 |
| SVM | 0.7127 | 0.5981 | 0.6554 | 0.7166 | 0.4942 | 0.7670 | 0.6011 | 0.8048 |
| Naive Bayes | 0.6008 | 0.5305 | 0.5657 | 0.6037 | 0.3959 | 0.8055 | 0.5309 | 0.7320 |

Random Forest led on the validation average. It detected 5,653 of 7,033 test cancellations and raised 4,266 false alarms. XGBoost achieved higher test accuracy and missed 3,044 cancellations.

**Limits.** These snapshots cover two Portuguese hotels in 2015–2017. Some fields may have changed after booking. Without booking IDs, removing repeats may discard genuine reservations. There are 409 groups with identical inputs and conflicting labels. Earlier experiments used this split, so future performance remains unverified.

## Sources and credits

- N. Antonio, A. de Almeida and L. Nunes, [Hotel booking demand datasets](https://doi.org/10.1016/j.dib.2018.11.126), Data in Brief 22 (2019), 41–49. The study uses the [combined CSV](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand).
- The interface adapts the layout of RoomSense. [IBM Plex license](static/FONT-LICENSE.txt).
- [Unsplash license](https://unsplash.com/license) for the [city room](https://images.unsplash.com/photo-1566665797739-1674de7a421a), [resort room](https://images.unsplash.com/photo-1611892440504-42a792e24d32), [city hotel](https://images.unsplash.com/photo-1568084680786-a84f91d1153c) and [resort](https://images.unsplash.com/photo-1561501900-3701fa6a0864).
