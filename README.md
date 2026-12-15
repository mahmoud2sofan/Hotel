# HotelSense

HotelSense predicts whether a hotel booking will be canceled, including no-shows. The Flask app lets you explore two hotels, train or load five classifiers, compare results and edit a sample booking. Both notebooks include the outputs from the study.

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

For Docker, run `docker build -t hotelsense .` and then `docker run --rm -p 7860:7860 hotelsense`. Open [port 7860](http://127.0.0.1:7860/). Gunicorn uses one worker so all threads can see the same demonstration models. Allow memory for the full forest and any extra models trained in the app.

## Try a booking

1. On **Home**, use the arrows to browse the 35,763 test bookings. **Dataset** shows the complete study or either hotel.
2. In **Training**, load a saved pipeline or fit a new copy on the training rows for the chosen hotels. The button performs one fit with the selected settings. Each combination stays in shared server memory until replaced or restarted. Saved files stay unchanged.
3. Open **Prediction** from the training result. Edit the lead time or guest counts and run the classifier. SVM reports a signed decision score. The other models report cancellation probabilities. A score can be wrong.
4. Use **Evaluation** to compare the original study results, confusion matrices and ROC curves. **Feature importance** explains the selected forest. Refitting in the app leaves these results unchanged.

Run the tests from the project root with `python -m unittest discover -s tests -v`. They check the application pages, form validation, model loading, a resort-only training run and saved predictions from all five models.

## Reproduce the study

Stop the app and keep a copy of any run you want to retain. From the activated environment in the repository root, run the following commands.

```sh
python -m pip install -r requirements-study.txt
python -m jupyterlab
```

1. Open [01_Preparation.ipynb](01_Preparation.ipynb). Restart the kernel and run all cells. It reads the original CSV, checks eligibility, writes the cleaned data and the two split files, and produces training-set plots. See [cleaning decisions](Cleaning_decisions.md).
2. Run [02_Models.ipynb](02_Models.ipynb) the same way. It reads those split files directly, compares two feature sets, fits five baselines and tests 43 parameter combinations over five shared folds. Allow time for hundreds of fits. The notebook replaces the model files, figures and result tables. It also writes an extra copy of the winner as `models/best_model.joblib`. The repository keeps that same pipeline under its classifier name.
3. Save the notebooks, then restart the app. Timing and small floating-point differences can vary by machine.

Use only trusted joblib files. To run the selected pipeline directly, use the following Python code from the repository root.

```python
import joblib
import pandas as pd

forest = joblib.load("models/Random_Forest.joblib")
booking = pd.read_csv("results/example_booking.csv")
print(forest.predict(booking)[0])
```

## Study results

The source file has 119,390 rows and 32 columns. We excluded 180 bookings with confirmed zero guests and retained repeated profiles. Of the 119,210 eligible bookings, 44,199 were canceled (37.08%). Class 1 includes no-shows. We kept the labels unchanged.

The stratified split used seed 42, with 83,447 training rows and 35,763 test rows. Each training fold learned its own imputation and one-hot encoding. Gaussian NB and linear SVM also standardized numerical inputs. Guest and night totals replaced two component counts, leaving 19 predictors. The selection rule favored cancellation F1 among models within one percentage point of the best mean validation accuracy.

| Classifier | 5-fold accuracy | 5-fold F1 | Test accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 84.56% | 0.7772 | 84.80% | 0.8365 | 0.7333 | 0.7815 | 0.9252 |
| XGBoost | 83.83% | 0.7680 | 84.14% | 0.8270 | 0.7237 | 0.7719 | 0.9229 |
| Decision Tree | 81.02% | 0.7476 | 81.58% | 0.7459 | 0.7630 | 0.7544 | 0.8078 |
| Linear SVM | 77.81% | 0.6617 | 77.65% | 0.7582 | 0.5833 | 0.6593 | 0.8416 |
| Gaussian NB | 72.06% | 0.6051 | 71.77% | 0.6299 | 0.5785 | 0.6031 | 0.7631 |

The selected forest caught 9,723 cancellations and raised 1,900 false alarms. Decision Tree caught 394 more cancellations and raised 1,546 more false alarms. See [fold summaries and test scores](results/comparison.csv), [best parameters](results/best_parameters.json), [confusion counts](results/confusion_counts.csv) and [plots](figures/).

**Limits.** The data cover two Portuguese hotels in 2015–2017. A total of 11,062 test rows match full source rows in training. Earlier experiments used some of the same records. Booking details may also reflect later edits. Results describe this historical split. A future booking-time sample would be needed to measure performance on new reservations.

## Sources and credits

- N. Antonio, A. de Almeida and L. Nunes, [Hotel booking demand datasets](https://doi.org/10.1016/j.dib.2018.11.126), Data in Brief 22 (2019), 41–49. The study uses the [combined CSV](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand).
- The interface adapts the layout of RoomSense. [IBM Plex license](static/FONT-LICENSE.txt).
- [Unsplash license](https://unsplash.com/license) for the [city room](https://images.unsplash.com/photo-1566665797739-1674de7a421a), [resort room](https://images.unsplash.com/photo-1611892440504-42a792e24d32), [city hotel](https://images.unsplash.com/photo-1568084680786-a84f91d1153c) and [resort](https://images.unsplash.com/photo-1561501900-3701fa6a0864).
