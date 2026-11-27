# Rain Prediction in Australia: Comparison of Five Classification Models

## a. Problem Statement

Given a day's weather measurements (temperature, humidity, pressure, wind, cloud cover and so on), predict whether it will rain **tomorrow**. This project builds and compares **five classification models** on the same dataset (Logistic Regression, Decision Tree, k-Nearest Neighbours, Gaussian Naive Bayes and Random Forest) using **six evaluation metrics** (Accuracy, AUC, Precision, Recall, F1 and MCC), and decides which model suits the problem best.

Because rainy days are much rarer than dry days, the project also looks at how class imbalance affects which metrics can be trusted.

---

## b. Dataset Description

| Item | Details |
|---|---|
| **Source** | Kaggle: *Rain in Australia* (`jsphyg/weather-dataset-rattle-package`), about 10 years of daily observations from Australian weather stations |
| **Why selected** | Meets all assignment criteria (22 features, 145,460 rows); has genuine missing values (up to 48% in some columns); has a naturally imbalanced target; mixes numeric and categorical features; and is a practical, easy-to-explain problem |
| **Size** | 145,460 rows x 23 columns (22 features + 1 target) |
| **Target variable** | `RainTomorrow`: Yes (1) / No (0), binary classification |
| **Numerical features (16)** | MinTemp, MaxTemp, Rainfall, Evaporation, Sunshine, WindGustSpeed, WindSpeed9am, WindSpeed3pm, Humidity9am, Humidity3pm, Pressure9am, Pressure3pm, Cloud9am, Cloud3pm, Temp9am, Temp3pm |
| **Categorical features (6)** | Location, WindGustDir, WindDir9am, WindDir3pm, RainToday, Date (Date is converted to a numeric `Month` feature) |
| **Class distribution** | No: 110,316 (77.58%), Yes: 31,877 (22.42%), missing target: 3,267 rows (2.25%) |

**Class imbalance:** the target is imbalanced at about 3.5 : 1. A model that always predicts "No" would score about **77.6% accuracy**, so accuracy alone is misleading here. MCC, AUC and F1 are given more weight when comparing models.

### Missing values and duplicates

| Finding | Handling |
|---|---|
| Sunshine 48.0%, Evaporation 43.2%, Cloud3pm 40.8%, Cloud9am 38.4% missing | Kept and median-imputed (physically relevant to rain, and there are plenty of rows) |
| Pressure9am/3pm about 10%; wind direction and speed about 7%; other columns 1-3% | Numeric: median imputation. Categorical: most-frequent imputation |
| `RainTomorrow` missing in 3,267 rows | Rows dropped (a target should never be imputed) |
| Duplicate rows: 0 | Checked and removed if present (none found) |

### Preprocessing pipeline

1. Dropped rows with a missing target; converted `RainTomorrow` to 0/1.
2. Converted `Date` to `Month` (rain is seasonal) and dropped the raw date string.
3. Took a **stratified random sample of 30,000 rows** (seed 42) so kNN and Random Forest run quickly on the lab machine. The class ratio was preserved.
4. **80:20 stratified train-test split** with fixed seed 42: 24,000 training rows and 6,000 test rows. Class ratio is 77.58% / 22.42% in both sets.
5. Numeric features: median imputation + `StandardScaler`. Categorical features: most-frequent imputation + One-Hot Encoding. Result: **115 features**.
6. All imputers, scalers and encoders were **fitted on the training set only** (via a scikit-learn `ColumnTransformer`) and then applied to the test set, which prevents data leakage.

### Model configurations

| Model | Settings |
|---|---|
| Logistic Regression | `max_iter=1000`, `random_state=42` |
| Decision Tree | default parameters (unpruned), `random_state=42` |
| kNN | `n_neighbors=5` |
| Naive Bayes | `GaussianNB`, default parameters |
| Random Forest | `n_estimators=100`, `random_state=42`, `n_jobs=-1` |

---

## c. GitHub Repository Link

https://github.com/2026ct05004-bot/ML_Assignment2/

---

## d. Models Used

### Comparison table

Evaluated on the 6,000-row test set. Precision, Recall and F1 are for the positive class ("Rain").

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8420 | 0.8660 | 0.7151 | 0.4907 | **0.5820** | 0.5019 |
| Decision Tree | 0.7688 | 0.6808 | 0.4855 | 0.5212 | 0.5027 | 0.3527 |
| kNN | 0.8275 | 0.7982 | 0.6745 | 0.4454 | 0.5365 | 0.4501 |
| Naive Bayes | 0.6408 | 0.7173 | 0.3459 | **0.6758** | 0.4576 | 0.2577 |
| Random Forest (Ensemble) | **0.8468** | **0.8699** | **0.7572** | 0.4662 | 0.5771 | **0.5115** |

Bold = best value in that column.

### Graphical representation

![Model comparison](model_comparison.png)

### Overfitting check (train vs test accuracy)

| Model | Train accuracy | Test accuracy | Gap |
|---|---|---|---|
| Logistic Regression | 0.8478 | 0.8420 | 0.006 |
| Decision Tree | 1.0000 | 0.7688 | 0.231 |
| kNN | 0.8743 | 0.8275 | 0.047 |
| Naive Bayes | 0.6526 | 0.6408 | 0.012 |
| Random Forest (Ensemble) | 1.0000 | 0.8468 | 0.153 |

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| **Logistic Regression** | Second-best overall and the most stable model. AUC 0.866 and MCC 0.502 are only marginally behind Random Forest, and it has the best F1 (0.582). Train and test accuracy are almost identical (0.848 vs 0.842), so it generalises well. The weather features (humidity, pressure, cloud cover) relate to rain fairly smoothly, which suits a linear boundary. Weakness: recall is only 0.49, so it misses about half of the rainy days, partly because the default 0.5 probability cut-off favours the majority "No" class. |
| **Decision Tree** | Clear overfitting: 100% training accuracy but only 76.9% on test, a gap of 0.23. An unpruned tree memorises the training set, which gives the weakest AUC (0.681) and a low MCC (0.353). Its test accuracy is barely below the 77.6% "always say No" baseline. Recall (0.521) is among the better ones, but precision is poor (0.486), so many of its "rain" alerts are false. Limiting `max_depth` or pruning would likely help. |
| **kNN** | Mid-table: accuracy 0.828, AUC 0.798 and MCC 0.450. It overfits mildly (0.874 train vs 0.828 test) and has the lowest recall (0.445). After one-hot encoding there are 115 features, many of them sparse binary columns, which likely makes distances between points less informative (curse of dimensionality) and lets the majority class dominate each neighbourhood. It is also slower at prediction time, since it compares every test point with all training points. |
| **Naive Bayes** | Weakest overall: accuracy 0.641 and MCC 0.258. It has the highest recall (0.676) but by far the lowest precision (0.346), meaning it predicts "rain" too often and raises many false alarms. This is consistent with its assumptions being violated: it treats features as independent, but temperatures, pressures and humidities are strongly correlated, and the Gaussian assumption does not fit one-hot encoded columns. Train and test scores are both low (0.653 / 0.641), which points to underfitting from a wrong model assumption, not overfitting. It could still be useful if missing a rainy day is considered much worse than a false alarm. |
| **Random Forest (Ensemble)** | Best test performance: highest accuracy (0.847), AUC (0.870), precision (0.757) and MCC (0.512). Averaging 100 trees fixes the single tree's variance problem: both reach 100% training accuracy, but the forest scores 0.847 on test compared with the tree's 0.769. Some overfitting remains (train-test gap 0.15) and recall is still below 0.5 (0.466), so it is conservative about predicting rain. Its margin over Logistic Regression is small. |
| **Overall Winner for this dataset** | **Random Forest (Ensemble).** It ranks first on MCC (0.512) and AUC (0.870), the two metrics that are most reliable on imbalanced data, and also first on accuracy and precision. Logistic Regression is a very close second (MCC 0.502, AUC 0.866, best F1) and is simpler, faster and far less prone to overfitting, so it is a strong choice if interpretability matters. Because the gap between these two is only about 0.01 and comes from a single train-test split, the ranking between them should be confirmed with cross-validation. The Decision Tree and Naive Bayes are clearly weaker. |

### Key takeaways

- **Do not trust accuracy on imbalanced data.** The "always No" baseline is 77.6%, so a model scoring 77% is no better than guessing the majority class. MCC, AUC and F1 give a more honest picture.
- **Precision and recall trade off.** Naive Bayes catches the most rainy days but with many false alarms; Random Forest is more selective. The right choice depends on the cost of each kind of mistake.
- **A complex model is not automatically the best.** Logistic Regression came very close to Random Forest with a fraction of the complexity.
- **Fit preprocessing on training data only** to avoid leakage, and stratify the split so the class ratio is the same in train and test.
- **Possible improvements:** tune hyperparameters (tree depth, k, forest size), use class weights or threshold tuning to raise recall, and use cross-validation for more reliable comparisons.

---

## Repository Structure

```
ML_Assign2/
|-- README.md
|-- requirements.txt
|-- test_data.csv            # the 20% held-out test split (6,000 rows)
|-- model_comparison.png     # graph of all metrics for all models
|-- model/
     |-- notebook.ipynb      # full source code (EDA, preprocessing, training, evaluation)
     |-- logistic_regression.pkl
     |-- decision_tree.pkl
     |-- knn.pkl
     |-- naive_bayes.pkl
     |-- model.zip           #This file contains all .pkl files including random_forest.pkl
     |-- preprocessor.pkl
```

---

## How to Run

```bash
git clone https://github.com/2026ct05004-bot/ML_Assign2.git
cd ML_Assign2
pip install -r requirements.txt
jupyter notebook model/notebook.ipynb
```

Run all cells from top to bottom.

**Dataset:** the notebook downloads the dataset with `kagglehub`. If internet or Kaggle access is blocked (for example on a lab machine), download `weatherAUS.csv` from the Kaggle page, place it next to the notebook, and load it with `pd.read_csv("weatherAUS.csv")` instead.

**Loading the saved models:** the `.pkl` files were saved with **scikit-learn 1.6.1**. Install that version (it is pinned in `requirements.txt`) to avoid version-mismatch errors when loading them:

```python
import joblib
model = joblib.load("model/random_forest.pkl")
preprocessor = joblib.load("model/preprocessor.pkl")
```

`test_data.csv` contains the raw (unprocessed) test features plus the `RainTomorrow` label. Apply `preprocessor.transform(...)` to the features before calling a model's `predict`.
