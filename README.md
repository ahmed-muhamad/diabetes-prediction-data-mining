# Diabetes Prediction: End-to-End Data Mining Pipeline

A complete data mining pipeline on a clinical dataset of 1,000 patients, covering preprocessing, exploratory analysis, association rule mining, clustering and classification. It predicts whether a patient is diabetic, pre-diabetic or non-diabetic from lab results and body measurements.

| | |
|---|---|
| Course | CSE382 Data Mining and Business Intelligence, Ain Shams University |
| Term | Spring 2026 |
| Stack | Python, pandas, NumPy, scikit-learn, mlxtend, matplotlib, seaborn, Jupyter |

## Dataset

`Dataset of Diabetes.csv`: 1,000 records and 14 columns, including age, gender, urea, creatinine, HbA1c, cholesterol, triglycerides, HDL, LDL, VLDL and BMI. The target class is `Y` (diabetic, 84.4%), `N` (non-diabetic, 10.3%) or `P` (pre-diabetic, 5.3%). Because the classes are heavily imbalanced, weighted F1 and minority-class recall are used alongside accuracy.

## Pipeline

| Phase | Steps |
|---|---|
| 1. Preprocessing | Duplicate and missing-value checks, label encoding, min-max normalisation, IQR outlier detection and winsorisation |
| 2. Exploratory analysis | Scatter plots, correlation heatmap, class distribution, gender and age-group breakdowns, HbA1c distribution |
| 3. Pattern mining | Apriori and FP-Growth association rules; DBSCAN and agglomerative (Ward) clustering evaluated with the adjusted Rand index |
| 4. Classification | 60/20/20 train/validation/test split, KNN (tuned K), decision tree (tuned depth) and Naive Bayes, compared on the held-out test set |
| 5. Export | Trained models, scaler and encoders saved with pickle |

## Key findings

- The data had no missing values or duplicates. Age had the most outliers (107), which were handled with winsorisation.
- BMI (r = 0.57), HbA1c (r = 0.56) and age (r = 0.47) are the strongest single predictors. The diabetic rate rises from about 43% at ages 30-45 to about 97% above 60.
- The strongest association rule is {HbA1c = low, BMI = low} → non-diabetic, with lift 6.90 and confidence 71%. Apriori and FP-Growth produce identical rule sets.
- Agglomerative clustering matches the true classes better than DBSCAN, which marks many points as noise because the diabetic class is large and spread out.
- Gender contains both `F` and `f`, a data-entry inconsistency that is caught during encoding.

## Getting started

```sh
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook diabetes_prediction.ipynb
```

`diabetes_predection.py` contains the same pipeline as a script. Running either one writes the cleaned dataset, the figures and the trained models to `output/`.

## Repository structure

```
diabetes_prediction.ipynb     full analysis notebook
diabetes_predection.py        same pipeline as a script
Dataset of Diabetes.csv       source data
requirements.txt              pinned dependencies
docs/project-explanation.md   step-by-step explanation of every stage and its code
```

## Documentation

- [Project explanation](docs/project-explanation.md): walks through all 25 steps, the reasoning behind each technique and how to read the outputs
