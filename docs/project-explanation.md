# Diabetes Prediction: Data Mining Project
## Comprehensive Project Explanation

**Course:** CSE382, Data Mining & Business Intelligence  
**Module Leader:** Dr. Mahmoud Mounir  
**Teaching Assistant:** Esraa Karam  

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Requirements & Dependencies](#2-requirements--dependencies)
3. [Step-by-Step Code Explanation](#3-step-by-step-code-explanation)
   - [Phase 1: Preprocessing & Data Cleaning](#phase-1-preprocessing--data-cleaning)
     - [Step 1: Imports & Setup](#step-1-imports--setup)
     - [Step 2: Load Dataset & Understand Attributes](#step-2-load-dataset--understand-attributes)
     - [Step 3: Duplicate Detection & Removal](#step-3-duplicate-detection--removal)
     - [Step 4: Missing Value Handling](#step-4-missing-value-handling)
     - [Step 5: Categorical Encoding](#step-5-categorical-encoding)
     - [Step 6: Normalization (MinMaxScaler)](#step-6-normalization-minmaxscaler)
     - [Step 7: Outlier Detection (Boxplots + IQR)](#step-7-outlier-detection-boxplots--iqr)
     - [Step 8: Outlier Handling (Winsorization)](#step-8-outlier-handling-winsorization)
   - [Phase 2: EDA & Visualization](#phase-2-eda--visualization)
     - [Step 9: Scatter Plots](#step-9-scatter-plots)
     - [Step 10: Correlation Heatmap](#step-10-correlation-heatmap)
     - [Step 11: Class Distribution](#step-11-class-distribution)
     - [Step 12: Gender vs Class](#step-12-gender-vs-class)
     - [Step 13: HbA1c Distribution by Class](#step-13-hba1c-distribution-by-class)
     - [Step 14: Age-Group Analysis](#step-14-age-group-analysis)
     - [Step 15: Save Preprocessed Dataset](#step-15-save-preprocessed-dataset)
   - [Phase 3: Extra Techniques](#phase-3-extra-techniques)
     - [Step 16: Association Rule Mining: Apriori](#step-16-association-rule-mining-apriori)
     - [Step 17: Association Rule Mining: FP-Growth](#step-17-association-rule-mining-fp-growth)
     - [Step 18: Clustering: DBSCAN](#step-18-clustering-dbscan)
     - [Step 19: Clustering: Agglomerative (Hierarchical)](#step-19-clustering-agglomerative-hierarchical)
     - [Step 20: Anomaly Detection: Isolation Forest](#step-20-anomaly-detection-isolation-forest)
     - [Step 21: Anomaly Detection: Local Outlier Factor (LOF)](#step-21-anomaly-detection-local-outlier-factor-lof)
     - [Step 22: Anomaly Detection: Z-Score](#step-22-anomaly-detection-z-score)
   - [Phase 4: Classification Models](#phase-4-classification-models)
     - [Step 23: Train / Validation / Test Split](#step-23-train--validation--test-split)
     - [Step 24: K-Nearest Neighbors (KNN)](#step-24-k-nearest-neighbors-knn)
     - [Step 25: Decision Tree](#step-25-decision-tree)
     - [Step 26: Naive Bayes](#step-26-naive-bayes)
     - [Step 27: Support Vector Machine (SVM)](#step-27-support-vector-machine-svm)
     - [Step 28: Model Comparison](#step-28-model-comparison)
   - [Phase 5: Save Models & Artifacts](#phase-5-save-models--artifacts)
     - [Step 29: Save All Models](#step-29-save-all-models)

---

## 1. Project Overview

### What is this project?

This project is a **supervised machine learning and data mining pipeline** applied to a real-world medical dataset about diabetes patients. The goal is to predict whether a patient is **Diabetic (Y)**, **Non-Diabetic (N)**, or **Pre-Diabetic (P)** based on their clinical blood-test measurements.

Diabetes is one of the most widespread chronic diseases globally. Early and accurate prediction using patient lab data can enable timely intervention, reduce complications, and lower healthcare costs. This project demonstrates how data mining techniques can extract actionable medical insights from raw patient records.

### The Dataset

| Property | Value |
|----------|-------|
| File | `Dataset of Diabetes .csv` |
| Records | 1,000 patients |
| Features | 14 columns (including ID and target class) |
| Target | `CLASS`, three categories: N, P, Y |

**Feature Descriptions:**

| Column | Type | Description |
|--------|------|-------------|
| `ID` | Integer | Unique record identifier (not a clinical feature) |
| `No_Pation` | Integer | Patient number (not a clinical feature) |
| `Gender` | Categorical | Patient gender, M (Male) or F (Female) |
| `AGE` | Integer | Patient age in years (range: 20–79) |
| `Urea` | Float | Blood urea level, kidney function marker |
| `Cr` | Integer | Creatinine ratio, kidney function marker |
| `HbA1c` | Float | Glycated haemoglobin, the primary diabetes diagnostic indicator |
| `Chol` | Float | Total cholesterol |
| `TG` | Float | Triglycerides |
| `HDL` | Float | High-density lipoprotein ("good" cholesterol) |
| `LDL` | Float | Low-density lipoprotein ("bad" cholesterol) |
| `VLDL` | Float | Very low-density lipoprotein |
| `BMI` | Float | Body Mass Index |
| `CLASS` | Categorical | **Target**, N=Non-Diabetic, P=Pre-Diabetic, Y=Diabetic |

### Goals & Expected Output

1. **Clean and preprocess** the raw patient data.
2. **Visualize** distributions and relationships between features.
3. **Apply unsupervised techniques** (clustering, association rules, anomaly detection).
4. **Train and evaluate multiple classifiers** (KNN, Decision Tree, Naive Bayes, SVM).
5. **Answer medical questions**, e.g., which age group is most at risk? Are women or men more prone?
6. **Save** trained models for future deployment.

---

## 2. Requirements & Dependencies

### Environment

| Requirement | Version (recommended) | Purpose |
|-------------|----------------------|---------|
| Python | 3.8+ | Runtime |
| Jupyter Notebook / JupyterLab | Latest | Interactive execution environment |

### Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn mlxtend scipy joblib
```

| Library | Why It Is Used |
|---------|---------------|
| `numpy` | Numerical array operations, the backbone of all mathematical computations (e.g., Z-score, IQR, PCA transforms) |
| `pandas` | Tabular data loading, cleaning, exploration, and manipulation (DataFrames) |
| `matplotlib` | Base plotting library, used for bar charts, scatter plots, histograms, and boxplots |
| `seaborn` | High-level statistical visualisation built on matplotlib, used for the correlation heatmap |
| `scikit-learn` | The core ML library, provides preprocessing (MinMaxScaler, LabelEncoder), model implementations (KNN, Decision Tree, Naive Bayes, SVM, DBSCAN, Agglomerative, Isolation Forest, LOF), evaluation metrics, and PCA |
| `mlxtend` | Provides `apriori` and `fpgrowth` frequent itemset mining algorithms plus `association_rules` generator, not available in scikit-learn |
| `scipy` | Used for Z-score computation (`scipy.stats.zscore`) and hierarchical linkage/dendrogram plotting |
| `joblib` | Serialises Python objects to disk, used to save and reload trained models |
| `os` | Creates output directories programmatically |

### Output Folders (auto-created)

```
output/
  figures/    ← All plot images (.png)
  data/       ← Preprocessed CSV
  models/     ← Saved .pkl model files
```

---

## 3. Step-by-Step Code Explanation

---

## Phase 1: Preprocessing & Data Cleaning

---

### Step 1: Imports & Setup

#### What is Imports & Setup in general?

Before any code can run, every library the project depends on must be imported into the Python session. "Setup" also means establishing any global configuration, such as output directories, random seeds, or display settings, so that the rest of the notebook can operate consistently.

#### What does it do in this project specifically?

This step loads all required libraries at once and creates the three output folders (`output/figures`, `output/data`, `output/models`) so every subsequent step can save its plots and artifacts without checking for directory existence again.

#### How is the code implemented?

```python
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

FIGURES_DIR = 'output/figures'
DATA_DIR    = 'output/data'
MODELS_DIR  = 'output/models'
for d in [FIGURES_DIR, DATA_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)
```

- `os.makedirs(d, exist_ok=True)`, creates the directory and any missing parents. The `exist_ok=True` flag means it will **not** raise an error if the folder already exists, making the notebook safely re-runnable.
- `MinMaxScaler` and `LabelEncoder` are imported here upfront because they are used in Steps 5 and 6.
- Three string constants (`FIGURES_DIR`, `DATA_DIR`, `MODELS_DIR`) are defined once so every `plt.savefig()` call uses consistent paths.

---

### Step 2: Load Dataset & Understand Attributes

#### What is Data Loading & Attribute Understanding in general?

Data loading is the process of reading raw data from a file into memory as a structured object (a DataFrame). Attribute understanding is the first analytical step: examining what each column represents, what data types are present, and what the statistical range of values looks like. This step is critical because it drives every subsequent cleaning and modelling decision.

#### What does it do in this project specifically?

The dataset `Dataset of Diabetes .csv` (1,000 rows × 14 columns) is loaded and immediately inspected. The output reveals:
- **Data types**, all numeric features are correctly typed as `int64` or `float64`; `Gender` and `CLASS` are string objects.
- **Shape**, 1,000 patient records with no immediately visible structural problems.
- **Statistics**, the `describe()` output shows wide ranges in some features (e.g., `Cr` ranges from 6 to 800, `VLDL` from 0.1 to 35), signalling the presence of extreme outliers that will need handling later.

A human-readable attribute dictionary is also printed, mapping each column name to a medical description.

#### How is the code implemented?

```python
df = pd.read_csv('Dataset of Diabetes.csv')

print(f'Shape: {df.shape}')
print(f'\nData Types:\n{df.dtypes}')
df.head()
```

- `pd.read_csv()` reads the comma-separated file into a pandas DataFrame stored as `df`. All subsequent steps operate on `df`.
- `df.shape` returns `(1000, 14)`, rows × columns.
- `df.dtypes` confirms the type of each column.
- `df.head()` previews the first five rows to visually verify that the data loaded correctly.
- `df.describe()` computes summary statistics (count, mean, std, min, max, quartiles) for all numeric columns.

The attribute description dictionary is a manually written lookup table, it does not parse the CSV; it is documentation embedded directly in the code.

---

### Step 3: Duplicate Detection & Removal

#### What is Duplicate Detection in general?

Duplicate rows are records that appear more than once in the dataset. They can arise from data entry errors, system exports, or merging multiple sources. Keeping duplicates causes the model to overfit to those exact records and can bias statistics (e.g., a mean computed on 10 identical rows is wrong). Duplicate removal is always one of the first cleaning steps.

#### What does it do in this project specifically?

The code checks whether any two rows in the 1,000-patient dataset are completely identical across all 14 columns. The result shows **0 duplicates**, so no rows are removed. The DataFrame remains at 1,000 rows. Even though no action was taken, the check is important as proof of data integrity.

#### How is the code implemented?

```python
n_duplicates = df.duplicated().sum()
print(f'Duplicate rows found: {n_duplicates}')
if n_duplicates > 0:
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
```

- `df.duplicated()` returns a Boolean Series, `True` for every row that is an exact duplicate of a previously seen row.
- `.sum()` counts the `True` values, giving the total duplicate count.
- If duplicates exist, `df.drop_duplicates(inplace=True)` removes all but the first occurrence.
- `df.reset_index(drop=True)` resets the row index to a clean 0, 1, 2, … sequence after removal, preventing index gaps.

---

### Step 4: Missing Value Handling

#### What is Missing Value Handling in general?

Missing values (NaN or null entries) appear when data was not recorded, was corrupted, or was intentionally left blank. Most machine learning algorithms cannot operate on NaN values and will throw errors or silently produce wrong results. The two most common strategies are:
- **Deletion**, remove any row/column containing a missing value (risky if too much data is lost).
- **Imputation**, fill in missing values with a statistic (mean, median, or mode).

#### What does it do in this project specifically?

The code checks all 14 columns for null values. The result shows **0 missing values** across all columns, the dataset is complete. Despite this, the imputation logic is written out completely:
- **Numerical columns** (Urea, Cr, HbA1c, Chol, TG, HDL, LDL, VLDL, BMI, AGE) would be filled with the column **mean**, appropriate because these measurements follow approximately normal distributions.
- **Categorical columns** (Gender, CLASS) would be filled with the column **mode** (most frequent value), the only sensible choice for non-numeric data.

#### How is the code implemented?

```python
numerical_cols   = ['Urea', 'Cr', 'HbA1c', 'Chol', 'TG', 'HDL', 'LDL', 'VLDL', 'BMI', 'AGE']
categorical_cols = ['Gender', 'CLASS']

print('Missing values BEFORE:')
print(df.isnull().sum())

for col in numerical_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mean(), inplace=True)

for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0], inplace=True)
```

- `df.isnull().sum()` returns the null count per column.
- The two `for` loops iterate separately over numerical and categorical columns.
- Each `fillna()` call is inside an `if` guard, it only runs if nulls actually exist, making the code efficient and clear.
- `df[col].mode()[0]` gets the first (most frequent) mode, `[0]` is needed because `mode()` returns a Series, not a scalar.

---

### Step 5: Categorical Encoding

#### What is Categorical Encoding in general?

Machine learning algorithms work exclusively with numbers. Categorical variables, text labels like "Male", "Female", "Diabetic", must be converted to numeric representations. **Label Encoding** assigns each unique category an integer (0, 1, 2, …). It is ideal for **ordinal** categories (where order matters) and for target variables. For nominal features (no inherent order), **One-Hot Encoding** is usually preferred, but Label Encoding is acceptable when the number of categories is small.

#### What does it do in this project specifically?

Two columns need encoding:
- **`Gender`** (M/F): binary, encoded as `F=0, M=1`.
- **`CLASS`** (N/P/Y): the target label, encoded as `N=0, P=1, Y=2`.

New columns `Gender_encoded` and `CLASS_encoded` are added alongside the originals, the originals are kept for later visualisations that need the text labels.

#### How is the code implemented?

```python
le_gender = LabelEncoder()
df['Gender_encoded'] = le_gender.fit_transform(df['Gender'].str.strip())
print(f'Gender mapping: {dict(zip(le_gender.classes_, le_gender.transform(le_gender.classes_)))}')

le_class = LabelEncoder()
df['CLASS_encoded'] = le_class.fit_transform(df['CLASS'].str.strip())
print(f'CLASS  mapping: {dict(zip(le_class.classes_, le_class.transform(le_class.classes_)))}')
```

- `LabelEncoder()` creates a fresh encoder object. Two separate encoders are instantiated because each must remember its own mapping independently.
- `.str.strip()` removes any leading/trailing whitespace from the string columns before encoding, important because `' N'` and `'N'` would otherwise be treated as different categories.
- `fit_transform()` both learns the mapping and applies it in one step.
- The `print` statements use `zip(le.classes_, le.transform(le.classes_))` to display the learned mapping in a human-readable dictionary.

**Actual output:**
```
Gender mapping: {'F': 0, 'M': 1}
CLASS  mapping: {'N': 0, 'P': 1, 'Y': 2}
```

---

### Step 6: Normalization (MinMaxScaler)

#### What is Normalization in general?

Normalization (or feature scaling) transforms all numerical features to a common scale, typically [0, 1] with Min-Max scaling. Without normalization, features with large ranges (e.g., `Cr` up to 800) would dominate features with small ranges (e.g., `HDL` up to 9.9) in algorithms that rely on distance or gradient. This is critical for KNN, SVM, and gradient-based methods.

**MinMaxScaler formula:**
```
x_scaled = (x - x_min) / (x_max - x_min)
```

#### What does it do in this project specifically?

All 10 numerical features are scaled to [0, 1] using the global minimum and maximum of each column across all 1,000 rows. This ensures no single feature unfairly dominates the distance calculations used in KNN and SVM.

#### How is the code implemented?

```python
scaler = MinMaxScaler()
df_before_norm = df[numerical_cols].copy()
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
```

- `MinMaxScaler()` creates the scaler. A reference copy (`df_before_norm`) is kept for reporting "before" statistics.
- `fit_transform()` computes the min/max of each column and then scales all values in one step.
- The scaler object is stored as `scaler` so it can be:
  1. Reused in Step 14 (`scaler.inverse_transform()`) to recover original ages.
  2. Saved to disk in Step 29 for deployment.

**Output confirms all 10 features are now in [0.0000, 1.0000].**

---

### Step 7: Outlier Detection (Boxplots + IQR)

#### What is Outlier Detection in general?

An **outlier** is a data point that falls far outside the typical range of a feature. Outliers can be genuine extreme values (e.g., a patient with very high creatinine due to kidney failure) or data entry errors. They skew statistics like the mean and can mislead models. The **IQR (Interquartile Range) method** defines outliers as any value below Q1 − 1.5×IQR or above Q3 + 1.5×IQR. **Boxplots** visualise this graphically: the box spans Q1 to Q3, the whiskers extend to the IQR boundaries, and individual points beyond the whiskers are outliers.

#### What does it do in this project specifically?

Boxplots are drawn for all 10 normalised numerical features on a 2×5 grid and saved as `boxplots_outlier_detection.png`. For each feature, the number of outlier points (by IQR) is printed. Features like `VLDL` (74 outliers), `AGE` (107 outliers), and `TG` (57 outliers) have significant outlier populations.

#### How is the code implemented?

```python
fig, axes = plt.subplots(2, 5, figsize=(20, 8))
for i, col in enumerate(numerical_cols):
    ax = axes[i // 5][i % 5]
    ax.boxplot(df[col], patch_artist=True, ...)
    ax.set_title(col)
plt.savefig(f'{FIGURES_DIR}/boxplots_outlier_detection.png', ...)

for col in numerical_cols:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    n = ((df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)).sum()
    print(f'{col}: {n} outliers')
```

- `plt.subplots(2, 5)` creates a 2-row × 5-column grid of subplots.
- `i // 5` gives the row index, `i % 5` gives the column index, this maps a linear index `i` (0–9) to a 2D grid position.
- `patch_artist=True` fills the box with a colour (`lightblue`).
- The IQR loop uses boolean indexing to count points outside the fences.

---

### Step 8: Outlier Handling (Winsorization)

#### What is Winsorization in general?

**Winsorization** (also called capping) replaces extreme values with the boundary values rather than deleting the rows. Specifically, any value below the lower fence (Q1 − 1.5×IQR) is set to the lower fence value, and any value above the upper fence (Q3 + 1.5×IQR) is set to the upper fence value. This preserves all data points while eliminating the distorting effect of extreme values. It is preferred over deletion when the dataset is small or when outliers may represent genuine (medically valid) extreme cases.

#### What does it do in this project specifically?

After normalisation, winsorization caps the extreme patient records across all 10 features. The largest impacts are:
- `VLDL`: 74 values capped (very high outlier proportion)
- `AGE`: 107 values capped
- `Urea`: 68 values capped
- `TG`: 57 values capped

All 1,000 patient records are kept intact, no rows are deleted.

#### How is the code implemented?

```python
for col in numerical_cols:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    before = ((df[col] < lower) | (df[col] > upper)).sum()
    df[col] = df[col].clip(lower=lower, upper=upper)
    print(f'{col}: {before} values capped')
```

- `quantile(0.25)` and `quantile(0.75)` compute Q1 and Q3.
- `lower = Q1 - 1.5*IQR` and `upper = Q3 + 1.5*IQR` define the IQR fences.
- `df[col].clip(lower=lower, upper=upper)` is pandas' built-in clipping function, it replaces any value below `lower` with `lower` and any value above `upper` with `upper`.
- The `before` count is computed before clipping to report how many were affected.

Note: some computed lower bounds are negative (e.g., TG lower = −0.067). Since values are already normalised to [0,1], no values fall below 0, so negative lower bounds have no effect in practice.

---

## Phase 2: EDA & Visualization

---

### Step 9: Scatter Plots

#### What are Scatter Plots in general?

A scatter plot displays the relationship between two continuous variables by plotting each data point as a dot at coordinates (x, y). When points are coloured by class label, scatter plots reveal whether the classes are **linearly separable** in feature space, a key insight for choosing classifiers. Clusters of coloured points that do not overlap suggest a feature pair that strongly discriminates between classes.

#### What does it do in this project specifically?

Six feature pairs are plotted on a 2×3 grid, with each patient's dot coloured Green (N=Non-Diabetic), Orange (P=Pre-Diabetic), or Red (Y=Diabetic):

| Pair | Medical rationale |
|------|------------------|
| AGE vs HbA1c | Age and glycated haemoglobin are both primary diabetes risk factors |
| BMI vs HbA1c | Obesity (high BMI) is a major diabetes predictor alongside HbA1c |
| Chol vs LDL | LDL is a component of total cholesterol, expects strong correlation |
| TG vs VLDL | VLDL is synthesised from triglycerides, expects very strong correlation |
| HbA1c vs BMI | Same pair reversed, checks visual symmetry |
| HDL vs Chol | Inverse relationship expected between good cholesterol and total |

#### How is the code implemented?

```python
scatter_pairs = [('AGE', 'HbA1c'), ('BMI', 'HbA1c'), ('Chol', 'LDL'),
                 ('TG', 'VLDL'),   ('HbA1c', 'BMI'), ('HDL', 'Chol')]
colors = {'N': 'green', 'P': 'orange', 'Y': 'red'}
class_labels = df['CLASS'].str.strip()

for i, (x_col, y_col) in enumerate(scatter_pairs):
    ax = axes[i // 3][i % 3]
    for cls, color in colors.items():
        mask = class_labels == cls
        ax.scatter(df.loc[mask, x_col], df.loc[mask, y_col],
                   c=color, label=cls, alpha=0.5, s=20)
```

- `alpha=0.5` makes overlapping points semi-transparent so density is visible.
- `s=20` keeps point size small enough to avoid occlusion in a 1,000-point plot.
- The outer loop iterates over pairs; the inner loop over classes, this draws one colour layer at a time so the legend is clean.

---

### Step 10: Correlation Heatmap

#### What is a Correlation Heatmap in general?

A **correlation matrix** measures the linear relationship between every pair of numerical features. Values range from −1 (perfect negative correlation) to +1 (perfect positive correlation), with 0 meaning no linear relationship. A **heatmap** visualises this matrix using colour intensity, warm colours for positive correlation, cool colours for negative. It is the most efficient way to survey all feature relationships simultaneously and identify redundant or highly correlated features.

#### What does it do in this project specifically?

The heatmap includes all 10 numerical features plus `CLASS_encoded`, making it an 11×11 matrix. The diagonal is always 1.0 (each feature perfectly correlates with itself). The row/column for `CLASS_encoded` is especially important: it shows which features most strongly predict whether a patient is diabetic. Features with high correlation to CLASS (closer to ±1) are the strongest predictors.

#### How is the code implemented?

```python
corr_cols   = numerical_cols + ['CLASS_encoded']
corr_matrix = df[corr_cols].corr()

sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, square=True, annot_kws={'size': 9})
```

- `df[corr_cols].corr()` computes the Pearson correlation coefficient between every pair.
- `annot=True` prints the numeric value inside each cell.
- `fmt='.2f'` formats values to 2 decimal places.
- `cmap='coolwarm'` uses a diverging palette, red for positive, blue for negative.
- `square=True` forces square cells for readability.

```python
class_corr = corr_matrix['CLASS_encoded'].drop('CLASS_encoded').sort_values(ascending=False)
```

This extracts and sorts feature correlations with the target, making the strongest predictors immediately obvious.

---

### Step 11: Class Distribution

#### What is Class Distribution Analysis in general?

Class distribution shows how many samples belong to each target category. A severely **imbalanced** dataset (one class vastly outnumbering others) is one of the most important issues in classification, models trained on imbalanced data tend to predict the majority class almost exclusively and perform poorly on minority classes, even while reporting high overall accuracy.

#### What does it do in this project specifically?

A bar chart shows the count of N (Non-Diabetic), P (Pre-Diabetic), and Y (Diabetic) patients. From the training split output in Step 23, we can infer the counts:
- **Y (Diabetic)**: ~844 patients (84.4%), dominant majority class
- **N (Non-Diabetic)**: ~104 patients (10.4%), strong minority
- **P (Pre-Diabetic)**: ~53 patients (5.3%), extreme minority

This is a **heavily imbalanced** dataset. The Pre-Diabetic class has roughly 16× fewer samples than the Diabetic class.

#### How is the code implemented?

```python
class_counts = df['CLASS'].str.strip().value_counts()
bars = plt.bar(class_counts.index, class_counts.values,
               color=['green', 'orange', 'red'], edgecolor='black')
for bar, count in zip(bars, class_counts.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
             str(count), ha='center', fontsize=11, fontweight='bold')
```

- `value_counts()` counts occurrences of each unique CLASS value.
- The `for` loop adds count labels on top of each bar using `plt.text()`, `bar.get_x() + bar.get_width()/2` centres the text horizontally on each bar.

---

### Step 12: Gender vs Class

#### What is Gender Analysis in general?

Demographic analysis investigates whether class membership differs across subgroups. For diabetes, gender analysis directly addresses the project question: *"Are women more prone to diabetes, or is it the other way?"* A cross-tabulation (crosstab) table and grouped bar chart make group differences immediately visible.

#### What does it do in this project specifically?

A `pd.crosstab()` between `Gender` and `CLASS` counts how many M/F patients fall into each diabetes category. The resulting grouped bar chart shows side-by-side bars for N, P, and Y within each gender group, directly answering the gender-risk question.

#### How is the code implemented?

```python
gender_class = pd.crosstab(df['Gender'].str.strip(), df['CLASS'].str.strip())
gender_class.plot(kind='bar', color=['green', 'orange', 'red'], edgecolor='black', figsize=(8, 5))
plt.xticks(rotation=0)
```

- `pd.crosstab(rows, cols)` creates a frequency table, rows are Gender values, columns are CLASS values, cell values are counts.
- `.plot(kind='bar')` directly plots the crosstab as a grouped bar chart.
- `plt.xticks(rotation=0)` keeps x-axis labels horizontal for readability.

---

### Step 13: HbA1c Distribution by Class

#### What is HbA1c in a medical context?

**Glycated haemoglobin (HbA1c)** is the gold-standard clinical test for diabetes. It measures the percentage of haemoglobin coated with sugar over the past 2–3 months:
- Below 5.7%: Normal
- 5.7–6.4%: Pre-diabetic
- 6.5% and above: Diabetic

Analysing how HbA1c values are distributed within each class is therefore the most diagnostically meaningful single-feature visualisation in this project.

#### What does it do in this project specifically?

Three overlapping histograms (one per class, colour-coded Green/Orange/Red) are plotted on the same axes, showing how HbA1c values are distributed for Non-Diabetic, Pre-Diabetic, and Diabetic patients respectively. Expected result: diabetic patients (Y) should cluster at high HbA1c values, non-diabetic (N) at low values, with pre-diabetic (P) in between.

#### How is the code implemented?

```python
for cls, color in colors.items():
    mask = df['CLASS'].str.strip() == cls
    plt.hist(df.loc[mask, 'HbA1c'], bins=30, alpha=0.6,
             label=cls, color=color, edgecolor='black')
```

- `mask = df['CLASS'].str.strip() == cls` creates a boolean filter for each class.
- `plt.hist(..., bins=30, alpha=0.6)` plots a 30-bin histogram with 60% opacity, the transparency allows all three distributions to be visible simultaneously even where they overlap.
- All three `plt.hist()` calls are made on the same axes (no `plt.figure()` inside the loop), so they overlay correctly.

---

### Step 14: Age-Group Analysis

#### What is Age-Group Analysis in general?

Age-group analysis segments patients into discrete age brackets and examines outcome rates within each group. It answers questions like "What percentage of younger people are prone to diabetes?" by comparing absolute counts and percentage distributions across age bands. This is a form of **stratified analysis**, a fundamental technique in epidemiology and public health.

#### What does it do in this project specifically?

Patients are grouped into four age bands:
- Young: under 30
- Middle: 30–45
- Senior: 45–60
- Elderly: over 60

For each band, both absolute class counts and percentage distributions (N/P/Y proportion within the band) are visualised side-by-side. This directly answers the project's question about younger patients and diabetes risk.

#### How is the code implemented?

```python
age_original = scaler.inverse_transform(df[numerical_cols])
age_idx = numerical_cols.index('AGE')
df['AGE_original'] = age_original[:, age_idx]
```

- Because AGE was normalised in Step 6, the original values must be recovered using `scaler.inverse_transform()`. The inverse transform applies the reverse MinMax formula: `x = x_scaled × (x_max − x_min) + x_min`.
- `age_idx = numerical_cols.index('AGE')` finds which column index corresponds to AGE in the scaler's output matrix.

```python
age_bins   = [0, 30, 45, 60, 200]
age_labels = ['Young\n(<30)', 'Middle\n(30-45)', 'Senior\n(45-60)', 'Elderly\n(>60)']
df['Age_Group'] = pd.cut(df['AGE_original'], bins=age_bins, labels=age_labels, right=False)
```

- `pd.cut()` bins continuous age values into the defined intervals. `right=False` means intervals are [left, right), i.e., a patient aged exactly 30 goes into "Middle", not "Young".

```python
age_class = pd.crosstab(df['Age_Group'], df['CLASS'].str.strip())
age_class_pct = age_class.div(age_class.sum(axis=1), axis=0) * 100
```

- `age_class_pct` normalises each row by its total, giving the percentage of N/P/Y within each age group.
- Two subplots are drawn: absolute counts (left) and percentages (right).

---

### Step 15: Save Preprocessed Dataset

#### What is Saving Preprocessed Data in general?

After cleaning and transforming data, saving the result to a new file serves two purposes:
1. **Reproducibility**, any subsequent step can reload the cleaned dataset without re-running the entire pipeline.
2. **Transparency**, the preprocessed file can be inspected to verify that all cleaning steps applied correctly.

#### What does it do in this project specifically?

The fully preprocessed DataFrame (now with 18 columns, the original 14 plus `Gender_encoded`, `CLASS_encoded`, `AGE_original`, and `Age_Group`) is saved as a CSV to `output/data/diabetes_preprocessed.csv`.

#### How is the code implemented?

```python
df.to_csv(f'{DATA_DIR}/diabetes_preprocessed.csv', index=False)
print(f'Shape: {df.shape}')
print(f'Columns: {list(df.columns)}')
```

- `df.to_csv(..., index=False)` saves the DataFrame without the pandas row index (which would add an uninformative extra column).
- The path uses `DATA_DIR`, the constant defined in Step 1.

---

## Phase 3: Extra Techniques

---

### Step 16: Association Rule Mining: Apriori

#### What is Apriori in general?

**Association Rule Mining** finds rules of the form *"If a patient has A and B, then they likely have C"*, expressed as `A ∧ B → C`. Three key metrics:
- **Support**: fraction of transactions containing the full itemset (how common the pattern is).
- **Confidence**: P(C | A∧B), how often the rule's consequent appears given its antecedent.
- **Lift**: confidence ÷ P(C), values > 1 mean the antecedent makes C more likely than chance.

**Apriori** is the classic algorithm: it generates all candidate itemsets of increasing size, pruning any whose support falls below `min_support`. It works level by level (1-itemsets → 2-itemsets → …), exploiting the **anti-monotonicity property**: if an itemset is infrequent, all its supersets are also infrequent.

#### What does it do in this project specifically?

Continuous features are first **discretized** into three bins: `Low`, `Mid`, `High`. The data is then converted to a one-hot Boolean matrix where each column is a feature-value pair (e.g., `HbA1c=High`). Apriori mines this with `min_support=0.1` (pattern must appear in at least 10% of patients) and rules with `min_confidence=0.6` are extracted.

**Key finding**: `CLASS=Y` (Diabetic) has support = 0.844, meaning 84.4% of patients in the dataset are diabetic. The strongest rule for predicting Non-Diabetic: `BMI=Low ∧ HbA1c=Low → CLASS=N` (confidence=0.71, lift=6.90), patients with low BMI and low HbA1c are ~7× more likely to be Non-Diabetic than by chance.

Total output: **1,011 frequent itemsets** and **2,296 association rules**.

#### How is the code implemented?

```python
# Discretize
for col in numerical_cols:
    disc_df[col] = pd.cut(disc_df[col], bins=3, labels=['Low', 'Mid', 'High'])

# One-hot encode into Boolean transaction matrix
for col in numerical_cols:
    for lbl in ['Low', 'Mid', 'High']:
        te_df[f'{col}={lbl}'] = (disc_df[col] == lbl).astype(bool)
for cls in ['N', 'P', 'Y']:
    te_df[f'CLASS={cls}'] = (disc_df['CLASS'] == cls).astype(bool)

# Mine
freq_apriori = apriori(te_df, min_support=0.1, use_colnames=True, max_len=4)
rules_apriori = association_rules(freq_apriori, metric='confidence', min_threshold=0.6)
```

- `pd.cut(..., bins=3)` creates equal-width bins, each feature's [0,1] range is divided into three equal intervals.
- `use_colnames=True` preserves column names in itemsets instead of integer indices.
- `max_len=4` limits itemset size to 4 items, prevents combinatorial explosion.
- `association_rules()` generates rules and computes support, confidence, lift, and other metrics.

---

### Step 17: Association Rule Mining: FP-Growth

#### What is FP-Growth in general?

**FP-Growth** (Frequent Pattern Growth) mines the same frequent itemsets as Apriori but uses a fundamentally different data structure: a compressed **FP-tree**. Instead of generating candidate itemsets, it encodes the entire transaction database into a tree, then recursively mines conditional sub-trees. This avoids the expensive candidate-generate-and-test loop of Apriori, making FP-Growth significantly faster on large datasets with many items.

#### What does it do in this project specifically?

FP-Growth is run on the exact same one-hot Boolean matrix as Apriori, with identical `min_support=0.1` and `max_len=4`. As expected, **both algorithms produce identical results**, 1,011 frequent itemsets and 2,296 rules, confirming mathematical equivalence. The purpose of running both is educational: demonstrating that different algorithms can solve the same problem, and that FP-Growth is preferred at scale.

#### How is the code implemented?

```python
from mlxtend.frequent_patterns import fpgrowth

freq_fpgrowth = fpgrowth(te_df, min_support=0.1, use_colnames=True, max_len=4)
rules_fpgrowth = association_rules(freq_fpgrowth, metric='confidence', min_threshold=0.6)
```

The code is nearly identical to the Apriori call, `apriori(...)` is simply replaced by `fpgrowth(...)`. The rest of the rule extraction and analysis pipeline is shared.

---

### Step 18: Clustering: DBSCAN

#### What is DBSCAN in general?

**DBSCAN** (Density-Based Spatial Clustering of Applications with Noise) groups points that are closely packed together and labels outlying points as **noise (−1)**. Unlike K-Means, DBSCAN does not require specifying the number of clusters in advance and can discover clusters of arbitrary shape. It works via two parameters:
- `eps` (ε): the radius within which to search for neighbours.
- `min_samples`: the minimum number of points required to form a dense region (core point).

#### What does it do in this project specifically?

DBSCAN is run on all 10 normalised features with `eps=0.2` and `min_samples=5`. PCA reduces the 10-dimensional feature space to 2D for visualisation. The clustering result is compared to the true CLASS labels via a confusion cross-tab and ARI (Adjusted Rand Index).

Two PCA plots are drawn side-by-side: DBSCAN cluster colours (left) and true CLASS colours (right), making it easy to see whether the density-based groupings align with medical classification.

#### How is the code implemented?

```python
pca    = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(features)

dbscan    = DBSCAN(eps=0.2, min_samples=5)
db_labels = dbscan.fit_predict(features)

n_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
```

- `PCA(n_components=2)` compresses 10 features to 2 principal components (PCs) for plotting.
- `DBSCAN.fit_predict()` returns cluster labels directly.
- The subtraction `- (1 if -1 in db_labels else 0)` excludes the noise cluster (−1) from the cluster count.
- `silhouette_score` and `adjusted_rand_score` quantify cluster quality numerically.

---

### Step 19: Clustering: Agglomerative (Hierarchical)

#### What is Agglomerative Clustering in general?

**Agglomerative clustering** is a bottom-up hierarchical method. It begins with each point as its own cluster, then iteratively merges the two "closest" clusters according to a **linkage criterion**:
- **Ward linkage**: minimises the total within-cluster variance at each merge, produces compact, roughly equal-sized clusters.
- **Complete/average linkage**: different distance-based criteria.

The merge history is stored and can be visualised as a **dendrogram**, a tree diagram showing which clusters merged at each step and at what distance.

#### What does it do in this project specifically?

Agglomerative clustering with `n_clusters=3` (matching the three diabetes classes) and `ward` linkage is applied. Since 1,000 points would produce an illegible dendrogram, a random 100-patient sample is drawn for the dendrogram plot. The full 1,000-patient assignment is used for the Silhouette and ARI scores.

#### How is the code implemented?

```python
agg        = AgglomerativeClustering(n_clusters=3, linkage='ward')
agg_labels = agg.fit_predict(features)

# Dendrogram on 100-patient sample
np.random.seed(42)
sample_idx = np.random.choice(len(features), 100, replace=False)
Z = linkage(features[sample_idx], method='ward')
dendrogram(Z, ax=axes[0], truncate_mode='lastp', p=30, ...)
```

- `AgglomerativeClustering` does not store the full linkage matrix by default (it only gives final labels), so `scipy.cluster.hierarchy.linkage` is called separately on the sample to generate the dendrogram data.
- `truncate_mode='lastp', p=30` collapses the bottom of the dendrogram to show only the last 30 merges, otherwise the tree is too dense to read.
- `random_state=42` is set via `np.random.seed(42)` before sampling for reproducibility.

---

### Step 20: Anomaly Detection: Isolation Forest

#### What is Isolation Forest in general?

**Isolation Forest** detects anomalies by randomly building decision trees. The key insight: anomalous points are "easy to isolate", they require very few random splits to separate from the rest because they lie in sparse regions of feature space. Normal points require many splits. The algorithm scores each point by its average path length across an ensemble of random trees; shorter paths = higher anomaly score.

#### What does it do in this project specifically?

The algorithm is configured with `contamination=0.05`, it expects ~5% of the 1,000 patients to be anomalous (50 patients). The actual output flags those 50 patients and cross-tabulates them against their true CLASS labels to reveal which class contributes most anomalies. A PCA scatter plot marks normal points in blue and anomalies as red crosses.

#### How is the code implemented?

```python
iso      = IsolationForest(contamination=0.05, random_state=42)
iso_pred = iso.fit_predict(features)   # returns -1 (anomaly) or 1 (normal)

n_iso = (iso_pred == -1).sum()
iso_class = pd.Series([le_class.classes_[l] for l in true_labels])[iso_pred==-1].value_counts()
```

- `contamination=0.05` sets the decision threshold, the top 5% of anomaly scores are labelled −1.
- `random_state=42` ensures reproducible tree construction.
- The list comprehension `[le_class.classes_[l] for l in true_labels]` maps numeric encoded labels back to string labels (N/P/Y) for the cross-tab.

---

### Step 21: Anomaly Detection: Local Outlier Factor (LOF)

#### What is LOF in general?

**Local Outlier Factor (LOF)** measures the local density of each point relative to its k nearest neighbours. A point whose density is significantly lower than its neighbours is flagged as an outlier. Unlike Isolation Forest (which is global), LOF is **local**, a point can be an outlier even if it is not globally extreme, as long as it is in a sparser neighbourhood than those around it.

#### What does it do in this project specifically?

LOF is run with `n_neighbors=20` and `contamination=0.05`, the same contamination fraction as Isolation Forest, allowing direct comparison of which 50 patients each method flags. The resulting anomaly plot uses orange crosses for LOF-detected anomalies.

#### How is the code implemented?

```python
lof      = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
lof_pred = lof.fit_predict(features)
```

Note: `LocalOutlierFactor` with a `contamination` parameter and `fit_predict()` is the **novelty detection** mode. In standard mode (without contamination), LOF returns scores, not binary labels. The `fit_predict()` interface is correct here for anomaly labelling.

---

### Step 22: Anomaly Detection: Z-Score

#### What is Z-Score Anomaly Detection in general?

The **Z-score** measures how many standard deviations a value is from the column mean:
```
z = (x - μ) / σ
```
A common threshold is `|z| > 3`, any value more than 3 standard deviations from the mean is flagged as anomalous. This is the simplest statistical anomaly detection method and works well for approximately normally distributed data.

#### What does it do in this project specifically?

Z-scores are computed for all 10 features simultaneously. Any patient with at least one feature exceeding `|z| > 3` is flagged. Results are broken down per feature (showing which features contribute most anomalies), and a PCA scatter plot uses purple crosses for Z-score anomalies.

#### How is the code implemented?

```python
from scipy import stats
z_scores    = np.abs(stats.zscore(features))
zscore_mask = (z_scores > 3).any(axis=1)
n_zscore    = zscore_mask.sum()
```

- `stats.zscore(features)` computes Z-scores column-wise, each feature is standardised independently.
- `np.abs()` takes absolute values so both extreme-low and extreme-high outliers are caught.
- `(z_scores > 3).any(axis=1)` creates a boolean mask, `True` for any row where at least one feature exceeds the threshold. `axis=1` means "check across columns for each row."

---

## Phase 4: Classification Models

---

### Step 23: Train / Validation / Test Split

#### What is Train/Validation/Test Split in general?

Splitting data into separate partitions prevents the model from being evaluated on data it has already learned from (overfitting). The three-way split serves different purposes:

| Split | Purpose |
|-------|---------|
| **Training set** | The model learns parameters from this data |
| **Validation set** | Tune hyperparameters (e.g., K in KNN) without contaminating the test set |
| **Test set** | Final unbiased evaluation, touched only once, after all tuning is done |

**Stratified splitting** ensures the class distribution (N/P/Y proportions) is maintained in every partition, critical when classes are imbalanced.

#### What does it do in this project specifically?

The 1,000 patients are split 60% train / 20% validation / 20% test:
- **Train**: 600 patients (N=62, P=32, Y=506)
- **Val**: 200 patients (N=20, P=11, Y=169)
- **Test**: 200 patients (N=21, P=10, Y=169)

The extreme class imbalance is visible in all three splits: ~84% of records in each split are Diabetic (Y).

#### How is the code implemented?

```python
# First: split off 20% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# Then: split remaining 80% into 75%/25% → gives 60%/20% of total
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)
```

- A two-step split achieves the 60/20/20 ratio. The second split takes 25% of the remaining 80% = 20% of the total.
- `stratify=y` ensures proportional class representation in every split.
- `random_state=42` makes splits reproducible.

The feature matrix `X` uses 11 columns: all 10 normalised numerical features plus `Gender_encoded`. `CLASS_encoded` is the target `y`.

---

### Step 24: K-Nearest Neighbors (KNN)

#### What is KNN in general?

**K-Nearest Neighbors** is an instance-based classifier. To classify a new point, it finds the K training points closest to it (by Euclidean distance in the normalised feature space) and assigns the majority class among those neighbours. KNN is non-parametric, it memorises the training set rather than learning a parametric model. Its key hyperparameter is K:
- Small K (e.g., K=1): high variance, sensitive to noise.
- Large K (e.g., K=20): high bias, smoother decision boundaries.

#### What does it do in this project specifically?

The optimal K is determined by evaluating validation accuracy for K = 1 to 20. A line plot shows the validation accuracy curve, and the K with the highest validation accuracy is selected. The best model is then re-evaluated on the test set to produce final accuracy, precision, recall, F1, and a confusion matrix.

#### How is the code implemented?

```python
for k in range(1, 21):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    val_accs.append(accuracy_score(y_val, knn.predict(X_val)))

best_k = list(k_range)[val_accs.index(max(val_accs))]

knn_best = KNeighborsClassifier(n_neighbors=best_k)
knn_best.fit(X_train, y_train)
y_pred_knn = knn_best.predict(X_test)
```

- The loop trains 20 separate KNN models and stores validation accuracy for each K.
- `val_accs.index(max(val_accs))` finds the index of the maximum accuracy, the corresponding K is the best.
- The best model is retrained on train data and evaluated on test data via the `evaluate()` helper function.

The `evaluate()` function:
```python
def evaluate(y_pred, title, fname):
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=le_class.classes_)
    disp.plot(ax=ax, ...)
    plt.savefig(fname, ...)
    print(classification_report(y_test, y_pred, target_names=le_class.classes_))
    return accuracy_score(y_test, y_pred)
```

`classification_report` prints per-class precision, recall, F1, and support, essential for evaluating performance on imbalanced classes.

---

### Step 25: Decision Tree

#### What is a Decision Tree in general?

A **Decision Tree** recursively partitions feature space into regions by asking binary questions (e.g., *"Is HbA1c > 0.45?"*). Each internal node tests a feature; each leaf node assigns a class. Trees are highly interpretable, you can follow the path from root to leaf to understand exactly why a patient was classified as diabetic. The key hyperparameter is `max_depth`:
- Deeper trees fit training data more precisely but risk overfitting.
- Shallower trees generalise better but may underfit.

#### What does it do in this project specifically?

Like KNN, the optimal `max_depth` is found by evaluating validation accuracy for depths 1–20. A line plot shows the accuracy curve, and the best depth is selected. The best model is retrained and evaluated on the test set.

#### How is the code implemented?

```python
for depth in range(1, 21):
    dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
    dt.fit(X_train, y_train)
    val_accs_dt.append(accuracy_score(y_val, dt.predict(X_val)))

best_depth = list(depth_range)[val_accs_dt.index(max(val_accs_dt))]

dt_best = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
dt_best.fit(X_train, y_train)
y_pred_dt = dt_best.predict(X_test)
```

- `random_state=42` ensures the same tree is built on each run for the same hyperparameter value.
- The evaluation follows the exact same pattern as KNN using the shared `evaluate()` function.

An optional enhancement that was not implemented is **tree visualisation** using `sklearn.tree.plot_tree()` or `export_graphviz()`, this would make the decision logic interpretable and is a common expectation in data mining coursework.

---

### Step 26: Naive Bayes

#### What is Naive Bayes in general?

**Naive Bayes** is a probabilistic classifier based on Bayes' theorem with the "naive" assumption that all features are **conditionally independent** given the class. Despite this rarely being true in reality, Naive Bayes is surprisingly effective, especially on small datasets and text classification. **Gaussian Naive Bayes** assumes each feature, within each class, follows a normal (Gaussian) distribution. It learns the mean and variance of each feature for each class during training.

**Bayes' theorem:**
```
P(class | features) ∝ P(class) × P(features | class)
```

With the independence assumption:
```
P(features | class) = P(f1|class) × P(f2|class) × ... × P(fn|class)
```

#### What does it do in this project specifically?

Gaussian NB is trained on the training set and evaluated on both validation and test sets. There are no hyperparameters to tune, the algorithm learns all parameters (`μ` and `σ` per feature per class) directly from the data. The classification report and confusion matrix are produced.

#### How is the code implemented?

```python
nb = GaussianNB()
nb.fit(X_train, y_train)
print(f'Val accuracy : {accuracy_score(y_val, nb.predict(X_val)):.4f}')
y_pred_nb = nb.predict(X_test)
results['Naive Bayes'] = evaluate(y_pred_nb, 'Naive Bayes, Confusion Matrix', ...)
```

- `GaussianNB()` requires no hyperparameters.
- `nb.fit(X_train, y_train)` estimates the class priors and per-feature Gaussian parameters.
- Validation accuracy is reported for comparison with KNN and DT.

---

### Step 27: Support Vector Machine (SVM)

#### What is SVM in general?

A **Support Vector Machine** finds the hyperplane in feature space that maximally separates classes, the "maximum margin classifier". In non-linearly separable cases, the **kernel trick** implicitly maps data to higher dimensions where a linear separator exists:
- **Linear kernel**: works in the original feature space.
- **RBF (Radial Basis Function) kernel**: maps to infinite dimensions, most powerful for non-linear boundaries.
- **Polynomial kernel**: uses polynomial features.

The **C parameter** controls the regularisation trade-off: small C allows more misclassifications (wider margin, more generalisation); large C minimises training errors (narrower margin, risk of overfitting).

#### What does it do in this project specifically?

A **grid search** over C values [0.1, 1, 10, 100] and kernels ['linear', 'rbf', 'poly'] (12 combinations) is run using validation accuracy to find the best hyperparameter pair. The best configuration is retrained and evaluated on the test set.

#### How is the code implemented?

```python
C_values = [0.1, 1, 10, 100]
kernels  = ['linear', 'rbf', 'poly']

for C in C_values:
    for kernel in kernels:
        svm = SVC(C=C, kernel=kernel, random_state=42)
        svm.fit(X_train, y_train)
        acc = accuracy_score(y_val, svm.predict(X_val))
        if acc > best_svm_acc:
            best_svm_acc, best_C, best_kernel = acc, C, kernel

svm_best = SVC(C=best_C, kernel=best_kernel, random_state=42)
svm_best.fit(X_train, y_train)
y_pred_svm = svm_best.predict(X_test)
```

- All 12 SVM models are trained and their validation accuracy compared.
- The best (C, kernel) pair is stored and the final model is trained fresh (not on validation data).

---

### Step 28: Model Comparison

#### What is Model Comparison in general?

After training multiple classifiers, systematic comparison on a **common test set** is the only valid way to determine which model performs best. Metrics used:
- **Accuracy**: overall fraction of correct predictions.
- **Precision** (weighted): weighted average of per-class precision.
- **Recall** (weighted): weighted average of per-class recall.
- **F1 Score** (weighted): harmonic mean of precision and recall, balances both.

On imbalanced datasets, **F1 score** is more informative than accuracy alone because a model that always predicts "Diabetic" would achieve ~84% accuracy but 0% precision/recall on the minority classes.

#### What does it do in this project specifically?

All four models (KNN, Decision Tree, Naive Bayes, SVM) are compared on the same 200-patient test set. A comparison table and grouped bar chart present all four metrics side by side. The best model by accuracy is identified.

#### How is the code implemented?

```python
comparison = []
for name, y_pred in [('KNN', y_pred_knn), ('Decision Tree', y_pred_dt),
                     ('Naive Bayes', y_pred_nb), ('SVM', y_pred_svm)]:
    comparison.append({
        'Model'    : name,
        'Accuracy' : round(accuracy_score(y_test, y_pred), 4),
        'Precision': round(precision_score(y_test, y_pred, average='weighted', zero_division=0), 4),
        'Recall'   : round(recall_score(y_test, y_pred, average='weighted'), 4),
        'F1'       : round(f1_score(y_test, y_pred, average='weighted'), 4),
    })

comp_df = pd.DataFrame(comparison).set_index('Model')
best_model_name = comp_df['Accuracy'].idxmax()
```

- `average='weighted'` weights each class's metric by its support (number of samples), appropriate for imbalanced datasets as it accounts for class size.
- `zero_division=0` prevents warnings when a class has no predicted samples (which can happen with small minority classes).

---

## Phase 5: Save Models & Artifacts

---

### Step 29: Save All Models

#### What is Model Serialisation in general?

Training a machine learning model can take significant computation time. Once trained, a model can be **serialised** (converted to bytes) and saved to disk. Later, anyone can **deserialise** (reload) the model and use it to make predictions on new patients instantly, without retraining. This is a prerequisite for deploying a model in a real application (web API, hospital system, etc.).

`joblib` is the standard Python tool for serialising scikit-learn objects, it is more efficient than Python's built-in `pickle` for large NumPy arrays.

#### What does it do in this project specifically?

Seven objects are saved to `output/models/`:

| File | Object | Purpose |
|------|--------|---------|
| `knn.pkl` | KNN model (best K) | Classify new patients |
| `decision_tree.pkl` | Decision Tree (best depth) | Classify new patients |
| `naive_bayes.pkl` | Gaussian NB | Classify new patients |
| `svm.pkl` | SVM (best C and kernel) | Classify new patients |
| `scaler.pkl` | MinMaxScaler | Transform new patient features to [0,1] |
| `encoder_gender.pkl` | LabelEncoder for Gender | Encode new patient gender |
| `encoder_class.pkl` | LabelEncoder for CLASS | Decode predicted integers to N/P/Y |

Saving the scaler and encoders alongside models is **essential**, a model trained on normalised data cannot make correct predictions on unnormalised input.

#### How is the code implemented?

```python
artifacts = {
    'knn.pkl': knn_best, 'decision_tree.pkl': dt_best,
    'naive_bayes.pkl': nb, 'svm.pkl': svm_best,
    'scaler.pkl': scaler, 'encoder_gender.pkl': le_gender,
    'encoder_class.pkl': le_class,
}
for filename, obj in artifacts.items():
    path = f'{MODELS_DIR}/{filename}'
    joblib.dump(obj, path)
```

- A dictionary maps filename strings to Python objects, clean and easy to extend.
- `joblib.dump(obj, path)` serialises each object to a `.pkl` file.

**Loading example (included in the notebook):**
```python
knn      = joblib.load('output/models/knn.pkl')
scaler   = joblib.load('output/models/scaler.pkl')
le_class = joblib.load('output/models/encoder_class.pkl')

X_new_scaled  = scaler.transform(X_new)
predictions   = le_class.inverse_transform(knn.predict(X_new_scaled))
```

---
