"""
=============================================================
  Data Mining Project - Phase 1: Preprocessing & EDA
  Dataset: Dataset of Diabetes
=============================================================
  Steps covered in this file:
    0.  Load dataset and understand its attributes
    0b. Detect and remove duplicate records
    1.  Handle missing values
          - Numerical columns  -> fill with mean
          - Categorical columns -> fill with most frequent value
    2.  Encode categorical features
          - Gender (M/F)       -> Label Encoding (0/1)
          - CLASS  (N/P/Y)     -> Label Encoding (0/1/2)
    3.  Normalize numerical features using MinMaxScaler
    4.  Detect outliers using boxplots + IQR method,
        then cap them via Winsorization
    5.  Visualize outliers using scatter plots
    6.  Correlation analysis via heatmap
    7.  Additional EDA plots:
          - Class distribution
          - Gender vs Class
          - HbA1c distribution by class
          - Age-group vs class (young/middle/senior/elderly)
    8.  Save the cleaned dataset to CSV
=============================================================
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# Output folders
FIGURES_DIR = "output/figures"
DATA_DIR    = "output/data"
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(DATA_DIR,    exist_ok=True)

# ─────────────────────────────────────────────
# STEP 0 — Load Dataset
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 0: Loading Dataset")
print("=" * 60)

df = pd.read_csv("Dataset of Diabetes.csv")

print(f"Dataset Shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nColumn Data Types:\n{df.dtypes}")
print(f"\nBasic Statistics:\n{df.describe()}")

print("\nDataset Attribute Descriptions:")
attr_desc = {
    "ID"         : "Unique record identifier",
    "No_Pation"  : "Patient number",
    "Gender"     : "Patient gender (M/F)",
    "AGE"        : "Patient age in years",
    "Urea"       : "Blood urea level (kidney function marker)",
    "Cr"         : "Creatinine ratio (kidney function marker)",
    "HbA1c"      : "Glycated haemoglobin — key diabetes indicator",
    "Chol"       : "Total cholesterol level",
    "TG"         : "Triglycerides level",
    "HDL"        : "High-density lipoprotein (good cholesterol)",
    "LDL"        : "Low-density lipoprotein (bad cholesterol)",
    "VLDL"       : "Very low-density lipoprotein",
    "BMI"        : "Body Mass Index",
    "CLASS"      : "Diabetes class: N=Non-Diabetic, P=Pre-Diabetic, Y=Diabetic",
}
for attr, desc in attr_desc.items():
    print(f"  {attr:12s}: {desc}")


# ─────────────────────────────────────────────
# STEP 0b — Duplicate Detection & Removal
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 0b: Duplicate Detection & Removal")
print("=" * 60)

n_duplicates = df.duplicated().sum()
print(f"Duplicate rows found: {n_duplicates}")
if n_duplicates > 0:
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"  -> Removed {n_duplicates} duplicate rows. New shape: {df.shape}")
else:
    print("  -> No duplicates found. Dataset is clean.")


# ─────────────────────────────────────────────
# STEP 1 — Missing Value Handling
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 1: Missing Value Handling")
print("=" * 60)

print("Missing values BEFORE cleaning:")
print(df.isnull().sum())

# Numerical columns filled with the column mean
numerical_cols = ['Urea', 'Cr', 'HbA1c', 'Chol', 'TG', 'HDL', 'LDL', 'VLDL', 'BMI', 'AGE']
for col in numerical_cols:
    if df[col].isnull().sum() > 0:
        mean_val = df[col].mean()
        df[col].fillna(mean_val, inplace=True)
        print(f"  -> Filled '{col}' missing values with mean: {mean_val:.2f}")

# Categorical columns filled with the most frequent value
categorical_cols = ['Gender', 'CLASS']
for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        mode_val = df[col].mode()[0]
        df[col].fillna(mode_val, inplace=True)
        print(f"  -> Filled '{col}' missing values with mode: {mode_val}")

print("\nMissing values AFTER cleaning:")
print(df.isnull().sum())


# ─────────────────────────────────────────────
# STEP 2 — Encoding Categorical Features
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Encoding Categorical Features")
print("=" * 60)

# Normalise gender labels (the raw data mixes 'F' and 'f')
df['Gender'] = df['Gender'].str.strip().str.upper()

print("Unique values in 'Gender':", df['Gender'].unique())
print("Unique values in 'CLASS' :", df['CLASS'].unique())

# Encode Gender: M/F -> numeric labels
le_gender = LabelEncoder()
df['Gender_encoded'] = le_gender.fit_transform(df['Gender'].str.strip())
print(f"\nGender encoding mapping: {dict(zip(le_gender.classes_, le_gender.transform(le_gender.classes_)))}")

# Encode CLASS: N/P/Y -> numeric labels
le_class = LabelEncoder()
df['CLASS_encoded'] = le_class.fit_transform(df['CLASS'].str.strip())
print(f"CLASS encoding mapping : {dict(zip(le_class.classes_, le_class.transform(le_class.classes_)))}")

print("\nAfter encoding - sample rows:")
print(df[['Gender', 'Gender_encoded', 'CLASS', 'CLASS_encoded']].head(8))


# ─────────────────────────────────────────────
# STEP 3 — Normalization using MinMaxScaler
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Normalization - MinMaxScaler")
print("=" * 60)

scaler = MinMaxScaler()

# Keep a copy of original values for comparison
df_before_norm = df[numerical_cols].copy()

df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

print("Numerical columns BEFORE normalization (min / max):")
for col in numerical_cols:
    print(f"  {col:6s}: min={df_before_norm[col].min():.2f}, max={df_before_norm[col].max():.2f}")

print("\nNumerical columns AFTER normalization (all values now in [0, 1]):")
for col in numerical_cols:
    print(f"  {col:6s}: min={df[col].min():.4f}, max={df[col].max():.4f}")


# ─────────────────────────────────────────────
# STEP 4 — Outlier Detection & Handling
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Outlier Detection - Boxplots")
print("=" * 60)

fig, axes = plt.subplots(2, 5, figsize=(20, 8))
fig.suptitle("Boxplots — Outlier Detection", fontsize=16, fontweight='bold')

for i, col in enumerate(numerical_cols):
    ax = axes[i // 5][i % 5]
    ax.boxplot(df[col], patch_artist=True,
               boxprops=dict(facecolor='lightblue', color='navy'),
               medianprops=dict(color='red', linewidth=2),
               flierprops=dict(marker='o', color='red', alpha=0.5))
    ax.set_title(col, fontsize=11, fontweight='bold')
    ax.set_ylabel("Normalized Value")

plt.tight_layout()
plt.savefig(f"{FIGURES_DIR}/boxplots_outlier_detection.png", dpi=150, bbox_inches='tight')
plt.show()
print("-> Saved: boxplots_outlier_detection.png")

# Count outliers per feature using IQR boundaries
print("\nOutlier count per feature (IQR method):")
for col in numerical_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"  {col:6s}: {len(outliers)} outliers  (lower={lower:.3f}, upper={upper:.3f})")

# Cap outliers to IQR boundaries (Winsorization)
print("\nCapping outliers using IQR Winsorization:")
for col in numerical_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    before = ((df[col] < lower) | (df[col] > upper)).sum()
    df[col] = df[col].clip(lower=lower, upper=upper)
    print(f"  {col:6s}: {before} values capped to [{lower:.3f}, {upper:.3f}]")
print("Outlier capping complete.")


# ─────────────────────────────────────────────
# STEP 5 — Outlier Visualization: Scatter Plots
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Outlier Detection - Scatter Plots")
print("=" * 60)

scatter_pairs = [
    ('AGE',   'HbA1c'),
    ('BMI',   'HbA1c'),
    ('Chol',  'LDL'),
    ('TG',    'VLDL'),
    ('HbA1c', 'BMI'),
    ('HDL',   'Chol'),
]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Scatter Plots — Feature Relationships by Class", fontsize=16, fontweight='bold')

colors = {'N': 'green', 'P': 'orange', 'Y': 'red'}
class_labels = df['CLASS'].str.strip()

for i, (x_col, y_col) in enumerate(scatter_pairs):
    ax = axes[i // 3][i % 3]
    for cls, color in colors.items():
        mask = class_labels == cls
        ax.scatter(df.loc[mask, x_col], df.loc[mask, y_col],
                   c=color, label=cls, alpha=0.5, s=20)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f"{x_col} vs {y_col}")
    ax.legend(title="CLASS", fontsize=8)

plt.tight_layout()
plt.savefig(f"{FIGURES_DIR}/scatter_outlier_detection.png", dpi=150, bbox_inches='tight')
plt.show()
print("-> Saved: scatter_outlier_detection.png")


# ─────────────────────────────────────────────
# STEP 6 — Correlation Heatmap
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: Correlation Analysis - Heatmap")
print("=" * 60)

corr_cols = numerical_cols + ['CLASS_encoded']
corr_matrix = df[corr_cols].corr()

plt.figure(figsize=(12, 9))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm',
            linewidths=0.5, square=True,
            annot_kws={"size": 9})
plt.title("Correlation Heatmap — Diabetes Dataset", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{FIGURES_DIR}/correlation_heatmap.png", dpi=150, bbox_inches='tight')
plt.show()
print("-> Saved: correlation_heatmap.png")

print("\nFeature correlations with CLASS (sorted):")
class_corr = corr_matrix['CLASS_encoded'].drop('CLASS_encoded').sort_values(ascending=False)
print(class_corr.to_string())


# ─────────────────────────────────────────────
# STEP 7 — EDA Visualizations
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: EDA Visualizations")
print("=" * 60)

# Class distribution
plt.figure(figsize=(7, 5))
class_counts = df['CLASS'].str.strip().value_counts()
bars = plt.bar(class_counts.index, class_counts.values,
               color=['green', 'orange', 'red'], edgecolor='black')
plt.title("Class Distribution (N=Non-Diabetic, P=Pre-Diabetic, Y=Diabetic)",
          fontsize=12, fontweight='bold')
plt.xlabel("Class")
plt.ylabel("Count")
for bar, count in zip(bars, class_counts.values):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
             str(count), ha='center', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{FIGURES_DIR}/class_distribution.png", dpi=150, bbox_inches='tight')
plt.show()
print("-> Saved: class_distribution.png")

# Gender vs Class
plt.figure(figsize=(8, 5))
gender_class = pd.crosstab(df['Gender'].str.strip(), df['CLASS'].str.strip())
gender_class.plot(kind='bar', color=['green', 'orange', 'red'],
                  edgecolor='black', figsize=(8, 5))
plt.title("Gender vs Class Distribution", fontsize=13, fontweight='bold')
plt.xlabel("Gender")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.legend(title="CLASS")
plt.tight_layout()
plt.savefig(f"{FIGURES_DIR}/gender_vs_class.png", dpi=150, bbox_inches='tight')
plt.show()
print("-> Saved: gender_vs_class.png")

# HbA1c distribution per class
plt.figure(figsize=(9, 5))
for cls, color in colors.items():
    mask = df['CLASS'].str.strip() == cls
    plt.hist(df.loc[mask, 'HbA1c'], bins=30, alpha=0.6,
             label=cls, color=color, edgecolor='black')
plt.title("HbA1c Distribution by Class", fontsize=13, fontweight='bold')
plt.xlabel("HbA1c (Normalized)")
plt.ylabel("Frequency")
plt.legend(title="CLASS")
plt.tight_layout()
plt.savefig(f"{FIGURES_DIR}/hba1c_distribution_by_class.png", dpi=150, bbox_inches='tight')
plt.show()
print("-> Saved: hba1c_distribution_by_class.png")

# Age-group analysis
# Reconstruct original AGE values from the normalized data
age_original = scaler.inverse_transform(df[numerical_cols])
age_idx = numerical_cols.index('AGE')
df['AGE_original'] = age_original[:, age_idx]

age_bins   = [0,  30,  45,  60, 200]
age_labels = ['Young\n(<30)', 'Middle\n(30-45)', 'Senior\n(45-60)', 'Elderly\n(>60)']
df['Age_Group'] = pd.cut(df['AGE_original'], bins=age_bins, labels=age_labels, right=False)

age_class = pd.crosstab(df['Age_Group'], df['CLASS'].str.strip())
age_class = age_class.reindex(columns=['N', 'P', 'Y'], fill_value=0)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle("Age-Group vs Diabetes Class Analysis", fontsize=15, fontweight='bold')

age_class.plot(kind='bar', color=['green', 'orange', 'red'],
               edgecolor='black', ax=axes[0])
axes[0].set_title("Count per Age Group", fontsize=12)
axes[0].set_xlabel("Age Group")
axes[0].set_ylabel("Count")
axes[0].tick_params(axis='x', rotation=0)
axes[0].legend(title="CLASS")

age_class_pct = age_class.div(age_class.sum(axis=1), axis=0) * 100
age_class_pct.plot(kind='bar', color=['green', 'orange', 'red'],
                   edgecolor='black', ax=axes[1])
axes[1].set_title("Class % per Age Group", fontsize=12)
axes[1].set_xlabel("Age Group")
axes[1].set_ylabel("Percentage (%)")
axes[1].tick_params(axis='x', rotation=0)
axes[1].legend(title="CLASS")

plt.tight_layout()
plt.savefig(f"{FIGURES_DIR}/age_group_vs_class.png", dpi=150, bbox_inches='tight')
plt.show()
print("-> Saved: age_group_vs_class.png")

print("\nAge-group diabetes percentage breakdown:")
print(age_class_pct.round(1).to_string())

young_diabetic_pct = age_class_pct.loc['Young\n(<30)', 'Y'] if 'Young\n(<30)' in age_class_pct.index else 0
print(f"\n  -> Young patients (<30) diagnosed as Diabetic (Y): {young_diabetic_pct:.1f}%")


# ─────────────────────────────────────────────
# STEP 8 — Save Cleaned Dataset
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 8: Save Preprocessed Dataset")
print("=" * 60)

df.to_csv(f"{DATA_DIR}/diabetes_preprocessed.csv", index=False)
print(f"-> Saved preprocessed dataset: {DATA_DIR}/diabetes_preprocessed.csv")

print("\n" + "=" * 60)
print("Phase 1 Complete.")
print("=" * 60)
print("""
Output files:
  output/data/diabetes_preprocessed.csv

  output/figures/boxplots_outlier_detection.png
  output/figures/scatter_outlier_detection.png
  output/figures/correlation_heatmap.png
  output/figures/class_distribution.png
  output/figures/gender_vs_class.png
  output/figures/hba1c_distribution_by_class.png
  output/figures/age_group_vs_class.png
""")