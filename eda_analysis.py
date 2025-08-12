# eda_analysis.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set paths
DATA_PATH = os.path.join("data", "Book2.xlsx")
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load dataset
df = pd.read_excel(DATA_PATH)
print("Dataset loaded successfully!\n")

# Basic info
print(df.info())
print(df.describe(include='all'))

# Display missing data
missing = df.isnull().sum()
missing_percent = (missing / len(df)) * 100
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_percent})
print("\nMissing Data:\n", missing_df.sort_values(by='Missing %', ascending=False))

# Impute Payment_History (mode)
if 'Payment_History' in df.columns:
    mode_val = df['Payment_History'].mode()[0]
    df['Payment_History'].fillna(mode_val, inplace=True)

# Impute Credit_Utilization (median)
if 'Credit_Utilization' in df.columns:
    median_val = df['Credit_Utilization'].median()
    df['Credit_Utilization'].fillna(median_val, inplace=True)

# Generate synthetic income using normal distribution
if 'Income' in df.columns:
    mean_income = df['Income'].mean()
    std_income = df['Income'].std()
    missing_income_count = df['Income'].isnull().sum()
    synthetic_incomes = np.random.normal(loc=mean_income, scale=std_income, size=missing_income_count)
    df.loc[df['Income'].isnull(), 'Income'] = synthetic_incomes

# Save cleaned data
df.to_csv(os.path.join(OUTPUT_DIR, "geldium_cleaned.csv"), index=False)
print("\nCleaned data saved to 'output/geldium_cleaned.csv'.")

# Correlation Heatmap
corr = df.corr(numeric_only=True)
plt.figure(figsize=(10, 6))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"))
plt.close()

# Visualize Credit Utilization vs Delinquency
if 'Delinquent' in df.columns and 'Credit_Utilization' in df.columns:
    plt.figure()
    sns.boxplot(x='Delinquent', y='Credit_Utilization', data=df)
    plt.title("Credit Utilization vs Delinquency")
    plt.savefig(os.path.join(OUTPUT_DIR, "credit_utilization_vs_delinquency.png"))
    plt.close()

# Visualize Income vs Delinquency
if 'Delinquent' in df.columns and 'Income' in df.columns:
    plt.figure()
    sns.boxplot(x='Delinquent', y='Income', data=df)
    plt.title("Income vs Delinquency")
    plt.savefig(os.path.join(OUTPUT_DIR, "income_vs_delinquency.png"))
    plt.close()

# Visualize Payment History
if 'Payment_History' in df.columns:
    plt.figure()
    sns.countplot(x='Payment_History', hue='Delinquent', data=df)
    plt.title("Payment History Distribution")
    plt.savefig(os.path.join(OUTPUT_DIR, "payment_history_distribution.png"))
    plt.close()

print("EDA visualizations saved to 'output/' folder.")

