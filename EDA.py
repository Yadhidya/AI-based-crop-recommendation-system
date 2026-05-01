import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("Crop_recommendation.csv")

print("Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())

print("\nInfo:\n")
print(df.info())

print("\nSummary:\n")
print(df.describe())

# -----------------------------
# MISSING & DUPLICATES
# -----------------------------
print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())

# -----------------------------
# NUMERICAL DISTRIBUTION (Histograms)
# -----------------------------
for col in df.drop("label", axis=1).columns:
    plt.figure()
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.show()

# -----------------------------
# CATEGORICAL DISTRIBUTION (Pie Chart)
# -----------------------------
plt.figure(figsize=(10,8))
counts = df["label"].value_counts()

plt.pie(
    counts,
    labels=counts.index,
    autopct='%1.1f%%',
    startangle=140
)

plt.title("Crop Distribution")
plt.show()

# -----------------------------
# CORRELATION HEATMAP
# -----------------------------
plt.figure(figsize=(10,6))
sns.heatmap(df.select_dtypes(include='number').corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------

def feature_engineer(df):
    df = df.copy()

    # 1. Average of nutrients
    df['NPK'] = (df['N'] + df['P'] + df['K']) / 3

    # 2. Temperature-Humidity Index
    df['THI'] = df['temperature'] * df['humidity'] / 100

    # 3. Rainfall category
    df['rainfall_level'] = pd.cut(
        df['rainfall'],
        bins=[0, 50, 100, 200, 300],
        labels=['Low', 'Medium', 'High', 'Very High']
    )

    # 4. pH category
    def ph_category(p):
        if p < 5.5:
            return 'Acidic'
        elif p <= 7.5:
            return 'Neutral'
        else:
            return 'Alkaline'

    df['ph_category'] = df['ph'].apply(ph_category)

    # 5. Interaction features
    df['temp_rain'] = df['temperature'] * df['rainfall']
    df['ph_rain'] = df['ph'] * df['rainfall']

    return df


# Apply feature engineering
df = feature_engineer(df)

# Check new columns
print("\nAfter Feature Engineering:\n")
print(df.head())
print("\nNew Columns:\n", df.columns)
df.to_csv("processed_data.csv", index=False)