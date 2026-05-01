import pandas as pd
import pickle
from sklearn.metrics import accuracy_score

# Load saved files
model = pickle.load(open("model.pkl", "rb"))
le = pickle.load(open("label_encode.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

# Load dataset
df = pd.read_csv("processed_data.csv")

# Split features & target
X = df.drop("label", axis=1)
y = df["label"]

# Encode target
y_encoded = le.transform(y)

# Apply same preprocessing
X = pd.get_dummies(X)
X = X.reindex(columns=columns, fill_value=0)

# Predict
y_pred = model.predict(X)

# -----------------------------
# COUNT RESULTS
# -----------------------------
total = len(y)
correct = (y_encoded == y_pred).sum()
incorrect = total - correct

accuracy = accuracy_score(y_encoded, y_pred) * 100

# -----------------------------
# PRINT RESULTS
# -----------------------------
print("\nModel Evaluation Summary:\n")
print(f"Total Samples   : {total}")
print(f"Correct Predictions : {correct}")
print(f"Incorrect Predictions : {incorrect}")
print(f"Accuracy        : {accuracy:.2f}%")