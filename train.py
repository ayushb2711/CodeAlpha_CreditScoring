import pandas as pd

# Load Dataset
df = pd.read_csv("dataset/train.csv", low_memory=False)

# Shape
print("Dataset Shape:", df.shape)

# First 5 Rows
print("\nFirst 5 Rows:")
print(df.head())

# Dataset Information
print("\nDataset Info:")
print(df.info())

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove unnecessary columns
columns_to_drop = [
    "ID",
    "Customer_ID",
    "Name",
    "SSN",
    "Month",
    "Type_of_Loan"
]

df.drop(columns=columns_to_drop, inplace=True)

print("\nNew Shape:", df.shape)
print("\nRemaining Columns:")
print(df.columns)

import numpy as np

# Replace '_' with NaN
df.replace("_", np.nan, inplace=True)

# Convert columns to numeric
numeric_columns = [
    "Age",
    "Annual_Income",
    "Num_of_Loan",
    "Num_of_Delayed_Payment",
    "Changed_Credit_Limit",
    "Outstanding_Debt",
    "Amount_invested_monthly",
    "Monthly_Balance"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Fill missing values
for col in df.columns:
    if df[col].dtype == "object":
        df[col] =df[col].fillna(df[col].mode()[0])
    else:
        df[col] =df[col].fillna(df[col].median())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

from sklearn.preprocessing import LabelEncoder

# Encode categorical columns
label_encoder = LabelEncoder()

categorical_columns = df.select_dtypes(include="object").columns

for col in categorical_columns:
    df[col] = label_encoder.fit_transform(df[col])

print("\nDataset after Encoding:")
print(df.head())

print("\nData Types:")
print(df.dtypes)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Fix invalid Age values
df.loc[(df["Age"] < 18) | (df["Age"] > 100), "Age"] = df["Age"].median()

# Features and Target
X = df.drop("Credit_Score", axis=1)
y = df["Credit_Score"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

print("\nModel Accuracies:\n")

best_model = None
best_accuracy = 0

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"{name}: {accuracy:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model

print(f"\nBest Model: {best_model.__class__.__name__}")
print(f"Best Accuracy: {best_accuracy:.4f}")

from sklearn.metrics import classification_report, confusion_matrix

# Predict using the best model
y_pred = best_model.predict(X_test)

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

import joblib

# Save model and scaler
joblib.dump(best_model, "model/best_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("\nBest model and scaler saved successfully!")

import matplotlib.pyplot as plt

# Accuracy Comparison
model_names = ["Logistic Regression", "Decision Tree", "Random Forest"]
accuracies = [0.6091, 0.6808, 0.7812]

plt.figure(figsize=(6,4))
plt.bar(model_names, accuracies)
plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.savefig("results/accuracy_comparison.png")
plt.close()

print("Accuracy comparison graph saved!")

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Confusion Matrix Heatmap
disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(y_test, y_pred))

plt.figure(figsize=(6, 6))
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")

plt.savefig("results/confusion_matrix.png")
plt.close()

print("Confusion matrix saved!")