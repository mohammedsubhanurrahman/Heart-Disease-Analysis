# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
data = pd.read_csv("heart.csv")

# Display first rows
print("Dataset Preview:")
print(data.head())

# Dataset information
print("\nDataset Info:")
print(data.info())

# Statistical summary
print("\nStatistical Summary:")
print(data.describe())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# -----------------------------
# DATA VISUALIZATION
# -----------------------------

# Count plot of heart disease
plt.figure(figsize=(6,4))
sns.countplot(x='target', data=data)
plt.title("Heart Disease Count")
plt.show()

# Correlation heatmap
plt.figure(figsize=(12,8))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

# Age distribution
plt.figure(figsize=(6,4))
sns.histplot(data['age'], bins=20, kde=True)
plt.title("Age Distribution")
plt.show()

# Cholesterol vs Heart Disease
plt.figure(figsize=(6,4))
sns.boxplot(x='target', y='chol', data=data)
plt.title("Cholesterol vs Heart Disease")
plt.show()

# -----------------------------
# MACHINE LEARNING MODEL
# -----------------------------

# Features and target
X = data.drop("target", axis=1)
y = data["target"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------
# PREDICT NEW PATIENT RISK
# -----------------------------

sample_patient = np.array([[52,1,2,130,250,0,1,187,0,1.2,2,0,2]])

sample_patient = scaler.transform(sample_patient)

prediction = model.predict(sample_patient)

if prediction[0] == 1:
    print("\nPatient has HIGH risk of Heart Disease")
else:
    print("\nPatient has LOW risk of Heart Disease")
    