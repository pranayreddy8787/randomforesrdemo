
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

# Step 1: Create dataset
data = {
    "income": [5, 4, 6, 7, 8, 1, 9, 5, 3, 4],
    "creditscore": [720, 710, 650, 640, 780, 690, 701, 720, 697, 700],
    "loanamount": [10, 8, 15, 5, 7, 8, 9, 10, 20, 16],
    "employment": [
        "salaried", "self-emp", "employed", "salaried",
        "self-emp", "employed", "salaried", "self-emp",
        "employed", "salaried"
    ],
    "loanstatus": [
        "no", "yes", "no", "no", "yes",
        "no", "no", "yes", "no", "no"
    ]
}

# Step 2: Convert dictionary into DataFrame
df = pd.DataFrame(data)
# Step 3: Encode categorical data 

le = LabelEncoder()
df["employment"] = le.fit_transform(df["employment"])
df["loanstatus"] = le.fit_transform(df["loanstatus"])
print(df)

# Step 4: Separate input and output
X = df.drop("loanstatus", axis=1)
y = df["loanstatus"]

print(X)
print(y)




# Step 5: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)

# Step 6: Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Step 7: Train model
model.fit(X_train, y_train)

# Step 8: Predict results
y_pred = model.predict(X_test)

# Step 9: Display results
print("Dataset:")
print(df)

print("\nActual Values:")
print(y_test.values)

print("\nPredicted Values:")
print(y_pred)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))
