import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


st.set_page_config(page_title="Random Forest Demo", layout="wide")
st.title("Random Forest Loan Status Demo")

DATA = {
    "income": [5, 4, 6, 7, 8, 1, 9, 5, 3, 4],
    "creditscore": [720, 710, 650, 640, 780, 690, 701, 720, 697, 700],
    "loanamount": [10, 8, 15, 5, 7, 8, 9, 10, 20, 16],
    "employment": [
        "salaried", "self-emp", "employed", "salaried",
        "self-emp", "employed", "salaried", "self-emp",
        "employed", "salaried",
    ],
    "loanstatus": [
        "no", "yes", "no", "no", "yes",
        "no", "no", "yes", "no", "no",
    ],
}


df = pd.DataFrame(DATA)
le = LabelEncoder()
df["employment"] = le.fit_transform(df["employment"])
df["loanstatus"] = le.fit_transform(df["loanstatus"])

X = df.drop("loanstatus", axis=1)
y = df["loanstatus"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

st.subheader("Dataset")
st.dataframe(df)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Actual values")
    st.write(y_test.values.tolist())
with col2:
    st.subheader("Predicted values")
    st.write(y_pred.tolist())

st.subheader("Confusion matrix")
st.write(confusion_matrix(y_test, y_pred))

st.subheader("Classification report")
report = classification_report(y_test, y_pred, zero_division=0)
st.text(report)
