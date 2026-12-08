import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

# Create dataset (all lists must have the exact same length)
data = {
    "age": ["youth", "youth", "middle_aged", "senior", "senior", "middle_aged"],
    "income": ["high", "high", "high", "medium", "medium", "low"],
    "student_type": ["no", "no", "no", "no", "yes", "yes"],
    "credit_rating": ["fair", "excellent", "fair", "fair", "fair", "excellent"],
    "buy_laptop": ["no", "no", "yes", "yes", "yes", "no"]  # Added sample target values
}
df = pd.DataFrame(data)
print(df.head())
