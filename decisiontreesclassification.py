import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

print("\n======================================")
print("   TITANIC DECISION TREE CLASSIFIER")
print("======================================\n")

# ======================================
# 1. LOAD DATASET
# ======================================

df = pd.read_csv("trainclssification.csv")

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:\n", df.head())

# ======================================
# 2. DATA PREPROCESSING
# ======================================

# Drop unnecessary columns
df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], inplace=True, errors='ignore')

# Fill missing values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Encode categorical variables
label_encoder = LabelEncoder()

df['Sex'] = label_encoder.fit_transform(df['Sex'])
df['Embarked'] = label_encoder.fit_transform(df['Embarked'])

# ======================================
# 3. DEFINE FEATURES & TARGET
# ======================================

X = df.drop('Survived', axis=1)
y = df['Survived']

# ======================================
# 4. TRAIN-TEST SPLIT
# ======================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================================
# 5. DECISION TREE MODEL
# ======================================

model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

# ======================================
# 6. PREDICTIONS
# ======================================

y_pred = model.predict(X_test)

# ======================================
# 7. EVALUATION
# ======================================

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ======================================
# 8. FEATURE IMPORTANCE
# ======================================

feature_importance = pd.Series(model.feature_importances_, index=X.columns)
feature_importance.sort_values().plot(kind='barh')
plt.title("Feature Importance (Decision Tree)")
plt.show()

print("\n======================================")
print("      CLASSIFICATION COMPLETE")
print("======================================")
