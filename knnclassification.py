import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler

print("\n======================================")
print("        TITANIC KNN CLASSIFIER")
print("======================================\n")

# ======================================
# 1. LOAD DATASET
# ======================================

df = pd.read_csv("trainclssification.csv")

print("Dataset Shape:", df.shape)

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
# 4. FEATURE SCALING (IMPORTANT FOR KNN)
# ======================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ======================================
# 5. TRAIN-TEST SPLIT
# ======================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ======================================
# 6. KNN MODEL
# ======================================

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# ======================================
# 7. PREDICTIONS
# ======================================

y_pred = knn.predict(X_test)

# ======================================
# 8. EVALUATION
# ======================================

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\n======================================")
print("         KNN COMPLETE")
print("======================================")
