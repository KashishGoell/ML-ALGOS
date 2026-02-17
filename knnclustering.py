import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("\n==============================================")
print("        KNN CLASSIFICATION - TWO DATASETS")
print("==============================================\n")

# ==========================================================
# ===================== IRIS DATASET =======================
# ==========================================================

# ================= IRIS DATASET =================

print("----- IRIS DATASET -----\n")

iris = pd.read_csv("Iris.csv")

# Drop Id column (not useful)
iris.drop(columns=['Id'], inplace=True)

# Encode target column
label_encoder = LabelEncoder()
iris['Species'] = label_encoder.fit_transform(iris['Species'])

X_iris = iris.drop('Species', axis=1)
y_iris = iris['Species']

# Scale features
scaler = StandardScaler()
X_iris_scaled = scaler.fit_transform(X_iris)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_iris_scaled, y_iris, test_size=0.2, random_state=42
)

# KNN model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Predictions
y_pred = knn.predict(X_test)

print("IRIS Accuracy:", accuracy_score(y_test, y_pred))
print("\nIRIS Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nIRIS Classification Report:\n", classification_report(y_test, y_pred))

# ==========================================================
# ================= MALL CUSTOMER DATASET ==================
# ==========================================================

print("----- MALL CUSTOMER DATASET -----\n")

mall = pd.read_csv("Mall_Customers.csv")

# Select useful features
mall_features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
mall = mall[mall_features]

# Create classification label:
# High spender (1) if spending score > 50 else Low spender (0)
mall['Spender'] = np.where(mall['Spending Score (1-100)'] > 50, 1, 0)
X_mall = mall[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]
y_mall = mall['Spender']
# Scale features
X_mall_scaled = scaler.fit_transform(X_mall)
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_mall_scaled, y_mall, test_size=0.2, random_state=42
)
# KNN model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Predictions
y_pred = knn.predict(X_test)
print("MALL Accuracy:", accuracy_score(y_test, y_pred))
print("\nMALL Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nMALL Classification Report:\n", classification_report(y_test, y_pred))
print("\n==============================================")
print("         KNN ANALYSIS COMPLETE")
print("==============================================\n")
