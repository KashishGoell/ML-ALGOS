import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Create ANN
ann = MLPClassifier(hidden_layer_sizes=(50,50),
                    max_iter=1000,
                    random_state=42)

# Train
ann.fit(X_train, y_train)

# Predict
y_pred = ann.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Loss Curve
plt.figure()
plt.plot(ann.loss_curve_)
plt.title("Loss Curve")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.show()

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.show()
