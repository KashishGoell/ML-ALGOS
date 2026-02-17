import numpy as np
import pandas as pd
import skfuzzy as fuzz
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

print("\n==============================================")
print("        COMPLETE FUZZY C-MEANS CLUSTERING")
print("==============================================\n")

# ==========================================================
# ======================= IRIS DATASET =====================
# ==========================================================

print("----- IRIS DATASET -----\n")

iris = pd.read_csv("Iris.csv")

# Drop Id column if exists
if 'Id' in iris.columns:
    iris.drop(columns=['Id'], inplace=True)

# Separate features (ignore labels for clustering)
X_iris = iris.drop(columns=['Species'])

# Scale features
scaler = StandardScaler()
X_iris_scaled = scaler.fit_transform(X_iris)

# Transpose (required by skfuzzy)
data = X_iris_scaled.T

# Apply Fuzzy C-Means
cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
    data, c=3, m=2, error=0.005, maxiter=1000
)

# Convert to hard clusters
cluster_labels = np.argmax(u, axis=0)

print("Cluster Centers:\n", cntr)
print("\nMembership Matrix Shape:", u.shape)
print("Fuzzy Partition Coefficient (FPC):", fpc)

# Silhouette Score
sil_score = silhouette_score(X_iris_scaled, cluster_labels)
print("Silhouette Score:", sil_score)

# PCA for 2D Visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_iris_scaled)

plt.figure()
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels)
plt.title("Fuzzy C-Means Clustering - Iris")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.show()


print("\n==============================================\n")


# ==========================================================
# ================== MALL CUSTOMER DATASET =================
# ==========================================================

print("----- MALL CUSTOMER DATASET -----\n")

mall = pd.read_csv("Mall_Customers.csv")

# Select important features
X_mall = mall[['Annual Income (k$)', 'Spending Score (1-100)']]

# Scale features
X_mall_scaled = scaler.fit_transform(X_mall)

# Transpose
data_mall = X_mall_scaled.T

# Apply FCM
cntr_mall, u_mall, u0, d, jm, p, fpc_mall = fuzz.cluster.cmeans(
    data_mall, c=3, m=2, error=0.005, maxiter=1000
)

cluster_labels_mall = np.argmax(u_mall, axis=0)

print("Cluster Centers:\n", cntr_mall)
print("\nMembership Matrix Shape:", u_mall.shape)
print("Fuzzy Partition Coefficient (FPC):", fpc_mall)

# Silhouette Score
sil_score_mall = silhouette_score(X_mall_scaled, cluster_labels_mall)
print("Silhouette Score:", sil_score_mall)

# Plot clusters
plt.figure()
plt.scatter(X_mall_scaled[:, 0], X_mall_scaled[:, 1], c=cluster_labels_mall)
plt.title("Fuzzy C-Means Clustering - Mall Customers")
plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.show()


print("\n==============================================")
print("       FUZZY CLUSTERING COMPLETE")
print("==============================================\n")
