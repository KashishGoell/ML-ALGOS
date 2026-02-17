import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA

print("\n==============================================")
print("        HIERARCHICAL CLUSTERING (HCM)")
print("==============================================\n")

# ==========================================================
# ======================= IRIS DATASET =====================
# ==========================================================

print("----- IRIS DATASET -----\n")

iris = pd.read_csv("Iris.csv")

# Drop Id if exists
if 'Id' in iris.columns:
    iris.drop(columns=['Id'], inplace=True)

# Use numerical features only
X_iris = iris.drop(columns=['Species'])

# Scale features
scaler = StandardScaler()
X_iris_scaled = scaler.fit_transform(X_iris)

# Dendrogram
plt.figure(figsize=(8, 5))
linked = linkage(X_iris_scaled, method='ward')
dendrogram(linked)
plt.title("Dendrogram - Iris Dataset")
plt.xlabel("Data Points")
plt.ylabel("Euclidean Distance")
plt.show()

# Apply Agglomerative Clustering
hcm = AgglomerativeClustering(n_clusters=3, linkage='ward')
cluster_labels = hcm.fit_predict(X_iris_scaled)

print("Cluster Labels (First 10):", cluster_labels[:10])

# Silhouette Score
sil_score = silhouette_score(X_iris_scaled, cluster_labels)
print("Silhouette Score:", sil_score)

# PCA Visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_iris_scaled)

plt.figure()
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels)
plt.title("Hierarchical Clustering - Iris")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.show()

print("\n==============================================\n")


# ==========================================================
# ================== MALL CUSTOMER DATASET =================
# ==========================================================

print("----- MALL CUSTOMER DATASET -----\n")

mall = pd.read_csv("Mall_Customers.csv")

# Select features
X_mall = mall[['Annual Income (k$)', 'Spending Score (1-100)']]

# Scale features
X_mall_scaled = scaler.fit_transform(X_mall)

# Dendrogram
plt.figure(figsize=(8, 5))
linked_mall = linkage(X_mall_scaled, method='ward')
dendrogram(linked_mall)
plt.title("Dendrogram - Mall Customers")
plt.xlabel("Data Points")
plt.ylabel("Euclidean Distance")
plt.show()

# Apply Agglomerative Clustering
hcm_mall = AgglomerativeClustering(n_clusters=3, linkage='ward')
cluster_labels_mall = hcm_mall.fit_predict(X_mall_scaled)

print("Cluster Labels (First 10):", cluster_labels_mall[:10])

# Silhouette Score
sil_score_mall = silhouette_score(X_mall_scaled, cluster_labels_mall)
print("Silhouette Score:", sil_score_mall)

# Plot clusters
plt.figure()
plt.scatter(X_mall_scaled[:, 0], X_mall_scaled[:, 1], c=cluster_labels_mall)
plt.title("Hierarchical Clustering - Mall Customers")
plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.show()

print("\n==============================================")
print("       HIERARCHICAL CLUSTERING COMPLETE")
print("==============================================\n")
