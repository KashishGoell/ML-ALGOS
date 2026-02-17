import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, KernelPCA
from mpl_toolkits.mplot3d import Axes3D

print("\n==============================================")
print("        PCA IMPLEMENTATION - WINE DATASET")
print("==============================================\n")

# ==========================================================
# LOAD DATA
# ==========================================================

df = pd.read_csv("wine-clustering.csv")

print("Dataset Shape:", df.shape)

# If dataset has target column like 'Wine' or 'Class'
if 'Wine' in df.columns:
    y = df['Wine']
    X = df.drop(columns=['Wine'])
elif 'Class' in df.columns:
    y = df['Class']
    X = df.drop(columns=['Class'])
else:
    X = df
    y = None

# ==========================================================
# STANDARDIZE DATA
# ==========================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================================
# 1️⃣ STANDARD PCA
# ==========================================================

pca = PCA()
X_pca = pca.fit_transform(X_scaled)

print("Explained Variance Ratio:\n", pca.explained_variance_ratio_)
print("\nTotal Explained Variance:", sum(pca.explained_variance_ratio_))

# ==========================================================
# 2️⃣ SCREE PLOT
# ==========================================================

plt.figure()
plt.plot(np.cumsum(pca.explained_variance_ratio_), marker='o')
plt.title("Cumulative Explained Variance")
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Variance")
plt.grid()
plt.show()

# ==========================================================
# 3️⃣ 2D PCA VISUALIZATION
# ==========================================================

pca_2 = PCA(n_components=2)
X_pca_2 = pca_2.fit_transform(X_scaled)

plt.figure()
plt.scatter(X_pca_2[:, 0], X_pca_2[:, 1])
plt.title("PCA - 2D Projection")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.show()

# ==========================================================
# 4️⃣ 3D PCA VISUALIZATION
# ==========================================================

pca_3 = PCA(n_components=3)
X_pca_3 = pca_3.fit_transform(X_scaled)

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X_pca_3[:, 0], X_pca_3[:, 1], X_pca_3[:, 2])
ax.set_title("PCA - 3D Projection")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")
plt.show()

# ==========================================================
# 5️⃣ KERNEL PCA (Non-Linear PCA)
# ==========================================================

kpca = KernelPCA(n_components=2, kernel='rbf')
X_kpca = kpca.fit_transform(X_scaled)

plt.figure()
plt.scatter(X_kpca[:, 0], X_kpca[:, 1])
plt.title("Kernel PCA (RBF Kernel)")
plt.xlabel("KPCA Component 1")
plt.ylabel("KPCA Component 2")
plt.show()

print("\n==============================================")
print("         PCA ANALYSIS COMPLETE")
print("==============================================\n")
