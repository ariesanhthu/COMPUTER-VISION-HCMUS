"""
Export charts from statistics analysis to 23127266_report/img/chart/ for LaTeX report.
Run this script from project root (BT2) after running statistics.ipynb to load data,
or run the full pipeline below.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from skimage.feature import hog
from skimage.transform import resize
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import linkage, dendrogram
from tensorflow.keras.datasets import mnist, fashion_mnist
import medmnist
from medmnist import INFO

sns.set_style("whitegrid")
CHART_DIR = "23127266_report/img/chart"
os.makedirs(CHART_DIR, exist_ok=True)

def preprocess(X):
    out = []
    for img in X:
        if img.ndim == 3:
            img = img[:, :, 0]
        img = resize(img, (28, 28))
        img = img.astype("float32") / 255.0
        out.append(img)
    return np.array(out)

def extract_hog(X):
    return np.array([hog(img, orientations=9, pixels_per_cell=(8, 8),
                        cells_per_block=(2, 2), block_norm='L2') for img in X])

print("Loading...")
(X_mnist, y_mnist), _ = mnist.load_data()
(X_fashion, y_fashion), _ = fashion_mnist.load_data()
data_flag = "chestmnist"
info = INFO[data_flag]
chest_dataset = getattr(medmnist, info["python_class"])(split="train", download=True)
X_chest, y_chest_multi = chest_dataset.imgs, chest_dataset.labels
y_chest = np.argmax(y_chest_multi, axis=1)

print("Preprocessing & HOG...")
X_mnist = preprocess(X_mnist)
X_fashion = preprocess(X_fashion)
X_chest = preprocess(X_chest)
hog_mnist = extract_hog(X_mnist)
hog_fashion = extract_hog(X_fashion)
hog_chest = extract_hog(X_chest)
scaler = StandardScaler()
hog_mnist = scaler.fit_transform(hog_mnist)
hog_fashion = scaler.fit_transform(hog_fashion)
hog_chest = scaler.fit_transform(hog_chest)

# Class distribution
for y, name, fname in [(y_mnist, "MNIST", "class_dist_mnist"),
                       (y_fashion, "FashionMNIST", "class_dist_fashion"),
                       (y_chest, "ChestMNIST", "class_dist_chest")]:
    plt.figure(figsize=(6, 4))
    sns.countplot(x=np.array(y))
    plt.title(f"{name} class distribution")
    plt.savefig(f"{CHART_DIR}/{fname}.png", dpi=150, bbox_inches="tight")
    plt.close()

# Centroid distance heatmap
def save_centroid(X, y, title, fname):
    classes = np.unique(y)
    centroids = np.array([X[y == c].mean(axis=0) for c in classes])
    dist = cdist(centroids, centroids)
    plt.figure(figsize=(6, 5))
    sns.heatmap(dist, annot=False, cmap="viridis")
    plt.title(title)
    plt.savefig(f"{CHART_DIR}/{fname}.png", dpi=150, bbox_inches="tight")
    plt.close()

save_centroid(hog_mnist, y_mnist, "MNIST centroid distance", "centroid_dist_mnist")
save_centroid(hog_fashion, y_fashion, "Fashion centroid distance", "centroid_dist_fashion")
save_centroid(hog_chest, y_chest, "ChestMNIST centroid distance", "centroid_dist_chest")

# PCA
np.random.seed(42)
def save_pca(X, y, title, fname, n=3000):
    idx = np.random.choice(len(X), min(n, len(X)), replace=False)
    X_s, y_s = X[idx], y[idx]
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_s)
    import pandas as pd
    df = pd.DataFrame({"PC1": X_pca[:, 0], "PC2": X_pca[:, 1], "class": y_s})
    plt.figure(figsize=(6, 5))
    sns.scatterplot(data=df, x="PC1", y="PC2", hue="class", s=20, legend=False)
    plt.title(title)
    plt.savefig(f"{CHART_DIR}/{fname}.png", dpi=150, bbox_inches="tight")
    plt.close()

save_pca(hog_mnist, y_mnist, "MNIST PCA", "pca_mnist")
save_pca(hog_fashion, y_fashion, "FashionMNIST PCA", "pca_fashion")
save_pca(hog_chest, y_chest, "ChestMNIST PCA", "pca_chest")

# Dendrogram
def save_dendro(X, title, fname, n=1000):
    idx = np.random.choice(len(X), min(n, len(X)), replace=False)
    Z = linkage(X[idx], method="ward")
    plt.figure(figsize=(8, 4))
    dendrogram(Z, truncate_mode="lastp", p=30)
    plt.title(title)
    plt.savefig(f"{CHART_DIR}/{fname}.png", dpi=150, bbox_inches="tight")
    plt.close()

np.random.seed(42)
save_dendro(hog_mnist, "MNIST hierarchical clustering", "dendrogram_mnist")
save_dendro(hog_fashion, "Fashion hierarchical clustering", "dendrogram_fashion")
save_dendro(hog_chest, "Chest hierarchical clustering", "dendrogram_chest")

print(f"Charts saved to {CHART_DIR}/")
