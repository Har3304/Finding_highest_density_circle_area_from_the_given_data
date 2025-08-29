import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from numba import njit


df = pd.read_csv('Country-data.csv')
df = df.select_dtypes(exclude=['object'])

pca = PCA(n_components=2, random_state=42)
X = pca.fit_transform(df)
x_min, x_max = X[:, 0].min(), X[:, 0].max()
y_min, y_max = X[:, 1].min(), X[:, 1].max()
r_max = ((x_max - x_min)**2 + (y_max - y_min)**2)**0.5

radii = np.arange(int(r_max / 10), int(r_max), 10)

@njit
def compute_density_and_counts(X, point, radii):
    densities = np.zeros(len(radii))
    counts = np.zeros(len(radii))
    areas = np.pi * (radii ** 2)

    for i in range(len(radii)):
        r = radii[i]
        count = 0
        for j in range(X.shape[0]):
            dist = np.sqrt((point[0] - X[j, 0]) ** 2 + (point[1] - X[j, 1]) ** 2)
            if dist <= r:
                count += 1
        densities[i] = count / areas[i]
        counts[i] = count
    return densities, areas, counts

clts_centers = {
    'center_cord': [],
    'radious': [],
    'density': [],
    'area': [],
    'list_of_points': [],
    'number_of_points': []
}

for i in range(X.shape[0]):
    point = X[i]
    densities, areas, counts = compute_density_and_counts(X, point, radii)
    max_idx = np.argmax(densities)

    r = radii[max_idx]
    clts_group = [X[j] for j in range(X.shape[0]) if np.linalg.norm(X[j] - point) <= r]

    clts_centers['center_cord'].append(point)
    clts_centers['density'].append(densities[max_idx])
    clts_centers['area'].append(areas[max_idx])
    clts_centers['radious'].append(r)
    clts_centers['list_of_points'].append(clts_group)
    clts_centers['number_of_points'].append(int(counts[max_idx]))

best_density_cluster = pd.DataFrame(clts_centers)

max_index = best_density_cluster['density'].idxmax()
print(best_density_cluster.iloc[max_index])

plt.subplot(1,2,1)
plt.scatter(X[:,0], X[:,1])

plt.subplot(1,2,2)

densest_points = np.array(best_density_cluster.iloc[max_index]['list_of_points'])
densest_center = best_density_cluster.iloc[max_index]['center_cord']
densest_radius = best_density_cluster.iloc[max_index]['radious']


plt.scatter(X[:, 0], X[:, 1], c='lightgray', s=10, label='All Data')

plt.scatter(densest_points[:, 0], densest_points[:, 1], c='blue', s=20, label='Densest Cluster')

plt.scatter(densest_center[0], densest_center[1], c='red', s=100, marker='X', label='Center')

circle = patches.Circle((densest_center[0], densest_center[1]), densest_radius,
                        edgecolor='red', facecolor='none', linestyle='--', linewidth=2, label='Cluster Radius')
plt.gca().add_patch(circle)

plt.title("PCA Projection with Densest Cluster Highlighted")
plt.xlabel("PCA-1")
plt.ylabel("PCA-2")
plt.legend()
plt.grid(True)
plt.axis('equal')  # maintain aspect ratio so the circle is not distorted
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 8))


plt.scatter(densest_points[:, 0], densest_points[:, 1], c='blue', s=20, label='Densest Cluster')

plt.scatter(densest_center[0], densest_center[1], c='red', s=100, marker='X', label='Center')

circle = patches.Circle((densest_center[0], densest_center[1]), densest_radius,
                        edgecolor='red', facecolor='none', linestyle='--', linewidth=2, label='Cluster Radius')
plt.gca().add_patch(circle)

plt.title("PCA Projection with Densest Cluster Highlighted")
plt.xlabel("PCA-1")
plt.ylabel("PCA-2")
plt.legend()
plt.grid(True)
plt.axis('equal') 
plt.tight_layout()
plt.show()