"""
K-Means clustering implemented from scratch (no scikit-learn).

Coursework example — Konsep Data Mining (Data Mining Concepts),
Universitas Battuta.

Data: 6 customers described by 2 features (x, y).
Initial centroids: D1 = (1, 1) and D4 = (5, 7), k = 2.

Expected result (converges at iteration 2):
    Cluster 1 = {D1, D2, D3}
    Cluster 2 = {D4, D5, D6}

Note: at iteration 1, D3 is exactly equidistant to both centroids
(sqrt(13) to each). Ties are resolved to the lowest cluster number.
"""

import math

# --- Data -----------------------------------------------------------------
# Each point: name -> (x, y)
DATA = {
    "D1": (1, 1),
    "D2": (2, 1),
    "D3": (3, 4),
    "D4": (5, 7),
    "D5": (6, 8),
    "D6": (7, 7),
}

INITIAL_CENTROIDS = [(1, 1), (5, 7)]  # D1 and D4


def euclidean(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def assign(data, centroids):
    """Assign each point to the nearest centroid (ties -> lowest index)."""
    clusters = [[] for _ in centroids]
    for name, point in data.items():
        distances = [euclidean(point, c) for c in centroids]
        nearest = min(range(len(centroids)), key=lambda i: distances[i])
        clusters[nearest].append(name)
    return clusters


def recompute(data, clusters):
    """New centroid = mean of the points in each cluster."""
    centroids = []
    for members in clusters:
        xs = [data[m][0] for m in members]
        ys = [data[m][1] for m in members]
        centroids.append((sum(xs) / len(xs), sum(ys) / len(ys)))
    return centroids


def kmeans(data, centroids, max_iter=100):
    for iteration in range(1, max_iter + 1):
        clusters = assign(data, centroids)
        print(f"Iteration {iteration}")
        print(f"  Centroids: {[(round(x, 3), round(y, 3)) for x, y in centroids]}")
        for i, members in enumerate(clusters, start=1):
            print(f"  Cluster {i}: {sorted(members)}")

        new_centroids = recompute(data, clusters)
        if new_centroids == centroids:
            print(f"Converged at iteration {iteration}.")
            return clusters
        centroids = new_centroids
    return clusters


if __name__ == "__main__":
    result = kmeans(DATA, INITIAL_CENTROIDS)
    print("\nFinal clusters:")
    for i, members in enumerate(result, start=1):
        print(f"  Cluster {i} = {{{', '.join(sorted(members))}}}")
