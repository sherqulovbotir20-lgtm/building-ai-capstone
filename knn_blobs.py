"""k-NN (k=3) with majority voting on scaled make_blobs data."""

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

K = 3
SEED = 42


def load_data(n_samples=200, centers=3, cluster_std=2.0, seed=SEED):
    """Create blobs, split them, and scale using training statistics only."""
    x, y = make_blobs(n_samples=n_samples, centers=centers,
                      cluster_std=cluster_std, random_state=seed)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, random_state=seed)
    scaler = MinMaxScaler().fit(x_train)
    return scaler.transform(x_train), scaler.transform(x_test), y_train, y_test


def predict_knn(x_train, y_train, x_test, k=K):
    """Predict labels by majority vote among the k nearest neighbors.

    A tied vote goes to the smallest class label.
    """
    differences = x_test[:, np.newaxis, :] - x_train[np.newaxis, :, :]
    distances = np.linalg.norm(differences, axis=2)
    neighbors = np.argsort(distances, axis=1)[:, :k]
    return np.array([np.bincount(y_train[row]).argmax() for row in neighbors])


def main():
    x_train, x_test, y_train, y_test = load_data()
    accuracy = np.mean(predict_knn(x_train, y_train, x_test) == y_test)
    print(f"make_blobs, k={K}: test accuracy = {accuracy:.3f}")


if __name__ == "__main__":
    main()
