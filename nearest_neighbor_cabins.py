"""1-nearest-neighbor price prediction for cabins (Euclidean distance)."""

import numpy as np

# Features: size (m^2), sauna size (m^2), distance to water (m),
# indoor bathrooms, distance to nearest neighbor (m).
X_TRAIN = np.array([
    [25, 2, 50, 1, 500],
    [39, 3, 10, 1, 1000],
    [82, 5, 20, 2, 120],
    [130, 6, 10, 2, 600],
])
Y_TRAIN = np.array([127900, 222100, 268000, 460700])  # prices in EUR
X_TEST = np.array([
    [115, 6, 10, 1, 560],
    [13, 2, 13, 1, 1000],
])


def euclidean_distances(x_train, x_test):
    """Return a (n_test, n_train) matrix of Euclidean distances."""
    differences = x_test[:, np.newaxis, :] - x_train[np.newaxis, :, :]
    return np.sqrt(np.sum(differences ** 2, axis=2))


def predict_1nn(x_train, y_train, x_test):
    """Give each test cabin the price of its closest training cabin."""
    nearest = np.argmin(euclidean_distances(x_train, x_test), axis=1)
    return y_train[nearest]


def main():
    predictions = predict_1nn(X_TRAIN, Y_TRAIN, X_TEST)
    for features, price in zip(X_TEST, predictions):
        print(f"Cabin {features.tolist()} -> {price} EUR")


if __name__ == "__main__":
    main()
