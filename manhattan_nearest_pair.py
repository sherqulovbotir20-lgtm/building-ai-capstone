"""Find the two closest rows of a data set using Manhattan (L1) distance."""

import numpy as np

# Small illustrative data set.
DATA = np.array([
    [1, 1, 3, 1],
    [5, 0, 0, 2],
    [1, 2, 3, 1],
    [8, 7, 1, 0],
    [4, 4, 4, 4],
])


def pairwise_manhattan(data):
    """Return the L1 distance matrix with the diagonal set to infinity."""
    data = np.asarray(data, dtype=float)
    distances = np.sum(np.abs(data[:, np.newaxis, :] - data[np.newaxis, :, :]),
                       axis=2)
    np.fill_diagonal(distances, np.inf)  # a row must not match itself
    return distances


def nearest_pair(data):
    """Return the indices (i, j) of the two closest rows."""
    distances = pairwise_manhattan(data)
    i, j = np.unravel_index(np.argmin(distances), distances.shape)
    return int(i), int(j)


def main():
    i, j = nearest_pair(DATA)
    distance = pairwise_manhattan(DATA)[i, j]
    print(f"Nearest rows: {i} and {j} (L1 distance = {distance:.0f})")


if __name__ == "__main__":
    main()
