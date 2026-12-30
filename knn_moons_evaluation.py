"""Compare train and test accuracy of k-NN on make_moons for several k."""

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

K_VALUES = (1, 5, 15, 42, 133)
SEED = 42


def evaluate(k_values=K_VALUES, seed=SEED):
    """Return {k: (train_accuracy, test_accuracy)}."""
    x, y = make_moons(n_samples=500, noise=0.3, random_state=seed)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, random_state=seed)
    results = {}
    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k).fit(x_train, y_train)
        results[k] = (model.score(x_train, y_train),
                      model.score(x_test, y_test))
    return results


def main():
    print("  k  train   test")
    for k, (train_acc, test_acc) in evaluate().items():
        print(f"{k:>3}  {train_acc:.3f}  {test_acc:.3f}")


if __name__ == "__main__":
    main()
