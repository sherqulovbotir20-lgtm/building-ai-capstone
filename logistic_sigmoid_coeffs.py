"""Compare three logistic regression coefficient vectors on one input."""

import numpy as np

X = np.array([4, 3, 0])
COEFFICIENTS = {
    "c1": np.array([-0.5, 0.1, 0.08]),
    "c2": np.array([-0.2, 0.2, 0.31]),
    "c3": np.array([0.5, -0.1, 2.53]),
}


def sigmoid(z):
    """Map any real number to the interval (0, 1)."""
    return 1.0 / (1.0 + np.exp(-z))


def evaluate(x=X, coefficients=COEFFICIENTS):
    """Return {name: sigmoid(x . c)} for every coefficient vector."""
    return {name: float(sigmoid(np.dot(x, c)))
            for name, c in coefficients.items()}


def main():
    outputs = evaluate()
    for name, value in outputs.items():
        print(f"{name}: {value:.4f}")
    best = max(outputs, key=outputs.get)
    print(f"Highest output: {best}")


if __name__ == "__main__":
    main()
