"""Forward pass of a small pre-trained network for cabin prices.

Architecture: 5 inputs -> 2 (ReLU) -> 2 (ReLU) -> 1 (linear).
The weights are fixed values from the course exercise; nothing is trained.
"""

import numpy as np

W0 = np.array([
    [1.19627687e+01, 2.60163283e-01],
    [4.48832507e-01, 4.00666119e-01],
    [-2.75768443e-01, 3.43724167e-01],
    [2.29138536e+01, 3.91783025e-01],
    [-1.22397711e-02, -1.03029800e+00],
])
W1 = np.array([
    [11.5631751, 11.87043684],
    [-0.85735419, 0.27114237],
])
W2 = np.array([
    [11.04122165],
    [10.44637262],
])
B0 = np.array([-4.21310294, -0.52664488])
B1 = np.array([-4.84067881, -4.53335139])
B2 = np.array([-7.52942418])

X_EXAMPLE = np.array([82, 2, 65, 3, 516])


def relu(z):
    """Rectified linear unit."""
    return np.maximum(0, z)


def forward(x):
    """Return the network output, shape (1,), for one 5-feature input."""
    hidden1 = relu(x @ W0 + B0)
    hidden2 = relu(hidden1 @ W1 + B1)
    return hidden2 @ W2 + B2


def main():
    output = forward(X_EXAMPLE)
    print(f"Input {X_EXAMPLE.tolist()} -> predicted price {output[0]:.2f} EUR")


if __name__ == "__main__":
    main()
