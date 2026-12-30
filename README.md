# Building AI Capstone

Course project for **Building AI** (University of Helsinki and MinnaLearn) by Botirjon Sherqulov ([@sherqulovbotir20-lgtm](https://github.com/sherqulovbotir20-lgtm)).

## Overview and problem statement

How can basic machine learning methods estimate a value (a cabin's price), classify points, and measure how similar two records or texts are? This project answers with small, readable Python modules, one per technique.

## Modules

| File in `src/` | Technique |
| --- | --- |
| `nearest_neighbor_cabins.py` | 1-NN regression with Euclidean distance |
| `knn_blobs.py` | `make_blobs`, `MinMaxScaler`, 3-NN majority vote |
| `manhattan_nearest_pair.py` | Pairwise Manhattan (L1) distance |
| `tfidf_similarity.py` | TF-IDF vectors and closest pair of lines |
| `knn_moons_evaluation.py` | Train/test accuracy of k-NN on `make_moons` |
| `logistic_sigmoid_coeffs.py` | Dot product and sigmoid for three coefficient vectors |
| `nn_cabin_forward_pass.py` | Neural network inference (ReLU, ReLU, linear) |

## Key results

- **1-NN cabin prices:** `[115, 6, 10, 1, 560]` gives 460700 EUR and `[13, 2, 13, 1, 1000]` gives 222100 EUR.
- **3-NN on `make_blobs`:** test accuracy 1.000 (200 samples, 3 centers, seed 42).
- **Manhattan nearest pair:** rows 0 and 2 of the sample data (distance 1).
- **TF-IDF similarity:** lines 0 and 1 of the sample rhyme (distance 0.602).
- **Sigmoid comparison** for `x = [4, 3, 0]`: `c1` 0.1545, `c2` 0.4502, **`c3` 0.8455 (highest)**.
- **Forward pass** for `[82, 2, 65, 3, 516]`: predicted price 257136.44 EUR.

**k-NN on `make_moons`** (500 samples, noise 0.3, seed 42):

| k | Train accuracy | Test accuracy |
| ---: | ---: | ---: |
| 1 | 1.000 | 0.840 |
| 5 | 0.931 | 0.912 |
| 15 | 0.928 | 0.888 |
| 42 | 0.923 | 0.912 |
| 133 | 0.864 | 0.872 |

`k = 1` memorizes the training data (overfitting), while `k = 133` smooths the boundary too much.

## Limitations

- **Feature scaling:** the cabin features are not scaled, so distance to the nearest neighbor (hundreds of meters) dominates the Euclidean distance.
- **Inference only:** the neural network uses fixed weights. There is no training, loss function or backpropagation.
- **Small data:** the cabin and text examples are tiny and only illustrate the methods.
- **Evaluation:** results come from a single train/test split. Choosing `k` from test accuracy would be optimistic; a validation set or cross-validation is better.

## Setup and run

Requires Python 3.9 or newer. Run the commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/nearest_neighbor_cabins.py
python src/knn_blobs.py
python src/manhattan_nearest_pair.py
python src/tfidf_similarity.py
python src/knn_moons_evaluation.py
python src/logistic_sigmoid_coeffs.py
python src/nn_cabin_forward_pass.py

python -m unittest discover -s tests
```

## Author and copyright

Copyright (c) 2026 Botirjon Sherqulov. All rights reserved.

The cabin data, sigmoid coefficients and network weights come from Building AI course exercises and remain the property of their respective owners.
