"""Smoke tests: run with `python -m unittest discover -s tests`."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import knn_blobs
import knn_moons_evaluation
import logistic_sigmoid_coeffs
import manhattan_nearest_pair
import nearest_neighbor_cabins as cabins
import nn_cabin_forward_pass
import tfidf_similarity


class SmokeTests(unittest.TestCase):
    def test_1nn_predictions(self):
        predictions = cabins.predict_1nn(
            cabins.X_TRAIN, cabins.Y_TRAIN, cabins.X_TEST)
        self.assertEqual(predictions.shape, (len(cabins.X_TEST),))
        np.testing.assert_array_equal(predictions, [460700, 222100])

    def test_blobs_prediction_shape(self):
        x_train, x_test, y_train, y_test = knn_blobs.load_data()
        predictions = knn_blobs.predict_knn(x_train, y_train, x_test)
        self.assertEqual(predictions.shape, y_test.shape)

    def test_manhattan_matrix(self):
        data = manhattan_nearest_pair.DATA
        distances = manhattan_nearest_pair.pairwise_manhattan(data)
        self.assertEqual(distances.shape, (len(data), len(data)))
        self.assertTrue(np.all(distances >= 0))
        self.assertTrue(np.all(np.isinf(np.diag(distances))))
        i, j = manhattan_nearest_pair.nearest_pair(data)
        self.assertNotEqual(i, j)

    def test_tfidf_matrix(self):
        matrix, vocabulary = tfidf_similarity.tfidf_matrix(
            tfidf_similarity.TEXT)
        self.assertEqual(matrix.shape, (4, len(vocabulary)))
        self.assertTrue(np.all(matrix >= 0))
        i, j, distance = tfidf_similarity.most_similar_lines(
            tfidf_similarity.TEXT)
        self.assertNotEqual(i, j)
        self.assertGreaterEqual(distance, 0)

    def test_moons_accuracies_in_range(self):
        results = knn_moons_evaluation.evaluate()
        self.assertEqual(tuple(results), knn_moons_evaluation.K_VALUES)
        for scores in results.values():
            self.assertTrue(all(0 <= score <= 1 for score in scores))

    def test_c3_is_maximal(self):
        outputs = logistic_sigmoid_coeffs.evaluate()
        self.assertEqual(max(outputs, key=outputs.get), "c3")

    def test_forward_pass_shape(self):
        output = nn_cabin_forward_pass.forward(nn_cabin_forward_pass.X_EXAMPLE)
        self.assertEqual(output.shape, (1,))
        self.assertTrue(np.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
