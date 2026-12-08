import unittest
import numpy as np
from grader_contracts.linear_models import RegressionInput, ClassificationInput
from linear_models import train_linear_regression, train_logistic_classifier


class ModelsTest(unittest.TestCase):
    def test_recovers_known_linear_function(self):
        x = np.linspace(-1, 1, 100).reshape(-1, 1)
        test = np.array([[-0.7], [0.3], [1.5]])
        result = train_linear_regression(RegressionInput(x, 3*x[:, 0]+2, test, np.zeros(3)))
        np.testing.assert_allclose(result.weights, [3], atol=1e-7)
        self.assertAlmostEqual(result.bias, 2)
        np.testing.assert_allclose(result.predictions, 3*test[:, 0]+2, atol=1e-7)
        self.assertLess(result.loss_history[-1], result.loss_history[0])

    def test_logistic_separation_and_extreme_probabilities(self):
        x = np.array([[-2.], [-1.], [1.], [2.]])
        y = np.array([0, 0, 1, 1])
        result = train_logistic_classifier(ClassificationInput(x, y, np.array([[-1e6], [1e6]]), [0, 1]))
        np.testing.assert_array_equal(result.predictions, [0, 1])
        self.assertTrue(np.isfinite(result.probabilities).all())
        self.assertLess(result.loss_history[-1], result.loss_history[0])

    def test_training_does_not_use_test_labels(self):
        x = np.array([[-1.], [1.]])
        first = train_logistic_classifier(ClassificationInput(x, [0, 1], x, [0, 1]))
        second = train_logistic_classifier(ClassificationInput(x, [0, 1], x, [1, 0]))
        np.testing.assert_array_equal(first.weights, second.weights)
        np.testing.assert_array_equal(first.probabilities, second.probabilities)


if __name__ == '__main__':
    unittest.main()
