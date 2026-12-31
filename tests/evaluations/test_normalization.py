# Externals
import unittest

# Internals
from src.evaluations.normalization import normalize_text


class NormalizationTestSuite(unittest.TestCase):

    def test_normalization_works_on_latex_w_fraction(self):
        # Arrange
        fake_model_response = r'\text{\[\frac{14}{3}\]}'

        # Act
        normalized_response = normalize_text(fake_model_response)

        # Assert
        self.assertEqual(normalized_response, '(14)/(3)')
