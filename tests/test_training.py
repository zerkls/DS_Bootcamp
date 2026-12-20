import unittest

import numpy as np
import pandas as pd

from train_model import encode_categorical_features, group_sizes


class TrainingTest(unittest.TestCase):
    def test_group_sizes(self):
        frame = pd.DataFrame({"search_id": ["a", "a", "b", "b", "b"]})
        np.testing.assert_array_equal(group_sizes(frame), np.array([2, 3]))

    def test_category_encoding(self):
        train = pd.DataFrame({"category": [10, 30], "location_id": [100, 300]})
        validation = pd.DataFrame({"category": [30, 40], "location_id": [100, 400]})
        encode_categorical_features(train, validation)
        self.assertEqual(train["category"].tolist(), [0, 1])
        self.assertEqual(validation["category"].tolist(), [1, -1])
        self.assertEqual(validation["location_id"].tolist(), [0, -1])


if __name__ == "__main__":
    unittest.main()
