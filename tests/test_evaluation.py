import unittest

import numpy as np
import pandas as pd

from evaluation import mean_ndcg_at_k, temporal_split


class EvaluationTest(unittest.TestCase):
    def test_perfect_ranking(self):
        frame = pd.DataFrame(
            {
                "search_id": ["s1", "s1", "s1"],
                "item_id": ["a", "b", "c"],
                "target": [3, 1, 0],
                "score": [0.9, 0.5, 0.1],
            }
        )
        self.assertAlmostEqual(mean_ndcg_at_k(frame, "score"), 1.0)

    def test_tie_breaks_by_item_id(self):
        frame = pd.DataFrame(
            {
                "search_id": ["s1", "s1"],
                "item_id": ["b", "a"],
                "target": [3, 0],
                "score": [1.0, 1.0],
            }
        )
        self.assertAlmostEqual(mean_ndcg_at_k(frame, "score"), 1 / np.log2(3))

    def test_ignores_searches_without_actions(self):
        frame = pd.DataFrame(
            {
                "search_id": ["s1", "s1", "s2", "s2"],
                "item_id": ["a", "b", "a", "b"],
                "target": [1, 0, 0, 0],
                "score": [1.0, 0.0, 0.0, 1.0],
            }
        )
        self.assertAlmostEqual(mean_ndcg_at_k(frame, "score"), 1.0)

    def test_temporal_split(self):
        frame = pd.DataFrame({"day": [0, 1, 2, 2], "value": [1, 2, 3, 4]})
        train, validation, validation_day = temporal_split(frame)
        self.assertEqual(validation_day, 2)
        self.assertEqual(train["day"].tolist(), [0, 1])
        self.assertEqual(validation["day"].tolist(), [2, 2])


if __name__ == "__main__":
    unittest.main()
