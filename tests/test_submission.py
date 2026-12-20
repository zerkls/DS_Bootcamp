import unittest

import numpy as np
import pandas as pd

from make_submission import build_submission


class SubmissionTest(unittest.TestCase):
    def test_build_submission(self):
        keys = pd.DataFrame(
            {
                "search_id": ["s1", "s1"],
                "item_id": ["a", "b"],
            }
        )
        result = build_submission(keys, np.array([0.2, 0.8]))
        self.assertEqual(result.columns.tolist(), ["search_id", "item_id", "score"])
        self.assertEqual(result["score"].tolist(), [0.2, 0.8])

    def test_rejects_invalid_prediction(self):
        keys = pd.DataFrame({"search_id": ["s1"], "item_id": ["a"]})
        with self.assertRaises(ValueError):
            build_submission(keys, np.array([np.nan]))
        with self.assertRaises(ValueError):
            build_submission(keys, np.array([0.1, 0.2]))


if __name__ == "__main__":
    unittest.main()
