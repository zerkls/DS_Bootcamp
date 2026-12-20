import unittest

import numpy as np
import pandas as pd

from tune_model import rank_blend


class TuningTest(unittest.TestCase):
    def test_rank_blend(self):
        frame = pd.DataFrame(
            {
                "search_id": ["a", "a", "b", "b"],
                "pctr": [0.9, 0.1, 0.2, 0.8],
            }
        )
        prediction = np.array([0.1, 0.9, 0.2, 0.8])
        model_score = rank_blend(frame, prediction, 0.0)
        pctr_score = rank_blend(frame, prediction, 1.0)
        self.assertGreater(model_score.iloc[1], model_score.iloc[0])
        self.assertGreater(pctr_score.iloc[0], pctr_score.iloc[1])
        self.assertGreater(pctr_score.iloc[3], pctr_score.iloc[2])

    def test_invalid_weight(self):
        frame = pd.DataFrame({"search_id": ["a"], "pctr": [0.5]})
        with self.assertRaises(ValueError):
            rank_blend(frame, np.array([0.5]), 1.1)


if __name__ == "__main__":
    unittest.main()
