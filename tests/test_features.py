import unittest

import numpy as np
import pandas as pd

from features import INPUT_COLUMNS, build_features


def make_frame():
    rows = 3
    frame = pd.DataFrame(
        {
            "search_id": ["s1", "s1", "s2"],
            "query": ["Красный велосипед", "iphone 12", None],
            "title": ["Велосипед красный", "Apple iPhone 12 Pro", "Телефон"],
            "pctr": [0.8, 0.2, 0.5],
            "price": [100, 200, 300],
            "item_age_days": [10, 20, 30],
            "category": [1, 1, 2],
            "location_id": [10, 10, 20],
            "user_known": [1, 1, 0],
            "user_history_present": [1, 1, 0],
            "user_views_7d": [5, 5, 0],
            "user_item_views_7d": [1, 0, 0],
            "user_logcat_views_7d": [2, 2, 0],
            "user_item_hours_since_view": [4, np.nan, np.nan],
            "user_logcat_view_share_7d": [0.4, 0.4, np.nan],
            "user_logcat_hours_since_view": [8, 8, np.nan],
            "user_logcat_median_view_price_7d": [150, 150, np.nan],
            "price_vs_user_logcat_median_7d": [-0.4, 0.3, np.nan],
        }
    )
    return frame[INPUT_COLUMNS]


class FeatureTest(unittest.TestCase):
    def test_feature_shape_and_index(self):
        frame = make_frame()
        features = build_features(frame)
        self.assertEqual(len(features), len(frame))
        self.assertTrue(features.index.equals(frame.index))
        self.assertNotIn("search_id", features.columns)
        self.assertNotIn("query", features.columns)
        self.assertNotIn("title", features.columns)

    def test_text_features(self):
        features = build_features(make_frame())
        self.assertEqual(features.loc[0, "common_word_count"], 2)
        self.assertAlmostEqual(features.loc[0, "query_word_share"], 1.0)
        self.assertEqual(features.loc[1, "exact_query_match"], 1)
        self.assertEqual(features.loc[2, "query_word_count"], 0)

    def test_group_features(self):
        features = build_features(make_frame())
        self.assertEqual(features.loc[0, "search_size"], 2)
        self.assertGreater(features.loc[0, "pctr_rank_in_search"], features.loc[1, "pctr_rank_in_search"])
        self.assertEqual(features.loc[2, "search_size"], 1)

    def test_missing_indicators(self):
        features = build_features(make_frame())
        self.assertEqual(features.loc[0, "user_item_hours_since_view_missing"], 0)
        self.assertEqual(features.loc[1, "user_item_hours_since_view_missing"], 1)


if __name__ == "__main__":
    unittest.main()
