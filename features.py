import re

import numpy as np
import pandas as pd


NUMERIC_COLUMNS = [
    "pctr",
    "price",
    "item_age_days",
    "category",
    "location_id",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]

MISSING_INDICATOR_COLUMNS = [
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]

INPUT_COLUMNS = ["search_id", "query", "title", *NUMERIC_COLUMNS]
CATEGORICAL_COLUMNS = ["category", "location_id"]
TOKEN_PATTERN = re.compile(r"[0-9a-zа-яё]+", re.IGNORECASE)


def build_text_features(query, title):
    size = len(query)
    query_length = np.zeros(size, dtype=np.int16)
    title_length = np.zeros(size, dtype=np.int16)
    query_word_count = np.zeros(size, dtype=np.int16)
    title_word_count = np.zeros(size, dtype=np.int16)
    common_word_count = np.zeros(size, dtype=np.int16)
    query_word_share = np.zeros(size, dtype=np.float32)
    title_word_share = np.zeros(size, dtype=np.float32)
    exact_query_match = np.zeros(size, dtype=np.int8)

    for index, (query_value, title_value) in enumerate(zip(query.fillna(""), title.fillna(""))):
        normalized_query = str(query_value).lower().strip()
        normalized_title = str(title_value).lower().strip()
        query_words = set(TOKEN_PATTERN.findall(normalized_query))
        title_words = set(TOKEN_PATTERN.findall(normalized_title))
        common_words = query_words.intersection(title_words)
        query_length[index] = min(len(normalized_query), np.iinfo(np.int16).max)
        title_length[index] = min(len(normalized_title), np.iinfo(np.int16).max)
        query_word_count[index] = len(query_words)
        title_word_count[index] = len(title_words)
        common_word_count[index] = len(common_words)
        if query_words:
            query_word_share[index] = len(common_words) / len(query_words)
            exact_query_match[index] = int(normalized_query in normalized_title)
        if title_words:
            title_word_share[index] = len(common_words) / len(title_words)

    return pd.DataFrame(
        {
            "query_length": query_length,
            "title_length": title_length,
            "query_word_count": query_word_count,
            "title_word_count": title_word_count,
            "common_word_count": common_word_count,
            "query_word_share": query_word_share,
            "title_word_share": title_word_share,
            "exact_query_match": exact_query_match,
        },
        index=query.index,
    )


def build_features(frame):
    missing = set(INPUT_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    features = frame[NUMERIC_COLUMNS].copy()
    features["category"] = features["category"].astype("int32")
    features["location_id"] = features["location_id"].astype("int32")
    for column in set(NUMERIC_COLUMNS).difference(CATEGORICAL_COLUMNS):
        features[column] = pd.to_numeric(features[column], errors="coerce").astype("float32")
    for column in MISSING_INDICATOR_COLUMNS:
        features[f"{column}_missing"] = features[column].isna().astype("int8")

    features["log_price"] = np.log1p(features["price"].clip(lower=0)).astype("float32")
    features["log_item_age_days"] = np.log1p(features["item_age_days"].clip(lower=0)).astype("float32")
    features["log_user_views_7d"] = np.log1p(features["user_views_7d"].clip(lower=0)).astype("float32")
    features["log_user_item_views_7d"] = np.log1p(features["user_item_views_7d"].clip(lower=0)).astype("float32")
    features["log_user_logcat_views_7d"] = np.log1p(features["user_logcat_views_7d"].clip(lower=0)).astype("float32")

    groups = frame.groupby("search_id", sort=False)
    features["search_size"] = groups["pctr"].transform("size").astype("int16")
    features["pctr_rank_in_search"] = groups["pctr"].rank(pct=True).astype("float32")
    features["price_rank_in_search"] = groups["price"].rank(pct=True).astype("float32")
    features["age_rank_in_search"] = groups["item_age_days"].rank(pct=True).astype("float32")
    features["log_price_vs_search_median"] = (
        features["log_price"] - features["log_price"].groupby(frame["search_id"], sort=False).transform("median")
    ).astype("float32")
    features["log_age_vs_search_median"] = (
        features["log_item_age_days"]
        - features["log_item_age_days"].groupby(frame["search_id"], sort=False).transform("median")
    ).astype("float32")

    text_features = build_text_features(frame["query"], frame["title"])
    return pd.concat([features, text_features], axis=1)
