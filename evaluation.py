import numpy as np
import pandas as pd


def temporal_split(frame, validation_day=None):
    if "day" not in frame:
        raise ValueError("Column day is required")
    if validation_day is None:
        validation_day = int(frame["day"].max())
    train = frame.loc[frame["day"] < validation_day]
    validation = frame.loc[frame["day"] == validation_day]
    if train.empty or validation.empty:
        raise ValueError("Train and validation parts must not be empty")
    return train, validation, validation_day


def mean_ndcg_at_k(frame, score_column, k=10):
    required = {"search_id", "item_id", "target", score_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if k < 1:
        raise ValueError("k must be positive")
    if frame.duplicated(["search_id", "item_id"]).any():
        raise ValueError("Duplicate search_id and item_id pairs")

    scores = pd.to_numeric(frame[score_column], errors="coerce").to_numpy(dtype=float)
    targets = pd.to_numeric(frame["target"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(scores).all() or not np.isfinite(targets).all():
        raise ValueError("Scores and targets must be finite")
    if (targets < 0).any():
        raise ValueError("Targets must be non-negative")

    ranked = frame.loc[:, ["search_id", "item_id"]].copy()
    ranked["target"] = targets
    ranked["score"] = scores
    target_sums = ranked.groupby("search_id", sort=False)["target"].sum()
    active_searches = target_sums.index[target_sums > 0]
    if active_searches.empty:
        raise ValueError("No searches with positive targets")
    ranked = ranked.loc[ranked["search_id"].isin(active_searches)]

    predicted = ranked.sort_values(
        ["search_id", "score", "item_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    predicted_position = predicted.groupby("search_id", sort=False).cumcount()
    predicted = predicted.loc[predicted_position < k].copy()
    predicted["discount"] = np.log2(predicted_position[predicted_position < k].to_numpy() + 2)
    dcg = (predicted["target"] / predicted["discount"]).groupby(predicted["search_id"], sort=False).sum()

    ideal = ranked.sort_values(
        ["search_id", "target", "item_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    ideal_position = ideal.groupby("search_id", sort=False).cumcount()
    ideal = ideal.loc[ideal_position < k].copy()
    ideal["discount"] = np.log2(ideal_position[ideal_position < k].to_numpy() + 2)
    idcg = (ideal["target"] / ideal["discount"]).groupby(ideal["search_id"], sort=False).sum()

    return float((dcg.reindex(idcg.index, fill_value=0) / idcg).mean())
