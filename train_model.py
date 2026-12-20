import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import mean_ndcg_at_k
from features import CATEGORICAL_COLUMNS, INPUT_COLUMNS, build_features


MODEL_PARAMETERS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "n_estimators": 700,
    "learning_rate": 0.04,
    "num_leaves": 31,
    "min_child_samples": 200,
    "subsample": 1.0,
    "subsample_freq": 0,
    "colsample_bytree": 1.0,
    "reg_alpha": 0.2,
    "reg_lambda": 2.0,
    "cat_smooth": 20.0,
    "cat_l2": 20.0,
    "label_gain": [0, 1, 2, 3],
    "lambdarank_truncation_level": 10,
    "importance_type": "gain",
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}


def find_active_searches(path, validation_day):
    labels = pd.read_csv(path, usecols=["search_id", "day", "target"])
    train_searches = set(
        labels.loc[(labels["day"] < validation_day) & (labels["target"] > 0), "search_id"]
    )
    validation_searches = set(
        labels.loc[(labels["day"] == validation_day) & (labels["target"] > 0), "search_id"]
    )
    return train_searches, validation_searches


def load_active_frames(path, validation_day, chunksize):
    train_searches, validation_searches = find_active_searches(path, validation_day)
    train_parts = []
    validation_parts = []
    columns = list(dict.fromkeys(["search_id", "item_id", "day", "target", *INPUT_COLUMNS]))
    for chunk in pd.read_csv(path, usecols=columns, chunksize=chunksize):
        train_mask = (chunk["day"] < validation_day) & chunk["search_id"].isin(train_searches)
        validation_mask = (chunk["day"] == validation_day) & chunk["search_id"].isin(validation_searches)
        if train_mask.any():
            train_parts.append(chunk.loc[train_mask])
        if validation_mask.any():
            validation_parts.append(chunk.loc[validation_mask])
    train = pd.concat(train_parts, ignore_index=True)
    validation = pd.concat(validation_parts, ignore_index=True)
    train = train.sort_values(["search_id", "item_id"], kind="mergesort").reset_index(drop=True)
    validation = validation.sort_values(["search_id", "item_id"], kind="mergesort").reset_index(drop=True)
    return train, validation


def group_sizes(frame):
    return frame.groupby("search_id", sort=False).size().to_numpy()


def encode_categorical_features(train, validation):
    for column in CATEGORICAL_COLUMNS:
        values = np.sort(train[column].dropna().unique())
        mapping = {value: index for index, value in enumerate(values)}
        train[column] = train[column].map(mapping).fillna(-1).astype("int32")
        validation[column] = validation[column].map(mapping).fillna(-1).astype("int32")


def main():
    import lightgbm as lgb

    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("train.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("model_summary.json"))
    parser.add_argument("--model", type=Path, default=Path("models/baseline_lgbm.txt"))
    parser.add_argument("--validation-day", type=int, default=4)
    parser.add_argument("--chunksize", type=int, default=250_000)
    args = parser.parse_args()

    started = time.perf_counter()
    train_frame, validation_frame = load_active_frames(args.train, args.validation_day, args.chunksize)
    train_rows = len(train_frame)
    validation_rows = len(validation_frame)
    train_searches = train_frame["search_id"].nunique()
    validation_searches = validation_frame["search_id"].nunique()
    train_group = group_sizes(train_frame)
    validation_group = group_sizes(validation_frame)
    train_target = train_frame["target"].to_numpy()
    validation_target = validation_frame["target"].to_numpy()

    baseline = validation_frame[["search_id", "item_id", "target", "pctr"]].copy()
    baseline_ndcg = mean_ndcg_at_k(baseline, "pctr", k=10)
    validation_keys = validation_frame[["search_id", "item_id", "target"]].copy()
    train_features = build_features(train_frame)
    validation_features = build_features(validation_frame)
    encode_categorical_features(train_features, validation_features)
    del train_frame, validation_frame, baseline
    gc.collect()

    model = lgb.LGBMRanker(**MODEL_PARAMETERS)
    model.fit(
        train_features,
        train_target,
        group=train_group,
        eval_X=validation_features,
        eval_y=validation_target,
        eval_group=[validation_group],
        eval_at=[10],
        categorical_feature=CATEGORICAL_COLUMNS,
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(25)],
    )

    prediction = model.predict(validation_features, num_iteration=model.best_iteration_)
    if not np.isfinite(prediction).all():
        raise ValueError("Model predictions must be finite")
    validation_keys["score"] = prediction
    model_ndcg = mean_ndcg_at_k(validation_keys, "score", k=10)
    importance = pd.Series(model.feature_importances_, index=train_features.columns).sort_values(ascending=False)

    args.model.parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(args.model), num_iteration=model.best_iteration_)
    result = {
        "validation_day": args.validation_day,
        "train_rows": train_rows,
        "train_searches": train_searches,
        "validation_rows": validation_rows,
        "validation_searches": validation_searches,
        "feature_count": len(train_features.columns),
        "best_iteration": model.best_iteration_,
        "pctr_ndcg_at_10": baseline_ndcg,
        "model_ndcg_at_10": model_ndcg,
        "absolute_improvement": model_ndcg - baseline_ndcg,
        "relative_improvement": model_ndcg / baseline_ndcg - 1,
        "training_seconds": time.perf_counter() - started,
        "top_features": {name: float(value) for name, value in importance.head(15).items()},
        "parameters": MODEL_PARAMETERS,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
