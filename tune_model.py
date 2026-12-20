import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import mean_ndcg_at_k
from features import CATEGORICAL_COLUMNS, build_features
from train_model import (
    encode_categorical_features,
    group_sizes,
    load_active_frames,
)


BASE_PARAMETERS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "n_estimators": 600,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "label_gain": [0, 1, 2, 3],
    "lambdarank_truncation_level": 10,
    "importance_type": "gain",
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}


EXPERIMENTS = {
    "baseline": {},
    "larger_trees": {
        "n_estimators": 800,
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_child_samples": 100,
        "reg_alpha": 0.2,
        "reg_lambda": 2.0,
    },
    "regularized": {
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
    },
}

BLEND_WEIGHTS = [0.0, 0.1, 0.2, 0.3]


def rank_blend(frame, prediction, pctr_weight):
    if not 0 <= pctr_weight <= 1:
        raise ValueError("pctr_weight must be between zero and one")
    prediction_series = pd.Series(prediction, index=frame.index)
    model_rank = prediction_series.groupby(frame["search_id"], sort=False).rank(pct=True)
    pctr_rank = frame["pctr"].groupby(frame["search_id"], sort=False).rank(pct=True)
    return (1 - pctr_weight) * model_rank + pctr_weight * pctr_rank


def main():
    import lightgbm as lgb

    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("train.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("tuning_summary.json"))
    parser.add_argument("--model", type=Path, default=Path("models/tuned_lgbm.txt"))
    parser.add_argument("--validation-day", type=int, default=4)
    parser.add_argument("--chunksize", type=int, default=250_000)
    args = parser.parse_args()

    started = time.perf_counter()
    train_frame, validation_frame = load_active_frames(args.train, args.validation_day, args.chunksize)
    train_group = group_sizes(train_frame)
    validation_group = group_sizes(validation_frame)
    train_target = train_frame["target"].to_numpy()
    validation_target = validation_frame["target"].to_numpy()
    validation_keys = validation_frame[["search_id", "item_id", "target", "pctr"]].copy()
    pctr_ndcg = mean_ndcg_at_k(validation_keys, "pctr", k=10)
    train_features = build_features(train_frame)
    validation_features = build_features(validation_frame)
    encode_categorical_features(train_features, validation_features)
    del train_frame
    gc.collect()

    results = []
    best = None
    args.model.parent.mkdir(parents=True, exist_ok=True)
    for name, changes in EXPERIMENTS.items():
        parameters = {**BASE_PARAMETERS, **changes}
        model = lgb.LGBMRanker(**parameters)
        model.fit(
            train_features,
            train_target,
            group=train_group,
            eval_X=validation_features,
            eval_y=validation_target,
            eval_group=[validation_group],
            eval_at=[10],
            categorical_feature=CATEGORICAL_COLUMNS,
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        prediction = model.predict(validation_features, num_iteration=model.best_iteration_)
        blends = {}
        for weight in BLEND_WEIGHTS:
            validation_keys["score"] = rank_blend(validation_frame, prediction, weight)
            score = mean_ndcg_at_k(validation_keys, "score", k=10)
            blends[str(weight)] = score
            candidate = {
                "name": name,
                "pctr_weight": weight,
                "ndcg_at_10": score,
                "best_iteration": model.best_iteration_,
                "parameters": parameters,
            }
            if best is None or candidate["ndcg_at_10"] > best["ndcg_at_10"]:
                best = candidate
                model.booster_.save_model(str(args.model), num_iteration=model.best_iteration_)
        results.append(
            {
                "name": name,
                "best_iteration": model.best_iteration_,
                "model_ndcg_at_10": blends["0.0"],
                "blended_ndcg_at_10": blends,
                "parameters": parameters,
            }
        )

    report = {
        "validation_day": args.validation_day,
        "pctr_ndcg_at_10": pctr_ndcg,
        "experiments": results,
        "best": best,
        "training_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
