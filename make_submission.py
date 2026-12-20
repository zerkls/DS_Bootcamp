import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features import CATEGORICAL_COLUMNS, INPUT_COLUMNS, build_features
from pack_submission import align_predictions, pack_submission
from train_model import MODEL_PARAMETERS, encode_categorical_features, group_sizes


FINAL_ITERATIONS = 35


def load_active_training(path, chunksize):
    labels = pd.read_csv(path, usecols=["search_id", "target"])
    active_searches = set(labels.loc[labels["target"] > 0, "search_id"])
    del labels
    columns = list(dict.fromkeys(["search_id", "item_id", "target", *INPUT_COLUMNS]))
    parts = []
    for chunk in pd.read_csv(path, usecols=columns, chunksize=chunksize):
        part = chunk.loc[chunk["search_id"].isin(active_searches)]
        if not part.empty:
            parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    return frame.sort_values(["search_id", "item_id"], kind="mergesort").reset_index(drop=True)


def build_submission(keys, prediction):
    prediction = np.asarray(prediction, dtype=float)
    if len(keys) != len(prediction):
        raise ValueError("Prediction length does not match test data")
    if not np.isfinite(prediction).all():
        raise ValueError("Predictions must be finite")
    submission = keys[["search_id", "item_id"]].copy()
    submission["score"] = prediction
    return submission


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    import lightgbm as lgb

    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("train.csv.gz"))
    parser.add_argument("--test", type=Path, default=Path("test.csv.gz"))
    parser.add_argument("--submission", type=Path, default=Path("submission.csv"))
    parser.add_argument("--packed", type=Path, default=Path("submission-top10.txt"))
    parser.add_argument("--model", type=Path, default=Path("models/final_lgbm.txt"))
    parser.add_argument("--summary", type=Path, default=Path("submission_summary.json"))
    parser.add_argument("--iterations", type=int, default=FINAL_ITERATIONS)
    parser.add_argument("--chunksize", type=int, default=250_000)
    args = parser.parse_args()

    started = time.perf_counter()
    train_frame = load_active_training(args.train, args.chunksize)
    test_columns = list(dict.fromkeys(["search_id", "item_id", *INPUT_COLUMNS]))
    test_frame = pd.read_csv(args.test, usecols=test_columns)
    test_keys = test_frame[["search_id", "item_id"]].copy()

    train_target = train_frame["target"].to_numpy()
    train_group = group_sizes(train_frame)
    train_rows = len(train_frame)
    train_searches = train_frame["search_id"].nunique()
    train_features = build_features(train_frame)
    test_features = build_features(test_frame)
    encode_categorical_features(train_features, test_features)
    del train_frame
    gc.collect()

    parameters = {**MODEL_PARAMETERS, "n_estimators": args.iterations}
    model = lgb.LGBMRanker(**parameters)
    model.fit(
        train_features,
        train_target,
        group=train_group,
        categorical_feature=CATEGORICAL_COLUMNS,
    )
    prediction = model.predict(test_features)
    submission = build_submission(test_keys, prediction)
    aligned = align_predictions(test_keys, submission)
    compact = pack_submission(aligned)

    args.submission.parent.mkdir(parents=True, exist_ok=True)
    args.packed.parent.mkdir(parents=True, exist_ok=True)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.submission, index=False)
    args.packed.write_text(compact, encoding="ascii")
    model.booster_.save_model(str(args.model))

    summary = {
        "train_rows": train_rows,
        "train_searches": train_searches,
        "test_rows": len(test_frame),
        "test_searches": test_frame["search_id"].nunique(),
        "feature_count": len(train_features.columns),
        "iterations": args.iterations,
        "score_min": float(prediction.min()),
        "score_mean": float(prediction.mean()),
        "score_max": float(prediction.max()),
        "submission_bytes": args.submission.stat().st_size,
        "packed_bytes": args.packed.stat().st_size,
        "submission_sha256": file_sha256(args.submission),
        "packed_sha256": file_sha256(args.packed),
        "training_seconds": time.perf_counter() - started,
        "parameters": parameters,
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
