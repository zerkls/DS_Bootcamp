import argparse
import json
from pathlib import Path

import pandas as pd

from features import INPUT_COLUMNS, build_features


def load_day(path, day, chunksize):
    parts = []
    columns = ["day", *INPUT_COLUMNS]
    for chunk in pd.read_csv(path, usecols=columns, chunksize=chunksize):
        part = chunk.loc[chunk["day"] == day, INPUT_COLUMNS]
        if not part.empty:
            parts.append(part)
    if not parts:
        raise ValueError(f"Day {day} is missing")
    return pd.concat(parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("train.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("feature_summary.json"))
    parser.add_argument("--day", type=int, default=4)
    parser.add_argument("--chunksize", type=int, default=250_000)
    args = parser.parse_args()

    frame = load_day(args.train, args.day, args.chunksize)
    features = build_features(frame)
    result = {
        "day": args.day,
        "rows": len(features),
        "feature_count": len(features.columns),
        "features": list(features.columns),
        "dtypes": {column: str(dtype) for column, dtype in features.dtypes.items()},
        "missing": {column: int(value) for column, value in features.isna().sum().items()},
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
