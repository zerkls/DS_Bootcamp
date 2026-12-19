import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


def summarize_groups(group_sizes):
    values = pd.Series(list(group_sizes.values()), dtype="int64")
    return {
        "count": int(values.count()),
        "min": int(values.min()),
        "median": float(values.median()),
        "mean": float(values.mean()),
        "p90": float(values.quantile(0.9)),
        "p95": float(values.quantile(0.95)),
        "p99": float(values.quantile(0.99)),
        "max": int(values.max()),
    }


def audit_file(path, chunksize):
    rows = 0
    missing = Counter()
    days = Counter()
    targets = Counter()
    group_sizes = Counter()
    positive_searches = set()
    dtypes = {}

    for chunk in pd.read_csv(path, chunksize=chunksize):
        rows += len(chunk)
        if not dtypes:
            dtypes = {column: str(dtype) for column, dtype in chunk.dtypes.items()}
        missing.update({column: int(value) for column, value in chunk.isna().sum().items()})
        days.update({str(key): int(value) for key, value in chunk["day"].value_counts().items()})
        group_sizes.update({key: int(value) for key, value in chunk["search_id"].value_counts().items()})
        if "target" in chunk:
            targets.update({str(key): int(value) for key, value in chunk["target"].value_counts().items()})
            positive_searches.update(chunk.loc[chunk["target"] > 0, "search_id"].unique())

    return {
        "path": str(path),
        "rows": rows,
        "columns": list(dtypes),
        "dtypes": dtypes,
        "missing": dict(missing),
        "missing_share": {column: round(value / rows, 6) for column, value in missing.items()},
        "days": dict(sorted(days.items(), key=lambda item: int(item[0]))),
        "targets": dict(sorted(targets.items(), key=lambda item: float(item[0]))),
        "search_groups": summarize_groups(group_sizes),
        "searches_with_action": len(positive_searches),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("train.csv.gz"))
    parser.add_argument("--test", type=Path, default=Path("test.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("data_summary.json"))
    parser.add_argument("--chunksize", type=int, default=250_000)
    args = parser.parse_args()

    train = audit_file(args.train, args.chunksize)
    test = audit_file(args.test, args.chunksize)
    if train["columns"][:-1] != test["columns"] or train["columns"][-1] != "target":
        raise ValueError("Train and test schemas do not match")

    report = {"train": train, "test": test}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
