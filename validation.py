import argparse
import json
from pathlib import Path

import pandas as pd

from evaluation import mean_ndcg_at_k, temporal_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("train.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("validation_summary.json"))
    parser.add_argument("--validation-day", type=int)
    args = parser.parse_args()

    columns = ["search_id", "item_id", "day", "pctr", "target"]
    frame = pd.read_csv(args.train, usecols=columns)
    train, validation, validation_day = temporal_split(frame, args.validation_day)
    active_searches = validation.loc[validation["target"] > 0, "search_id"].nunique()
    result = {
        "validation_day": validation_day,
        "train_rows": len(train),
        "train_searches": train["search_id"].nunique(),
        "validation_rows": len(validation),
        "validation_searches": validation["search_id"].nunique(),
        "validation_searches_with_action": int(active_searches),
        "pctr_ndcg_at_10": mean_ndcg_at_k(validation, "pctr", k=10),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
