import argparse
import csv
import os
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from catboost import CatBoostRanker

from model import evaluate, rows, train
from prepare import DATA, prepare


def build(days):
    Path("cache").mkdir(exist_ok=True)
    prepare()
    subprocess.run(["c++", "-std=c++17", "-O3", "features.cpp", "-o", "features"], check=True)
    for day in days:
        subprocess.run(["./features", str(day)], check=True)


def predict():
    model = CatBoostRanker()
    model.load_model("models/ranker.cbm")
    data = rows(0)
    extra = pq.read_table(DATA / "requests_extra.parquet")
    anchors = extra["anchor_item_id"].to_numpy()
    keys = extra["request_id"].to_pylist()
    predictions = dict.fromkeys(keys, "")
    assert len(predictions) == len(keys)
    boundaries = np.searchsorted(data["query"], np.arange(0, len(keys) + 5000, 5000))
    for lo, hi in zip(boundaries, boundaries[1:]):
        batch = data[lo:hi]
        if not len(batch):
            continue
        scores = model.predict(batch["x"], thread_count=4)
        order = np.lexsort((-batch["item"].astype(np.int64), -scores, batch["query"]))
        groups = batch["query"][order]
        starts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1, len(groups)]
        for start, stop in zip(starts[:-1], starts[1:]):
            q = groups[start]
            ids = batch["item"][order[start:min(start + 10, stop)]].tolist()
            assert len(ids) == len(set(ids)) and anchors[q] not in ids
            predictions[keys[q]] = " ".join(map(str, ids))

    for suffix in ("", "_extra"):
        requests = pq.read_table(DATA / f"requests{suffix}.parquet", columns=["request_id"])
        path = Path(f"answer{suffix}.csv")
        temp = path.with_suffix(".tmp")
        with temp.open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(["request_id", "item_ids"])
            for request in requests[0].to_pylist():
                writer.writerow([request, predictions[request]])
        if not suffix and temp.stat().st_size > 5_000_000:
            raise ValueError("Stepik file exceeds 5 MB")
        temp.replace(path)
        print(path, len(requests), path.stat().st_size)


if __name__ == "__main__":
    os.chdir(DATA.parent)
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["validate", "train", "predict", "all"], default="predict")
    parser.add_argument("--reuse", action="store_true", help="Use existing feature files")
    args = parser.parse_args()
    days = [] if args.mode == "predict" else [5, 3, 2, 1]
    if args.mode in ("predict", "all"):
        days.append(0)
    if not args.reuse:
        build(days)
    if args.mode in ("validate", "all"):
        evaluate()
    if args.mode in ("train", "all"):
        train()
    if args.mode in ("predict", "all"):
        predict()
