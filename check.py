import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from prepare import DATA


def pair_id(user, item):
    return (user.astype(np.uint64) << 32) | item.astype(np.uint32)


def check():
    catalog = np.memmap(DATA / "catalog.bin", "<i4", "r").reshape(-1, 4)
    order = np.argsort(catalog[:, 0])
    ids = catalog[order, 0]
    history = pq.read_table(
        DATA / "history.parquet",
        columns=["user_id", "item_id"],
        filters=[("event_type", "=", "first_text_message")],
    )
    contacts = np.sort(pair_id(history["user_id"].to_numpy(), history["item_id"].to_numpy()))
    for suffix in ("", "_extra"):
        req = pq.read_table(DATA / f"requests{suffix}.parquet")
        with Path(f"answer{suffix}.csv").open(encoding="utf-8") as file:
            reader = csv.reader(file)
            assert next(reader) == ["request_id", "item_ids"]
            items, owners = [], []
            for i, (key, (actual, values)) in enumerate(zip(req["request_id"].to_pylist(), reader, strict=True)):
                row = list(map(int, values.split()))
                assert key == actual and len(row) == len(set(row)) <= 10
                items.extend(row)
                owners.extend([i] * len(row))
        items = np.array(items)
        anchors = req["anchor_item_id"].to_numpy()[owners]
        assert np.all(anchors != items)
        target = order[np.searchsorted(ids, items)]
        source = order[np.searchsorted(ids, anchors)]
        assert np.all(catalog[target, 0] == items)
        for col in (1, 3):
            assert np.all(catalog[target, col] == catalog[source, col])
        pairs = pair_id(req["user_id"].to_numpy()[owners], items)
        assert not np.isin(pairs, contacts, kind="sort").any()
        print(suffix, len(req), len(items), "OK")


if __name__ == "__main__":
    check()
