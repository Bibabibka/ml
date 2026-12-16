from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DATA = Path(__file__).parent / "public_dataset"
EVENT_TYPES = pa.array(["view", "favorite", "first_text_message"])
BATCH_SIZE = 1_000_000


def catalog_index():
    columns = ["item_id", "microcat_id", "location_id", "region_id"]
    table = pq.read_table(DATA / "catalog.parquet", columns=columns)
    items = np.column_stack([pc.fill_null(c, -2147483648) for c in table.columns])
    order = np.lexsort((items[:, 0], items[:, 3], items[:, 1]))
    items = items[order].astype("<i4", copy=False)
    items.tofile(DATA / "catalog.bin")
    by_id = np.argsort(items[:, 0]).astype(np.int32)
    return items[by_id, 0], by_id


def lookup(ids, by_id, values):
    positions = np.searchsorted(ids, values).clip(max=len(ids) - 1)
    return np.where(ids[positions] == values, by_id[positions], -1)


def prepare_queries(ids, by_id):
    queries = pq.read_table(DATA / "requests_extra.parquet")
    anchors = lookup(ids, by_id, queries["anchor_item_id"].to_numpy())
    if np.any(anchors < 0):
        raise ValueError("Anchor missing from catalog")
    np.column_stack((queries["user_id"], anchors)).astype("<i4").tofile(
        DATA / "requests_extra.bin"
    )


def prepare_events(ids, by_id):
    source = pq.ParquetFile(DATA / "history.parquet")
    columns = ["user_id", "item_id", "event_type", "event_time_offset_us"]
    with (DATA / "active.bin").open("wb") as out:
        for batch in source.iter_batches(BATCH_SIZE, columns=columns):
            users, items, types, times = batch.columns
            kind = pc.index_in(types, value_set=EVENT_TYPES)
            if kind.null_count:
                raise ValueError("Unknown event type")
            indices = lookup(ids, by_id, items.to_numpy())
            events = np.column_stack((users, indices, kind, pc.divide(times, 1_000_000)))
            events[indices >= 0].astype("<i4").tofile(out)


def sort_events():
    path = DATA / "active.bin"
    events = np.memmap(path, "<i4", "r").reshape(-1, 4)
    order = np.argsort(events[:, 0])
    start = 0
    with (DATA / "events.bin").open("wb") as out:
        while start < len(order):
            end = min(start + BATCH_SIZE, len(order))
            while end < len(order) and events[order[end], 0] == events[order[end - 1], 0]:
                end += 1
            batch = events[order[start:end]]
            users, items, kinds, times = batch.T
            batch[np.lexsort((kinds, items, times, users))].tofile(out)
            start = end
    path.unlink()


def prepare():
    ids, by_id = catalog_index()
    prepare_queries(ids, by_id)
    prepare_events(ids, by_id)
    sort_events()


if __name__ == "__main__":
    prepare()
