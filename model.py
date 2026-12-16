from pathlib import Path

import numpy as np
from catboost import CatBoostRanker, Pool

FEATURES = """views favorite hours position co anchor_co close transitions
similarity strength item_views item_fav item_msg week recent hour msg_day
first_hours last_hours conversion trend local seen messages popularity
prior_rank prior anchor_views""".split()
DTYPE = np.dtype([("query", "<i4"), ("item", "<i4"), ("label", "<i4"),
                  ("total", "<i4"), ("x", "<f4", len(FEATURES))])


def rows(day):
    return np.memmap(f"cache/features_{day}.bin", dtype=DTYPE, mode="r")


def training_pool(days):
    parts = [rows(d) for d in days]
    groups = np.concatenate([p["query"].astype(np.int64) + (d << 32)
                             for d, p in zip(days, parts)])
    return Pool(np.concatenate([p["x"] for p in parts]),
                np.concatenate([p["label"] for p in parts]),
                group_id=groups, feature_names=FEATURES)


def metrics(data, scores):
    order = np.lexsort((-data["item"], -scores, data["query"]))
    q = data["query"][order]
    starts = np.r_[0, np.flatnonzero(np.diff(q)) + 1]
    rank = np.arange(len(q)) - np.repeat(starts, np.diff(np.r_[starts, len(q)]))
    hits = data["label"][order]
    total = data["total"][order[starts]]
    ideal = np.cumsum(1 / np.log2(np.arange(2, 12)))[np.minimum(total, 10) - 1]
    dcg = np.add.reduceat(hits * (rank < 10) / np.log2(rank + 2), starts)
    recall = np.add.reduceat(hits * (rank < 100), starts) / total
    return len(starts), (dcg / ideal).mean(), recall.mean()



def fit(days):
    ranker = CatBoostRanker(
        loss_function="YetiRank", iterations=100, learning_rate=0.12,
        depth=6, random_seed=42, thread_count=4, verbose=False,
        allow_writing_files=False,
    )
    return ranker.fit(training_pool(days))


def evaluate():
    holdout = rows(1)
    ranker = fit([5, 3, 2])
    scores = ranker.predict(holdout["x"])
    for name, values in [("Retrieval", holdout["x"][:, FEATURES.index("prior")]),
                         ("YetiRank", scores)]:
        size, ndcg, recall = metrics(holdout, values)
        print(f"{name}  queries={size}  NDCG@10={ndcg:.8f}  Recall@100={recall:.8f}")


def train():
    Path("models").mkdir(exist_ok=True)
    fit([5, 3, 2, 1]).save_model("models/ranker.cbm")
