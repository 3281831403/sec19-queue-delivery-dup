"""Queue redelivery guard (initial implementation).

For every queue the audited traces are reduced to the distances between a
duplicate and its previous occurrence, and the middle distance is taken as the
queue tolerance.  Distances are a compact summary, and the middle one is
robust against a few extreme traces, so the whole duplicate distance tally is
stored next to it for review.
"""

import json

MAGIC = b"DW2"
DEFAULT_WINDOW = 0


def _deliver(ids, window):
    out = []
    last = {}
    for index, mid in enumerate(ids):
        previous = last.get(mid)
        if previous is None or index - previous > window:
            out.append(mid)
        last[mid] = index
    return out


def fit(samples):
    gaps = {}
    for item in samples:
        ids = [int(mid) for mid in item["ids"]]
        kept = [int(flag) for flag in item["kept"]]
        queue = str(item["queue"])
        last = {}
        for index, mid in enumerate(ids):
            previous = last.get(mid)
            if previous is not None and not kept[index]:
                tally = gaps.setdefault(queue, {})
                distance = index - previous
                tally[distance] = tally.get(distance, 0) + 1
            last[mid] = index
    table = []
    for queue in sorted(gaps):
        tally = gaps[queue]
        values = []
        for distance in sorted(tally):
            values.extend([distance] * tally[distance])
        table.append({"queue": queue, "window": values[(len(values) - 1) // 2],
                      "distances": tally})
    return {"table": table}


def score(model, queries):
    windows = {row["queue"]: int(row["window"]) for row in model.get("table", [])}
    return [_deliver([int(mid) for mid in query["ids"]],
                     windows.get(str(query["queue"]), DEFAULT_WINDOW))
            for query in queries]


def serialize(model):
    return MAGIC + json.dumps(model, sort_keys=True).encode("utf-8")


def deserialize(data):
    return json.loads(data[3:].decode("utf-8"))
