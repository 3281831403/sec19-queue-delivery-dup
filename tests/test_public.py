"""Queue redelivery guard: delivered sequence against window table bytes.

Every case builds the model, serializes it, restores it from those bytes and
only then scores the queries, so both objectives are measured on the shipped
snapshot and never on in-process state.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import dedupwindow as mod

QUALITY_MIN = 0.9
SIZE_MAX = 180


QUEUES = ("orders", "payments", "shipments", "emails", "audit", "media")


def _deliver(ids, window):
    out = []
    last = {}
    for index, mid in enumerate(ids):
        previous = last.get(mid)
        if previous is None or index - previous > window:
            out.append(mid)
        last[mid] = index
    return out


def _kept(ids, window):
    out = []
    last = {}
    for index, mid in enumerate(ids):
        previous = last.get(mid)
        out.append(1 if previous is None or index - previous > window else 0)
        last[mid] = index
    return out


def _probe_tail(base, window):
    tail = [base + 1 + step for step in range(window + 3)]
    rows = list(tail)
    rows.append(tail[3])
    rows.append(tail[2])
    return rows


def make_workload(seed=1, queues=4, traces=6, length=24, window_low=2,
                  window_high=8, empty=False):
    rnd = random.Random(seed)
    windows = {queue: rnd.randint(window_low, window_high) for queue in QUEUES[:queues]}

    def trace(queue):
        window = windows[queue]
        ids = [rnd.randrange(1, 40) for _ in range(length)]
        ids.extend(_probe_tail(200, window))
        return {"queue": queue, "ids": ids, "kept": _kept(ids, window)}

    rows = []
    if not empty:
        order = sorted(windows)
        plan = [order[index % len(order)] for index in range(max(traces, len(order)))]
        rows = [trace(queue) for queue in plan]
    queries = []
    truth = []
    for _ in range(max(6, traces)):
        queue = rnd.choice(sorted(windows))
        window = windows[queue]
        ids = [rnd.randrange(1, 40) for _ in range(length)]
        ids.extend(_probe_tail(300, window))
        queries.append({"queue": queue, "ids": ids})
        truth.append(_deliver(ids, window))
    return {"samples": rows, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    exact = sum(1 for pred, want in zip(preds, truth) if list(pred) == list(want))
    return exact / float(len(truth)) if truth else 0.0


CASES = [
    dict(seed=1201, queues=4, traces=6),
    dict(seed=1202, queues=6, traces=8, window_low=1, window_high=5),
    dict(seed=1203, queues=3, traces=5, window_low=6, window_high=12, length=30),
    dict(seed=1204, queues=5, traces=4, length=16),
    dict(seed=1205, queues=6, traces=7, window_low=2, window_high=9, length=28),
]


def check_preds(preds, workload):
    for pred, query in zip(preds, workload["queries"]):
        assert isinstance(pred, list)
        assert all(isinstance(mid, int) for mid in pred)
        assert all(mid in query["ids"] for mid in pred)


def measure(**options):
    workload = make_workload(**options)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every query"
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(**options):
    quality, size = measure(**options)
    assert quality >= QUALITY_MIN, "quality %.4f below %.4f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)


def accepted(quality, size):
    return quality >= QUALITY_MIN and size <= SIZE_MAX


def test_baseline_windows():
    assert_balanced(**CASES[0])


def test_short_windows():
    assert_balanced(**CASES[1])


def test_long_windows():
    assert_balanced(**CASES[2])


def test_short_traces():
    assert_balanced(**CASES[3])


def test_roundtrip_is_deterministic():
    workload = make_workload(**CASES[4])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    assert data == mod.serialize(mod.fit(workload["samples"]))
    restored = mod.deserialize(data)
    assert mod.score(restored, workload["queries"]) == mod.score(model, workload["queries"])
    quality = quality_of(mod.score(restored, workload["queries"]), workload["truth"])
    assert quality >= QUALITY_MIN
    assert len(data) <= SIZE_MAX
