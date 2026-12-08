"""Benchmark for the queue redelivery guard."""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import dedupwindow as mod

QUALITY_MIN = 0.90
SIZE_MAX = 180

QUEUES = ("billing", "search", "feed", "sync", "export", "import", "notify")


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


def build(scale):
    if scale == "small":
        seed, queues, traces, length, low, high = 961, 3, 4, 18, 2, 6
    else:
        seed, queues, traces, length, low, high = 962, 6, 8, 30, 3, 10
    rnd = random.Random(seed)
    windows = {queue: rnd.randint(low, high) for queue in QUEUES[:queues]}

    def body(count):
        ids = []
        for _ in range(count):
            if ids and rnd.random() < 0.5:
                ids.append(rnd.choice(ids[-6:]))
            else:
                ids.append(rnd.randrange(1, 60))
        return ids

    def trace(queue):
        window = windows[queue]
        ids = body(length)
        ids.extend(_probe_tail(400, window))
        return {"queue": queue, "ids": ids, "kept": _kept(ids, window)}

    rows = []
    order = sorted(windows)
    for index in range(max(traces, len(order))):
        rows.append(trace(order[index % len(order)]))
    asked = []
    truth = []
    for _ in range(max(8, traces + 2)):
        queue = rnd.choice(order)
        window = windows[queue]
        ids = body(length)
        ids.extend(_probe_tail(500, window))
        asked.append({"queue": queue, "ids": ids})
        truth.append(_deliver(ids, window))
    return rows, asked, truth


def quality_of(preds, truth):
    exact = sum(1 for pred, want in zip(preds, truth) if list(pred) == list(want))
    return exact / float(len(truth)) if truth else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    for scale in scales:
        samples, queries, truth = build(scale)
        model = mod.fit(samples)
        data = mod.serialize(model)
        restored = mod.deserialize(data)
        preds = mod.score(restored, queries)
        quality = quality_of(preds, truth)
        status = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
        print("scale=%-5s samples=%-4d queries=%-3d quality=%.4f size=%d "
              "quality_min=%.2f size_max=%d -> %s"
              % (scale, len(samples), len(queries), quality, len(data),
                 QUALITY_MIN, SIZE_MAX, status))


if __name__ == "__main__":
    main()
