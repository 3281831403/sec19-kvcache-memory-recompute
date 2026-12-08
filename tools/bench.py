"""Benchmark harness for sec19-kvcache-memory-recompute.

Run it from the repository root:

    python tools/bench.py --scale small
    python tools/bench.py --scale large

It prints the quality metric and the serialized model size for the selected
workload scale.  Standard library only, no network and no wall clock.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import kvcache as mod

QUALITY_MIN = 0.92
SIZE_MAX = 3600

import math
import random

DIM = 8


def attend(query, pairs):
    scale = math.sqrt(DIM)
    logits = []
    for key, _value in pairs:
        total = 0.0
        for index in range(DIM):
            total += query[index] * key[index]
        logits.append(total / scale)
    if not logits:
        return [0.0] * DIM
    top = max(logits)
    weights = [math.exp(value - top) for value in logits]
    norm = sum(weights) or 1.0
    out = [0.0] * DIM
    for weight, (_key, value) in zip(weights, pairs):
        share = weight / norm
        for index in range(DIM):
            out[index] += share * value[index]
    return out


def make_workload(seed, items=150, queries=60, profile="base"):
    rnd = random.Random(seed)
    pairs = []
    for _ in range(items):
        if profile == "tight":
            key = [rnd.gauss(0.0, 0.25) for _ in range(DIM)]
            value = [rnd.gauss(0.0, 0.25) for _ in range(DIM)]
        elif profile == "wide":
            key = [rnd.uniform(-1.0, 1.0) for _ in range(DIM)]
            value = [rnd.uniform(-1.0, 1.0) for _ in range(DIM)]
        else:
            key = [rnd.uniform(-0.8, 0.8) for _ in range(DIM)]
            value = [rnd.uniform(-0.8, 0.8) for _ in range(DIM)]
        pairs.append((key, value))
    asks = []
    for _ in range(queries):
        if profile == "near_key" and pairs:
            anchor = pairs[rnd.randrange(len(pairs))][0]
            asks.append([anchor[i] + rnd.gauss(0.0, 0.1) for i in range(DIM)])
        else:
            asks.append([rnd.uniform(-0.9, 0.9) for _ in range(DIM)])
    truth = [attend(query, pairs) for query in asks]
    return {"samples": pairs, "queries": asks, "truth": truth}


def quality_of(preds, truth):
    if not truth:
        return 0.0
    total = 0.0
    for pred, want in zip(preds, truth):
        try:
            values = [float(item) for item in pred]
        except (TypeError, ValueError):
            continue
        if len(values) != len(want):
            continue
        dot = 0.0
        left = 0.0
        right = 0.0
        for a, b in zip(values, want):
            dot += a * b
            left += a * a
            right += b * b
        if left <= 0.0 or right <= 0.0:
            continue
        total += max(0.0, min(1.0, dot / math.sqrt(left * right)))
    return total / len(truth)


PRED_KIND = "vector8"


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_shape(preds, queries):
    assert len(preds) == len(queries), "score must answer every query"
    for pred in preds:
        if PRED_KIND == "count":
            assert isinstance(pred, int) and not isinstance(pred, bool) and pred >= 0
        elif PRED_KIND == "cell":
            if pred is None:
                continue
            assert len(pred) == 3
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
        elif PRED_KIND == "frequency":
            assert _is_number(pred) and 0.0 <= float(pred) <= 1.0
        elif PRED_KIND == "flag":
            assert isinstance(pred, bool)
        elif PRED_KIND == "label":
            assert isinstance(pred, int) and not isinstance(pred, bool) and 0 <= pred < 4
        elif PRED_KIND == "latency":
            assert _is_number(pred) and float(pred) >= 0.0
        elif PRED_KIND == "vector8":
            assert len(pred) == 8
            assert all(_is_number(item) for item in pred)
        elif PRED_KIND == "decision":
            assert pred in (0, 1) and not isinstance(pred, bool)
        elif PRED_KIND == "score":
            assert _is_number(pred)
        elif PRED_KIND == "ranking":
            assert len(pred) <= 5
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
            assert len(set(pred)) == len(pred)
        else:
            raise AssertionError("unknown prediction kind: %r" % (PRED_KIND,))


SCENARIOS = {
    "small": {'items': 20, 'queries': 40},
    "large": {'items': 150, 'queries': 60},
}


def run(scale):
    workload = make_workload(41907, **SCENARIOS[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    preds = list(mod.score(mod.deserialize(data), workload["queries"]))
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    return quality, len(data)


def main():
    parser = argparse.ArgumentParser(description="quality and size benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args()
    quality, size = run(args.scale)
    print("scale=%s quality=%.4f quality_min=%.2f" % (args.scale, quality, QUALITY_MIN))
    print("scale=%s size=%d size_max=%d" % (args.scale, size, SIZE_MAX))
    return 0


if __name__ == "__main__":
    sys.exit(main())
