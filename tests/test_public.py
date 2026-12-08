"""Public acceptance tests for sec19-kvcache-memory-recompute.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it, scores through the restored copy and then asserts the two
objectives together: the quality floor and the serialized size ceiling.
"""

import json
import math
import random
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


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = list(mod.score(restored, workload["queries"]))
    check_shape(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f for seed %s" % (quality, QUALITY_MIN, seed)
    assert size <= SIZE_MAX, "size %d above %d for seed %s" % (size, SIZE_MAX, seed)
    return quality, size


def test_cache_baseline():
    assert_balanced(1961, items=150, queries=60)


def test_wide_value_range():
    assert_balanced(1962, items=160, queries=60, profile='wide')


def test_tight_cache():
    assert_balanced(1963, items=140, queries=60, profile='tight')


def test_roundtrip_cache():
    workload = make_workload(1964, items=155, queries=60)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = list(mod.score(mod.deserialize(data_first), workload["queries"]))
    again = list(mod.score(mod.deserialize(data_second), workload["queries"]))
    assert preds == again, "restored models must score identically"
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert len(data_first) <= SIZE_MAX, "size %d above %d" % (len(data_first), SIZE_MAX)
    assert len(preds) == len(workload["queries"])


def test_queries_near_keys():
    assert_balanced(1965, items=150, queries=70, profile='near_key')

