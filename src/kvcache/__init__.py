"""KV cache (initial implementation).

The resident cache owns a fixed number of slots, which keeps the artifact inside
the memory budget reserved for it on the node.
"""

import json
import math

_SLOTS = 24
_DIM = 8


def _attend(query, pairs):
    dim = len(query)
    scale = math.sqrt(dim) or 1.0
    logits = []
    for key, _value in pairs:
        total = 0.0
        for index in range(dim):
            total += query[index] * key[index]
        logits.append(total / scale)
    if not logits:
        return [0.0] * dim
    top = max(logits)
    weights = [math.exp(value - top) for value in logits]
    norm = sum(weights) or 1.0
    out = [0.0] * dim
    for weight, (_key, value) in zip(weights, pairs):
        share = weight / norm
        for index in range(dim):
            out[index] += share * value[index]
    return out


def fit(samples):
    pairs = []
    for key, value in list(samples)[:_SLOTS]:
        pairs.append([
            [round(float(item), 3) for item in key],
            [round(float(item), 3) for item in value],
        ])
    return {"pairs": pairs}


def score(model, queries):
    pairs = model["pairs"]
    out = []
    for query in queries:
        vector = [float(item) for item in query]
        out.append(_attend(vector, pairs))
    return out


def serialize(model):
    return json.dumps(model, separators=(",", ":")).encode("utf-8")


def deserialize(data):
    raw = json.loads(data.decode("utf-8"))
    return {"pairs": [[[float(item) for item in pair[0]], [float(item) for item in pair[1]]]
                      for pair in raw["pairs"]]}
