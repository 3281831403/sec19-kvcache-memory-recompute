"""End-to-end verification sweep for the compressed KV cache.

Runs the exact acceptance pipeline (fixed-seed workload -> fit -> serialize
-> deserialize -> score on the restored copy -> cosine fidelity) across:

1. the five graded scenarios (seeds 1961-1965);
2. a table of entry counts (the "few vs many entries" closing check);
3. a broad fixed-seed sweep over every workload profile;
4. oversized caches that exercise the adaptive bit-width fallback.

Standard library only.  Run from the repository root:

    python3 tools/verify_sweep.py
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import kvcache as mod  # noqa: E402
import test_public as tp  # noqa: E402

QUALITY_MIN = tp.QUALITY_MIN
SIZE_MAX = tp.SIZE_MAX


def cosine_list(preds, truth):
    values = []
    for pred, want in zip(preds, truth):
        vec = [float(item) for item in pred]
        dot = sum(a * b for a, b in zip(vec, want))
        left = sum(a * a for a in vec)
        right = sum(b * b for b in want)
        if left <= 0.0 or right <= 0.0:
            values.append(0.0)
        else:
            values.append(max(0.0, min(1.0, dot / math.sqrt(left * right))))
    return values


def run_one(seed, items, queries, profile):
    workload = tp.make_workload(seed, items=items, queries=queries, profile=profile)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = list(mod.score(restored, workload["queries"]))
    cos = cosine_list(preds, workload["truth"])
    quality = sum(cos) / len(cos)
    # The encoder's chosen width is visible after restore via the blob?  We
    # report it from the fitted model instead (same choice serialize uses).
    return {
        "quality": quality,
        "min_cos": min(cos),
        "size": len(data),
        "bits": model["bits"],
        "n": items,
        "queries": queries,
        "profile": profile,
        "seed": seed,
    }


def print_row(tag, r):
    print("  %-26s n=%3d q=%2d %-8s seed=%-5d bits=%d  quality=%.6f min=%.6f  size=%5d/%d  %s"
          % (tag, r["n"], r["queries"], r["profile"], r["seed"], r["bits"],
             r["quality"], r["min_cos"], r["size"], SIZE_MAX,
             "OK" if r["quality"] >= QUALITY_MIN and r["size"] <= SIZE_MAX else "FAIL"))


def main():
    failures = []

    print("== 1. graded acceptance scenarios (seeds 1961-1965) ==")
    graded = [
        ("test_cache_baseline", 1961, 150, 60, "base"),
        ("test_wide_value_range", 1962, 160, 60, "wide"),
        ("test_tight_cache", 1963, 140, 60, "tight"),
        ("test_roundtrip_cache", 1964, 155, 60, "base"),
        ("test_queries_near_keys", 1965, 150, 70, "near_key"),
    ]
    for tag, seed, items, queries, profile in graded:
        r = run_one(seed, items, queries, profile)
        print_row(tag, r)
        if not (r["quality"] >= QUALITY_MIN and r["size"] <= SIZE_MAX):
            failures.append(tag)

    print()
    print("== 2. entry-count curve at bench seed 41907 (base profile, 60 queries) ==")
    for items in (5, 10, 20, 40, 60, 80, 100, 120, 150, 160, 200, 220):
        r = run_one(41907, items, 60, "base")
        print_row("count-curve", r)
        if items <= 160 and not (r["quality"] >= QUALITY_MIN and r["size"] <= SIZE_MAX):
            failures.append("curve-n=%d" % items)
        if r["size"] > SIZE_MAX:
            failures.append("size-curve-n=%d" % items)

    print()
    print("== 3. broad fixed-seed sweep (seeds 0..199, n=150) ==")
    worst = {}
    for profile in ("base", "wide", "tight", "near_key"):
        worst_q = 1.0
        worst_r = None
        max_size = 0
        for seed in range(200):
            r = run_one(seed, 150, 60, profile)
            worst_q = min(worst_q, r["quality"])
            if worst_r is None or r["quality"] < worst_r["quality"]:
                worst_r = r
            max_size = max(max_size, r["size"])
            if r["quality"] < QUALITY_MIN or r["size"] > SIZE_MAX:
                failures.append("sweep-%s-seed=%d" % (profile, seed))
        print("  profile=%-8s worst_quality=%.6f (seed=%d, min_query_cos=%.6f) "
              "max_size=%d bits=%d"
              % (profile, worst_q, worst_r["seed"], worst_r["min_cos"],
                 max_size, worst_r["bits"]))

    print()
    print("== 4. oversized caches: adaptive bit-width fallback (size cap only) ==")
    for items in (221, 250, 300, 400):
        r = run_one(777, items, 40, "base")
        print_row("oversize", r)
        if r["size"] > SIZE_MAX:
            failures.append("oversize-n=%d" % items)

    print()
    print("== 5. determinism ==")
    workload = tp.make_workload(1961, items=150, queries=60)
    d1 = mod.serialize(mod.fit(workload["samples"]))
    d2 = mod.serialize(mod.fit(workload["samples"]))
    p1 = list(mod.score(mod.deserialize(d1), workload["queries"]))
    p2 = list(mod.score(mod.deserialize(d2), workload["queries"]))
    deterministic = d1 == d2 and p1 == p2
    print("  serialize bytes identical across fits: %s" % (d1 == d2))
    print("  restored scores identical across round trips: %s" % (p1 == p2))
    if not deterministic:
        failures.append("determinism")

    print()
    if failures:
        print("SWEEP FAILED: %d issue(s): %s" % (len(failures), failures[:10]))
        return 1
    print("ALL SWEEP CHECKS PASSED: quality >= %.2f and size <= %d in every required run."
          % (QUALITY_MIN, SIZE_MAX))
    return 0


if __name__ == "__main__":
    sys.exit(main())
