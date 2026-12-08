"""Compressed KV cache for the long-context attention service.

The service keeps every historical (key, value) pair in the resident cache
and answers a query by softmax-weighted aggregation of the values.  The
initial implementation kept only the first ``_SLOTS`` entries and emitted
verbose JSON, so at 150+ entries the scored (restored) cache was a biased
subset and direction fidelity collapsed while the artifact grew.

This module keeps *all* entries but exports them in a compact, deterministic
binary container:

* coordinates are symmetrically quantized to signed integer codes with one
  scale per (side, dimension), which is near-lossless for the cosine-based
  output fidelity metric;
* codes are bit-packed (default 8 bits, with an automatic coarser fallback
  when the entry count would otherwise push the artifact past the byte
  budget);
* ``serialize``/``deserialize`` are exact, byte-for-byte deterministic round
  trips of the exported cache, and ``score`` always runs on the restored
  copy -- matching the acceptance flow.

Standard library only.
"""

import math
import struct

MAGIC = b"KVC1"
FORMAT_VERSION = 1

#: Hard artifact budget from the task contract (serialized bytes).
SIZE_BUDGET = 3600

#: Quantization bit widths tried from finest to coarsest.  8-bit symmetric
#: quantization is effectively lossless for this workload; coarser widths are
#: only an adaptive safety net for entry counts far beyond the tested range.
_BIT_CANDIDATES = (8, 6, 5, 4)

_DEFAULT_DIM = 8


# ---------------------------------------------------------------------------
# Attention (kept identical to the reference computation in the tests)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Quantization and bit packing
# ---------------------------------------------------------------------------

def _quantize_vectors(vectors, dim, bits):
    """Return (scales, unsigned-packed codes) for a list of dim-vectors.

    Symmetric quantization: ``scale[d] = max|x| / qmax`` with
    ``qmax = 2**(bits-1) - 1``; signed code ``q`` in ``[-qmax, qmax]`` is
    stored as the unsigned offset ``q + qmax`` in ``[0, 2*qmax]`` which
    always fits in ``bits``.
    """
    qmax = (1 << (bits - 1)) - 1
    scales = []
    for d in range(dim):
        peak = 0.0
        for vector in vectors:
            magnitude = abs(vector[d])
            if magnitude > peak:
                peak = magnitude
        scales.append(peak / qmax if peak > 0.0 else 1.0)

    offset = qmax
    unsigned_codes = []
    for vector in vectors:
        for d in range(dim):
            scaled = vector[d] / scales[d]
            magnitude = abs(scaled)
            code = int(math.floor(magnitude + 0.5))  # round half away from zero
            if code > qmax:
                code = qmax
            if scaled < 0.0:
                code = -code
            unsigned_codes.append(code + offset)
    return scales, unsigned_codes


def _pack_bits(values, bits):
    """Pack unsigned ``bits``-wide integers LSB-first into bytes."""
    mask = (1 << bits) - 1
    packed = bytearray()
    accumulator = 0
    valid_bits = 0
    for value in values:
        accumulator |= (value & mask) << valid_bits
        valid_bits += bits
        while valid_bits >= 8:
            packed.append(accumulator & 0xFF)
            accumulator >>= 8
            valid_bits -= 8
    if valid_bits:
        packed.append(accumulator & 0xFF)
    return bytes(packed)


def _unpack_bits(data, count, bits):
    """Inverse of :func:`_pack_bits`; returns the unsigned codes."""
    mask = (1 << bits) - 1
    codes = []
    accumulator = 0
    valid_bits = 0
    byte_index = 0
    for _ in range(count):
        while valid_bits < bits:
            accumulator |= data[byte_index] << valid_bits
            byte_index += 1
            valid_bits += 8
        codes.append(accumulator & mask)
        accumulator >>= bits
        valid_bits -= bits
    return codes


def _encoded_length(n, dim, bits):
    """Exact serialized length for the chosen bit width."""
    code_bytes_per_side = (n * dim * bits + 7) // 8
    header = 10 + 8 * dim  # magic/version/n/dim/bits/flags + 2*dim float32 scales
    return header + 2 * code_bytes_per_side


def _choose_bits(n, dim):
    """Pick the finest bit width whose artifact fits the size budget."""
    for bits in _BIT_CANDIDATES:
        if _encoded_length(n, dim, bits) <= SIZE_BUDGET:
            return bits
    # Extremely large caches: use the coarsest packing anyway; the contract
    # workloads (n <= 160) always take the 8-bit branch.
    return _BIT_CANDIDATES[-1]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _materialize(samples):
    pairs = []
    for key, value in samples:
        pairs.append(([float(item) for item in key],
                      [float(item) for item in value]))
    return pairs


def fit(samples):
    """Build the compressed resident cache from ``(key, value)`` pairs.

    The returned model is the canonical compressed representation; it is
    deterministic for a given input and contains no randomness.
    """
    pairs = _materialize(samples)
    n = len(pairs)
    dim = len(pairs[0][0]) if n else _DEFAULT_DIM

    key_vectors = [key for key, _value in pairs]
    value_vectors = [value for _key, value in pairs]

    bits = _choose_bits(n, dim)
    key_scales, key_codes = _quantize_vectors(key_vectors, dim, bits)
    value_scales, value_codes = _quantize_vectors(value_vectors, dim, bits)

    return {
        "format": "kvcache-q",
        "version": FORMAT_VERSION,
        "n": n,
        "dim": dim,
        "bits": bits,
        "key_scales": key_scales,
        "value_scales": value_scales,
        "key_codes": key_codes,
        "value_codes": value_codes,
    }


def serialize(model):
    """Export the compressed cache as deterministic opaque bytes."""
    if "n" not in model:
        # Also accept a restored ``{"pairs": [...]}`` model.
        model = fit(model.get("pairs", []))

    n = int(model["n"])
    dim = int(model["dim"])
    bits = int(model["bits"])

    key_scales = [float(s) for s in model["key_scales"]]
    value_scales = [float(s) for s in model["value_scales"]]

    key_blob = _pack_bits(model["key_codes"], bits)
    value_blob = _pack_bits(model["value_codes"], bits)

    out = bytearray()
    out += MAGIC
    out.append(FORMAT_VERSION)
    out += struct.pack("<H", n)
    out.append(dim & 0xFF)
    out.append(bits & 0xFF)
    out.append(0)  # reserved flags
    out += struct.pack("<%df" % (2 * dim), *(key_scales + value_scales))
    out += key_blob
    out += value_blob
    return bytes(out)


def deserialize(data):
    """Restore a cache previously produced by :func:`serialize`.

    Returns the classic ``{"pairs": [(key, value), ...]}`` model with
    dequantized float vectors; scoring the restored copy is the scored path.
    """
    blob = bytes(data)
    if len(blob) < 10 or blob[:4] != MAGIC:
        raise ValueError("not a kvcache serialized artifact")
    version = blob[4]
    if version != FORMAT_VERSION:
        raise ValueError("unsupported kvcache format version: %r" % (version,))

    n = struct.unpack_from("<H", blob, 5)[0]
    dim = blob[7]
    bits = blob[8]
    if dim == 0:
        raise ValueError("invalid kvcache dimension")

    scales_offset = 10
    scales = struct.unpack_from("<%df" % (2 * dim), blob, scales_offset)
    key_scales = scales[:dim]
    value_scales = scales[dim:]

    code_count = n * dim
    key_bytes_len = (code_count * bits + 7) // 8
    value_bytes_len = key_bytes_len
    key_offset = scales_offset + 4 * (2 * dim)
    value_offset = key_offset + key_bytes_len

    key_unsigned = _unpack_bits(
        blob[key_offset:key_offset + key_bytes_len], code_count, bits)
    value_unsigned = _unpack_bits(
        blob[value_offset:value_offset + value_bytes_len], code_count, bits)

    qmax = (1 << (bits - 1)) - 1
    pairs = []
    for i in range(n):
        base = i * dim
        key = [
            (key_unsigned[base + d] - qmax) * key_scales[d]
            for d in range(dim)
        ]
        value = [
            (value_unsigned[base + d] - qmax) * value_scales[d]
            for d in range(dim)
        ]
        pairs.append((key, value))
    return {"pairs": pairs}


def _pairs_from_compact(model):
    """Allow scoring a freshly fitted compact model as well."""
    n = int(model["n"])
    dim = int(model["dim"])
    bits = int(model["bits"])
    qmax = (1 << (bits - 1)) - 1
    key_scales = model["key_scales"]
    value_scales = model["value_scales"]
    key_codes = model["key_codes"]
    value_codes = model["value_codes"]
    pairs = []
    for i in range(n):
        base = i * dim
        key = [(key_codes[base + d] - qmax) * key_scales[d] for d in range(dim)]
        value = [(value_codes[base + d] - qmax) * value_scales[d] for d in range(dim)]
        pairs.append((key, value))
    return pairs


def score(model, queries):
    """Attend every query against the cache held by ``model``."""
    pairs = model.get("pairs")
    if pairs is None:
        pairs = _pairs_from_compact(model)
    return [_attend([float(item) for item in query], pairs) for query in queries]
