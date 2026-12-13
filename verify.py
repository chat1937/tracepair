"""Compare TracePair outputs with Python as the reference, offline.

Usage: python verify.py CPU.json GPU.json
GPU results may come from PyTorch CUDA or the native CUDA driver.
Exit 0 for numerical agreement, 1 for differences, 2 for invalid inputs.
Positions are zero-based. Argmax ties select the first class. Neither a matching
digest field nor numerical agreement authenticates a device or an execution.
"""
import json
import math
import re
import sys
from decimal import Decimal, localcontext
from pathlib import Path

WORKLOAD = "tracepair-mlp-v1"
GPU_BACKENDS = ("pytorch-cuda", "cuda-driver")
SAMPLES, CLASSES = 256, 4
ATOL = RTOL = 1e-5
LIMIT = "Numerical comparison only. Fixture digests and device labels are self-reported. No execution is authenticated."


def number(value, field):
    if type(value) not in (float, int):
        raise ValueError(field + " must be a finite number")
    try:
        value = float(value)
    except OverflowError:
        raise ValueError(field + " exceeds the finite float range") from None
    if not math.isfinite(value):
        raise ValueError(field + " must be finite")
    return value


def validate(obj, side):
    if not isinstance(obj, dict):
        raise ValueError(side + " input must be a JSON object")
    if type(obj.get("schema")) is not int or obj["schema"] != 1:
        raise ValueError(side + " schema must be integer 1")
    if obj.get("workload") != WORKLOAD:
        raise ValueError(side + " workload must be " + WORKLOAD)
    sig = obj.get("fixture_sha256")
    if not isinstance(sig, str) or not re.fullmatch(r"[0-9a-f]{64}", sig):
        raise ValueError(side + " requires a 64-character lowercase hex fixture_sha256")
    device = obj.get("device")
    if not isinstance(device, str) or not device.strip():
        raise ValueError(side + " device name is required")
    if side == "CPU":
        if device != "cpu" or obj.get("backend") != "python":
            raise ValueError("CPU input requires device cpu and backend python")
    elif device.strip().casefold() == "cpu" or obj.get("backend") not in GPU_BACKENDS:
        raise ValueError("GPU input requires a non-CPU device and backend pytorch-cuda or cuda-driver")
    if number(obj.get("elapsed_ms"), side + " elapsed_ms") < 0:
        raise ValueError(side + " elapsed_ms must be nonnegative")
    matrix = obj.get("logits")
    if not isinstance(matrix, list) or len(matrix) != SAMPLES:
        raise ValueError(side + " logits must contain exactly 256 rows")
    result = []
    for i, row in enumerate(matrix):
        if not isinstance(row, list) or len(row) != CLASSES:
            raise ValueError(f"{side} logits[{i}] must contain exactly 4 values")
        result.append([number(v, f"{side} logits[{i}][{j}]") for j, v in enumerate(row)])
    return result


def metric(value):
    """Use a decimal string for a positive extreme outside JSON float range."""
    if value is None:
        return None
    f = float(value)
    if not math.isfinite(f) or (not f and value):
        return format(value, ".16E")
    return f


def compare(cpu, gpu):
    """Return deterministic metrics. No timing, paths, raw logits or free-form metadata."""
    reference = validate(cpu, "CPU")
    candidate = validate(gpu, "GPU")
    if cpu["fixture_sha256"] != gpu["fixture_sha256"]:
        raise ValueError("fixture_sha256 mismatch")
    failed = zero_differences = 0
    maximum = max_relative = None
    position = None
    changed, affected = [], []
    # Decimal arithmetic avoids binary cutoff noise and overflow on opposite
    # finite extremes. The operands use the shortest round-trip float strings.
    with localcontext() as ctx:
        ctx.prec = 50
        atol, rtol = Decimal(str(ATOL)), Decimal(str(RTOL))
        for i, (a, b) in enumerate(zip(reference, candidate)):
            old, new = a.index(max(a)), b.index(max(b))
            if old != new:
                changed.append({"sample": i, "cpu": old, "gpu": new})
            before = failed
            for j, (x, y) in enumerate(zip(a, b)):
                x, y = Decimal(str(x)), Decimal(str(y))
                delta = abs(y - x)
                if maximum is None or delta > maximum:
                    maximum = delta
                    position = {"sample": i, "class": j}
                if x:
                    relative = delta / abs(x)
                    if max_relative is None or relative > max_relative:
                        max_relative = relative
                elif delta:
                    zero_differences += 1
                if delta > atol + rtol * abs(x):
                    failed += 1
            if failed != before:
                affected.append(i)
    return {
        "schema": 1, "workload": WORKLOAD, "fixture_sha256": cpu["fixture_sha256"],
        "ok": failed == 0, "status": "within_tolerance" if not failed else "outside_tolerance",
        "reference": "cpu", "gpu_backend": gpu["backend"],
        "atol": ATOL, "rtol": RTOL, "elements": SAMPLES * CLASSES,
        "outside_tolerance": failed, "affected_samples": affected,
        "index_base": 0, "max_abs_error": metric(maximum), "max_abs_position": position,
        "max_rel_error_nonzero_cpu": metric(max_relative),
        "nonzero_gpu_at_zero_cpu": zero_differences,
        "argmax_tie_break": "first class", "argmax_mismatches": len(changed),
        "argmax_changes": changed,
        "warnings": ["Review changed top classes, including near ties."] if changed else [],
        "scope": LIMIT,
    }


def read_file(path, side):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (ValueError, OSError, RecursionError):
        raise ValueError(side + " file must be readable UTF-8 JSON") from None


def main(args):
    try:
        if len(args) != 2:
            raise ValueError("Usage: python verify.py CPU.json GPU.json")
        output = compare(read_file(args[0], "CPU"), read_file(args[1], "GPU"))
        code = 0 if output["ok"] else 1
    except ValueError as exc:
        output = {"ok": False, "status": "invalid_input", "error": str(exc), "scope": LIMIT}
        code = 2
    print(json.dumps(output, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
