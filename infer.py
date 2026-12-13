"""TracePair MLP v1. No models, datasets, training, downloads or network required.

Reference CPU: python infer.py --backend python --out CPU.json
NVIDIA GPU:    python infer.py --backend pytorch-cuda --out GPU.json

Public fixture contract: use a single uint32 state, initially 0x54525031.
Advance before each value with (1664525 * state + 1013904223) modulo 2**32.
Read the five highest bits, subtract 16 and divide by the tensor's denominator.
In order, row-major X[256,32]/16, W1[64,32]/64, b1[64]/32, W2[4,64]/64,
b2[4]/32. Hash their concatenated little-endian binary32 bytes without headers.

The network computes ReLU(X @ W1.T + b1) @ W2.T + b2. All intermediate
sums are exact in binary32. In units of 2**-10 a hidden sum is bounded by
32*16*16+512 = 8704. In units of 2**-16 the output is bounded by
64*8704*16+32768 = 8945664 < 2**24. The stdlib reference therefore needs
no rounding emulation, regardless of reduction order.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter_ns


WORKLOAD = "tracepair-mlp-v1"


def fixture():
    """Return plain Python lists X, W1, b1, W2, b2, with weights [out, in]."""
    state = 0x54525031

    def vector(size, denominator):
        nonlocal state
        values = []
        for _ in range(size):
            state = (1664525 * state + 1013904223) & 0xffffffff
            values.append(((state >> 27) - 16) / denominator)
        return values

    return ([vector(32, 16) for _ in range(256)],
            [vector(32, 64) for _ in range(64)], vector(64, 32),
            [vector(64, 64) for _ in range(4)], vector(4, 32))


def f32_bytes(tensor):
    values = [v for row in tensor for v in row] if isinstance(tensor[0], list) else tensor
    return struct.pack(f"<{len(values)}f", *values)


def hashes(tensors):
    inputs, *weights = map(f32_bytes, tensors)
    parameters = b"".join(weights)
    return {"fixture_sha256": sha256(inputs + parameters).hexdigest(),
            "inputs_sha256": sha256(inputs).hexdigest(),
            "weights_sha256": sha256(parameters).hexdigest()}


def python_forward(tensors):
    x, w1, b1, w2, b2 = tensors

    def linear(row, weight, bias):
        return [sum(a * b for a, b in zip(row, unit, strict=True)) + offset
                for unit, offset in zip(weight, bias, strict=True)]

    result = []
    for row in x:
        hidden = [max(0.0, value) for value in linear(row, w1, b1)]
        result.append(linear(hidden, w2, b2))
    return result


def cuda_forward(tensors):
    # Apply before the first import or CUDA context initialization in this CLI.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("pytorch-cuda requires a CUDA-enabled PyTorch installation") from exc
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("NVIDIA CUDA is unavailable. No CPU fallback was used.")
    torch.use_deterministic_algorithms(True)
    # PyTorch exposes two generations of precision controls. Do not mix them.
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        if torch.backends.cuda.matmul.fp32_precision != "ieee":
            raise RuntimeError("Unable to enforce IEEE float32 matrix multiplication")
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        if torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError("Unable to disable TF32 matrix multiplication")
    device = torch.device("cuda", torch.cuda.current_device())
    name = torch.cuda.get_device_name(device).strip()
    if not name:
        raise RuntimeError("CUDA device name unavailable")
    with torch.inference_mode():
        x, w1, b1, w2, b2 = [torch.tensor(t, dtype=torch.float32, device=device) for t in tensors]

        def forward():
            hidden = torch.relu(torch.nn.functional.linear(x, w1, b1))
            return torch.nn.functional.linear(hidden, w2, b2)

        forward()  # Untimed warm-up.
        torch.cuda.synchronize(device)
        start = perf_counter_ns()
        output = forward()
        torch.cuda.synchronize(device)
        elapsed = (perf_counter_ns() - start) / 1_000_000.0
        if output.device != device or output.dtype != torch.float32:
            raise RuntimeError("Unexpected result device or dtype")
        logits = output.cpu().tolist()
    meta = {"framework": "pytorch", "version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda), "tf32": False,
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled())}
    return name, logits, elapsed, meta


def infer(backend):
    tensors = fixture()
    if backend == "python":
        python_forward(tensors)  # Untimed warm-up.
        start = perf_counter_ns()
        logits = python_forward(tensors)
        elapsed = (perf_counter_ns() - start) / 1_000_000.0
        device = "cpu"
        meta = {"framework": "python-stdlib", "version": sys.version.split()[0],
                "arithmetic": "exact dyadic reference", "tf32": False}
    elif backend == "pytorch-cuda":
        device, logits, elapsed, meta = cuda_forward(tensors)
    else:
        raise ValueError("Unsupported backend")
    if (len(logits) != 256 or any(len(row) != 4 for row in logits)
            or any(type(v) is not float or not math.isfinite(v) for row in logits for v in row)):
        raise ValueError("Invalid logits")
    meta.update({"input_dtype": "float32", "output_dtype": "float32",
                 "timing_scope": "one warmed forward pass, excluding transfers and serialization"})
    return {"schema": 1, "workload": WORKLOAD, **hashes(tensors),
            "device": device, "backend": backend, "logits": logits,
            "logits_sha256": sha256(f32_bytes(logits)).hexdigest(),
            "elapsed_ms": elapsed, "metadata": meta}


def main():
    parser = argparse.ArgumentParser(description="Run the fixed TracePair MLP once after warm-up.")
    parser.add_argument("--backend", required=True, choices=("python", "pytorch-cuda"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = infer(args.backend)
        payload = json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=args.out.parent, mode="w", encoding="utf8", delete=False) as stream:
            temp = Path(stream.name)
            stream.write(payload)
        try:
            os.replace(temp, args.out)
        finally:
            temp.unlink(missing_ok=True)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({k: result[k] for k in ("backend", "device", "fixture_sha256",
                                            "logits_sha256", "elapsed_ms")}))


if __name__ == "__main__":
    main()
