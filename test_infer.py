"""Run with python -I -B test_infer.py. Set TRACEPAIR_TEST_CUDA=1 for the real CUDA test."""
from __future__ import annotations

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import tempfile
import unittest

BASE = Path(__file__).resolve().parent
SCRIPT = BASE / "infer.py"
M = runpy.run_path(str(SCRIPT))
FIXTURE = "1759e758c3b46d6cad878328a60d61e7bb457c2796c91f86069a4e3460a1c7e4"
INPUTS = "cc61b53d035284d1bf4c9fb1341d335c0108ee0410ac6068437a07c126d8d767"
WEIGHTS = "edc7355e22d9c5bf5c9b0721b7e72f017beda5de1c513613ddf0ee0825bdb802"
OUTPUT = "56c946d7c330cb4e761162b1003671dcfc9a75aebaf5b483c0c3a84ef925b636"


def integer_oracle():
    """Independent integer implementation, flat offsets and fixed-point arithmetic."""
    state = 0x54525031
    flat = []
    for _ in range(10564):
        state = (1664525 * state + 1013904223) % (2 ** 32)
        flat.append(state // (2 ** 27) - 16)
    result = []
    for i in range(256):
        hidden = [max(0, 32*flat[10240+j] + sum(flat[32*i+k]*flat[8192+32*j+k] for k in range(32)))
                  for j in range(64)]
        result.append([(2048*flat[10560+j] + sum(hidden[k]*flat[10304+64*j+k] for k in range(64)))
                       / 65536 for j in range(4)])
    return result


class TracePairTests(unittest.TestCase):
    def test_shapes_and_fixture_digest(self):
        x, w1, b1, w2, b2 = M["fixture"]()
        for tensor, outer, inner in [(x, 256, 32), (w1, 64, 32), (w2, 4, 64)]:
            self.assertEqual(len(tensor), outer)
            self.assertTrue(all(len(row) == inner for row in tensor))
        self.assertEqual((len(b1), len(b2)), (64, 4))
        tensors = x, w1, b1, w2, b2
        self.assertEqual(tensors, M["fixture"]())
        self.assertEqual(M["hashes"](tensors), {"fixture_sha256": FIXTURE, "inputs_sha256": INPUTS,
                                                "weights_sha256": WEIGHTS})
        w1[7][4] += 1/64
        changed = M["hashes"](tensors)
        self.assertEqual(changed["inputs_sha256"], INPUTS)
        self.assertNotEqual(changed["weights_sha256"], WEIGHTS)
        self.assertNotEqual(changed["fixture_sha256"], FIXTURE)

    def check_result(self, obj):
        self.assertEqual((obj["schema"], obj["workload"]), (1, "tracepair-mlp-v1"))
        self.assertEqual(obj["fixture_sha256"], FIXTURE)
        self.assertEqual(obj["inputs_sha256"], INPUTS)
        self.assertEqual(obj["weights_sha256"], WEIGHTS)
        self.assertEqual(obj["logits_sha256"], OUTPUT)
        self.assertEqual(len(obj["logits"]), 256)
        self.assertTrue(all(len(row) == 4 for row in obj["logits"]))
        flat = [v for row in obj["logits"] for v in row]
        self.assertTrue(all(type(v) is float and math.isfinite(v) for v in flat))
        self.assertEqual(sha256(struct.pack("<1024f", *flat)).hexdigest(), OUTPUT)
        self.assertIsInstance(obj["elapsed_ms"], float)
        self.assertTrue(0 <= obj["elapsed_ms"] < math.inf)
        self.assertFalse(obj["metadata"]["tf32"])

    def test_python_matches_all_integer_oracle_logits(self):
        was_loaded = "torch" in sys.modules
        result = M["infer"]("python")
        self.assertEqual("torch" in sys.modules, was_loaded)
        self.check_result(result)
        self.assertEqual(result["logits"], integer_oracle())
        self.assertEqual(result["device"], "cpu")
        self.assertEqual(result["backend"], "python")

    def test_cpu_isolated_cli_and_determinism(self):
        with tempfile.TemporaryDirectory(dir=BASE) as temp:
            out = Path(temp) / "CPU.json"
            cmd = [sys.executable, "-I", "-B", "-S", str(SCRIPT), "--backend", "python", "--out", str(out)]
            digests = []
            for _ in range(2):
                run = subprocess.run(cmd, cwd=temp, capture_output=True, timeout=20, check=True)
                data = json.loads(out.read_bytes())
                self.check_result(data)
                self.assertEqual(json.loads(run.stdout)["logits_sha256"], data["logits_sha256"])
                digests.append(data["logits"])
            self.assertEqual(*digests)

    def test_no_cpu_fallback_in_isolated_python(self):
        with tempfile.TemporaryDirectory(dir=BASE) as temp:
            out = Path(temp) / "GPU.json"
            cmd = [sys.executable, "-I", "-B", "-S", str(SCRIPT), "--backend", "pytorch-cuda", "--out", str(out)]
            failed = subprocess.run(cmd, cwd=temp, capture_output=True, timeout=20)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn(b"CUDA", failed.stderr)
            self.assertFalse(out.exists())

    @unittest.skipUnless(os.environ.get("TRACEPAIR_TEST_CUDA") == "1", "optional CUDA hardware check")
    def test_real_cuda(self):
        result = M["infer"]("pytorch-cuda")
        self.check_result(result)
        self.assertEqual(result["backend"], "pytorch-cuda")
        self.assertTrue(result["device"] and result["device"] != "cpu")
        self.assertEqual(result["logits"], integer_oracle())


if __name__ == "__main__":
    unittest.main(verbosity=2)
