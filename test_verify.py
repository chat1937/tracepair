"""Offline synthetic checks. A GPU label here is a test input, never execution evidence."""
import contextlib
import copy
import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("tracepair_verify", Path(__file__).with_name("verify.py"))
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


def fixture():
    cpu = dict(schema=1, workload="tracepair-mlp-v1", fixture_sha256="abc123ef" * 8, device="cpu",
               backend="python", elapsed_ms=0.0, logits=[[1.0, -2.0, 0.0, 0.5] for _ in range(256)])
    gpu = copy.deepcopy(cpu)
    gpu.update(device="Synthetic GPU fixture", backend="pytorch-cuda", elapsed_ms=12.345)
    return cpu, gpu


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.cpu, self.gpu = fixture()

    def compare(self):
        return verify.compare(self.cpu, self.gpu)

    def test_both_gpu_backends_with_strict_device_roles(self):
        for backend in ("cuda-driver", "pytorch-cuda"):
            with self.subTest(backend=backend):
                self.gpu["backend"] = backend
                result = self.compare()
                self.assertTrue(result["ok"])
                self.assertEqual(result["gpu_backend"], backend)
                self.gpu["logits"][255][3] = 4.0
                self.assertEqual(self.compare()["outside_tolerance"], 1)
                self.gpu["logits"][255][3] = 0.5
                with self.assertRaises(ValueError):
                    verify.compare(self.cpu, dict(self.gpu, device="CPU"))
                with self.assertRaises(ValueError):
                    verify.compare(dict(self.cpu, backend=backend), self.gpu)
        for unknown in ("python", "cuda", "cuda-driver ", None, []):
            with self.assertRaises(ValueError):
                verify.compare(self.cpu, dict(self.gpu, backend=unknown))

    def test_exact_and_metadata_independent(self):
        before = copy.deepcopy(self.gpu)
        first = self.compare()
        self.assertEqual(self.gpu, before)
        self.assertTrue(first["ok"])
        self.assertEqual(first["elements"], 1024)
        self.assertEqual(first["max_abs_error"], 0)
        self.assertEqual(first["max_abs_position"], {"sample": 0, "class": 0})
        self.assertEqual(first["max_rel_error_nonzero_cpu"], 0)
        self.assertEqual(first["argmax_mismatches"], 0)
        self.gpu.update(elapsed_ms=99999.0, host_label="should not be printed")
        self.assertEqual(first, self.compare())

    def test_combined_tolerance_inclusive_and_absolute_zero(self):
        self.gpu["logits"][0] = [1.00002, -2.00003, 0.00001, 0.5]
        result = self.compare()
        self.assertTrue(result["ok"])
        self.assertEqual(result["nonzero_gpu_at_zero_cpu"], 1)
        self.gpu["logits"][0] = [1.000021, -2.000031, 0.0000101, 0.5]
        result = self.compare()
        self.assertFalse(result["ok"])
        self.assertEqual(result["outside_tolerance"], 3)
        self.assertEqual(result["affected_samples"], [0])
        self.assertEqual(result["max_abs_position"], {"sample": 0, "class": 1})

    def test_changes_across_rows_and_first_maximum(self):
        self.gpu["logits"][10][3] = 3.5
        self.gpu["logits"][255][0] = -2.0
        report = self.compare()
        self.assertEqual(report["argmax_changes"], [
            {"sample": 10, "cpu": 0, "gpu": 3}, {"sample": 255, "cpu": 0, "gpu": 3}])
        self.assertEqual(report["max_abs_position"], {"sample": 10, "class": 3})
        self.assertEqual(report["max_rel_error_nonzero_cpu"], 6)

    def test_tie_warning_without_failing_numerical_agreement(self):
        self.cpu["logits"][123] = [0.0] * 4
        self.gpu["logits"][123] = [0.0, 0.000001, 0.000001, 0.0]
        report = self.compare()
        self.assertTrue(report["ok"])
        self.assertEqual(report["argmax_changes"], [{"sample": 123, "cpu": 0, "gpu": 1}])
        self.assertTrue(report["warnings"])

    def test_zero_reference_has_no_relative_metric(self):
        self.cpu["logits"] = [[0.0] * 4 for _ in range(256)]
        self.gpu["logits"] = copy.deepcopy(self.cpu["logits"])
        self.assertIsNone(self.compare()["max_rel_error_nonzero_cpu"])

    def test_shape_and_nonfinite_rejection_both_sides(self):
        for side in (self.cpu, self.gpu):
            old = side["logits"]
            for bad in (None, old[:255], old + old[:1], old[:-1] + [[1.0]*3],
                        old[:-1] + [[1.0]*5], old[:-1] + ["1234"]):
                with self.subTest(shape=type(bad).__name__), self.assertRaises(ValueError):
                    side["logits"] = bad
                    self.compare()
            side["logits"] = old
            for value in (None, True, "0.5", float("nan"), float("inf"), -float("inf"), 10**400):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    old[255][3] = value
                    self.compare()
            old[255][3] = 0.5

    def test_headers_and_device_roles(self):
        for side in (self.cpu, self.gpu):
            for k, value in (("schema", True), ("schema", 1.0), ("workload", "other"),
                             ("fixture_sha256", "F" * 64), ("fixture_sha256", "1" * 63),
                             ("fixture_sha256", "f" * 64), ("device", " "), ("backend", "unknown"),
                             ("elapsed_ms", -1.0), ("elapsed_ms", float("nan")),
                             ("elapsed_ms", False)):
                original = side[k]
                with self.subTest(key=k, value=value), self.assertRaises(ValueError):
                    side[k] = value
                    self.compare()
                side[k] = original
            for k in list(side):
                original = side.pop(k)
                with self.subTest(missing=k), self.assertRaises(ValueError):
                    self.compare()
                side[k] = original
        for inputs in ((self.cpu, self.cpu), (self.gpu, self.cpu), (self.gpu, self.gpu)):
            with self.assertRaises(ValueError):
                verify.compare(*inputs)
        for device in ("cpu", "CPU", " cpu "):
            self.gpu["device"] = device
            with self.assertRaises(ValueError):
                self.compare()

    def test_extreme_values_report_strict_json(self):
        self.cpu["logits"][2][1] = -sys.float_info.max
        self.gpu["logits"][2][1] = sys.float_info.max
        self.cpu["logits"][4][1] = 5e-324
        self.gpu["logits"][4][1] = sys.float_info.max
        result = self.compare()
        self.assertEqual(result["max_abs_position"], {"sample": 2, "class": 1})
        self.assertFalse(result["ok"])
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_cli_statuses_and_repeatable_output(self):
        def run(args, *files):
            output = io.StringIO()
            with patch.object(Path, "read_text", side_effect=files), contextlib.redirect_stdout(output):
                code = verify.main(args)
            return code, output.getvalue()
        args = ["CPU.json", "GPU.json"]
        cpu = json.dumps(self.cpu)
        gpu = json.dumps(self.gpu)
        first = run(args, cpu, gpu)
        self.assertEqual(first, run(args, cpu, gpu))
        self.assertEqual(first[0], 0)
        self.assertEqual(json.loads(first[1])["status"], "within_tolerance")
        self.gpu["logits"][0][1] = 50.0
        self.assertEqual(run(args, cpu, json.dumps(self.gpu))[0], 1)
        for code, text in (run([]), run(args, cpu, "{"), run(args, "[]", gpu),
                           run(args, PermissionError("private path"))):
            self.assertEqual(code, 2)
            self.assertEqual(json.loads(text)["status"], "invalid_input")
            self.assertNotIn("private path", text)


if __name__ == "__main__":
    unittest.main()
