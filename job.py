"""One finite check for GPU workers. Emit a public candidate record for independent replay."""
import json
import platform
import sys
from infer import infer
from native import run
from verify import compare


def main():
    reference = infer("python")
    candidate = run()
    report = compare(reference, candidate)
    print(json.dumps({"python": platform.python_version(), "reference_sha256": reference["logits_sha256"],
                      "comparison": report}, allow_nan=False), file=sys.stderr)
    print(json.dumps(candidate, allow_nan=False, separators=(",", ":")))
    return 0 if report["ok"] and not report["argmax_changes"] else 1


if __name__ == "__main__":
    sys.exit(main())
