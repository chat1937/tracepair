# TracePair

Can two GPU workers reproduce one inference result? TracePair produces small JSON records that can be checked offline against an exact CPU reference. This is a first experiment for the Decentralize AI Hackathon. The included example used one local NVIDIA RTX 5070. No hosted GPU result is claimed.

## Reproduce

Use Python 3.10+ on a 64-bit host. The core has no package dependencies. Start in the repository root.

    python -B -m unittest discover -v
    python infer.py --backend python --out reference.json
    python verify.py reference.json examples/GPU.json

For a fresh run on a compatible NVIDIA device with a CUDA driver supporting PTX 7 and sm_75 or newer, use

    python native.py --out candidate.json
    python verify.py reference.json candidate.json

For one bounded worker run use the command below with a shell that preserves UTF-8. Standard output is the candidate JSON. Standard error includes the comparison. Recheck the candidate on the receiving machine with a fresh reference. The optional Dockerfile takes a PYTHON_IMAGE build argument for a trusted Linux Python image pinned by digest. It expects an NVIDIA container runtime with driver access. Limit the job externally as well. The recipe has not yet been tested in a container.

    python -B job.py > worker.json

An independent optional backend needs CUDA-enabled PyTorch. It exits when CUDA is unavailable. Set TRACEPAIR_TEST_CUDA=1 to enable its integration test.

    python infer.py --backend pytorch-cuda --out framework.json
    python verify.py reference.json framework.json

## What is checked

The fixture generator in infer.py constructs all inputs and weights with a fixed integer sequence. Its two dense layers map 32 inputs to 64 hidden units and four outputs per sample. Dyadic values and bounded accumulators make the Python reference exact for this fixture. The reference output SHA-256 over little-endian float32 bytes is 56c946d7c330cb4e761162b1003671dcfc9a75aebaf5b483c0c3a84ef925b636.

The comparator checks 256 rows of four finite numbers and matching fixture IDs. It flags absolute differences above 0.00001 + 0.00001 × abs(reference). Class changes are reported separately. Exit codes are 0 for agreement within tolerance, 1 for differences and 2 for invalid data. A CPU-only reader can replay both supplied records.

    python verify.py examples/CPU.json examples/GPU.json

The included run had zero maximum absolute error and zero changed top classes. As a negative control, adding 0.125 to sample 33, class 1 of the candidate invalidated the comparison and identified row 33. Indices start at zero.

## Boundaries and next experiment

Device labels and hashes are self-reported. This checks numbers only. A passing comparison cannot prove provenance, detect a replay, establish model quality or predict correctness on unrelated workloads. The driver and framework timers cover different operations and must not be compared as speed benchmarks.

Next, repeat the experiment on distinct available Nosana workers with a fixed image digest. Save the job IDs, environment versions, error metrics, failures and class changes. Keep personal data and secrets out of worker inputs and public logs. The source, tests and write-up were developed with AI assistance.
