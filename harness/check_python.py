"""Run every harness/test_*.py entry point; scripts use both unittest and asserts."""
from pathlib import Path
import os
import subprocess
import sys
import time


def main():
    here = Path(__file__).resolve().parent
    tests = sorted(here.glob("test_*.py"))
    if not tests:
        raise SystemExit("No evaluator tests discovered")
    failed = []
    started = time.monotonic()
    environment = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    for path in tests:
        print(f"=== {path.name} ===", flush=True)
        try:
            result = subprocess.run([sys.executable, "-u", str(path)], cwd=here, env=environment, timeout=600)
            if result.returncode:
                failed.append((path.name, result.returncode))
        except subprocess.TimeoutExpired:
            failed.append((path.name, "timeout"))
    print(f"evaluator scripts: {len(tests) - len(failed)}/{len(tests)} passed; seconds={time.monotonic() - started:.2f}", flush=True)
    if failed:
        print("failures:", failed, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
