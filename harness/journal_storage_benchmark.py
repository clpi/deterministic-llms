"""Compare identical sparse histories in checkpoint/delta and full-state journals.

Each arm executes in a fresh subprocess. Timings include admission, validation,
hashing, persistence and fsync; these are single-machine observations, not bounds.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time

import incremental_journal as J
import incremental_runtime as R


def worker(key_count, steps, interval):
    registry = R.Registry().register("selected", "1", lambda r, p: r.get("key/0"))
    facts = {"key/" + str(i): {"value": i, "payload": "stable context " * 4}
             for i in range(key_count)}
    runtime = R.Runtime(facts, {"selected": R.Definition("selected", "1", {})},
                        registry, scope="main")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "journal.sqlite"
        started = time.perf_counter()
        journal = J.Journal(path, registry, checkpoint_interval=interval)
        head = journal.create("main", "genesis", runtime)
        genesis_seconds = time.perf_counter() - started
        states, timings = [head.state_id], []
        for step in range(steps):
            key = "key/" + str(step % key_count)
            value = {"value": step + key_count, "payload": "stable context " * 4}
            started = time.perf_counter()
            head = journal.commit("main", "event-" + str(step), expected_head=head.event_id,
                                  updates={key: value})
            timings.append(time.perf_counter() - started)
            states.append(head.state_id)
            facts[key] = value
        started = time.perf_counter()
        reopened = J.Journal(path, registry, checkpoint_interval=interval)
        cold = reopened.checkout("main")
        restore_seconds = time.perf_counter() - started
        assert cold.export()["facts"] == facts
        receipt = journal.evaluate("main", "selected")[1]
        assert receipt.to_record() == cold.demand("selected").to_record()
        started = time.perf_counter()
        replay = reopened.replay("main")
        replay_seconds = time.perf_counter() - started
        assert replay.export() == cold.export()
        stats = journal.storage_stats()
        return {"keys": key_count, "steps": steps, "checkpoint_interval": interval,
                "state_ids": states, "final_receipt": receipt.to_record(),
                "genesis_seconds": genesis_seconds, "commit_seconds_total": sum(timings),
                "commit_seconds_median": statistics.median(timings),
                "commit_seconds_p95": sorted(timings)[math.ceil(.95 * len(timings)) - 1],
                "cold_restore_seconds": restore_seconds, "replay_seconds": replay_seconds,
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "storage": stats, "independent_final_facts_equal": True,
                "warm_cold_receipts_equal": True, "replay_equal": True}


def benchmark(key_counts, steps):
    examples = []
    for keys in key_counts:
        arms = {}
        for name, interval in (("full", 1), ("delta", 32)):
            process = subprocess.run([sys.executable, __file__, "--worker", str(keys), str(steps), str(interval)],
                                     capture_output=True, text=True, check=True)
            arms[name] = json.loads(process.stdout)
        assert arms["full"]["state_ids"] == arms["delta"]["state_ids"]
        assert arms["full"]["final_receipt"] == arms["delta"]["final_receipt"]
        examples.append({"keys": keys, "same_history_state_ids": True,
                         "same_final_receipt": True, "arms": arms})
    root = Path(__file__).resolve().parent
    return {"schema": "prlm.journal-storage-benchmark.v1",
            "platform": platform.platform(), "python": platform.python_version(),
            "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                              for name in ("incremental_journal.py", "incremental_runtime.py",
                                           "journal_storage_benchmark.py")},
            "method": {"repetitions": 1, "fresh_subprocess_per_arm": True,
                       "timed_commit_includes": ["validation", "runtime copying", "snapshot hashing",
                                                  "delta encoding", "SQLite transaction", "fsync"],
                       "peak_memory": "Linux ru_maxrss KiB for whole worker including replay",
                       "boundaries": ["Single machine, single sample per arm; timing is observational.",
                                      "Logical persisted body bytes are not physical write amplification.",
                                      "Full runtime copying/hashing remains; delta recovery checks ancestry.",
                                      "No O(delta) end-to-end update claim."]},
            "examples": examples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=3, type=int)
    parser.add_argument("--keys", nargs="+", type=int, default=[1000, 10000])
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(*args.worker), sort_keys=True))
    else:
        if args.steps < 1 or any(key < 1 for key in args.keys):
            parser.error("positive keys and steps required")
        result = benchmark(args.keys, args.steps)
        encoded = json.dumps(result, sort_keys=True, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encoded)
            print(json.dumps({"path": str(args.output), "examples": [
                {"keys": e["keys"], "state_bytes": {n: a["storage"]["body_bytes"]["states"]
                 for n, a in e["arms"].items()}, "commit_seconds": {n: a["commit_seconds_total"]
                 for n, a in e["arms"].items()}} for e in result["examples"]]}, indent=2))
        else:
            print(encoded, end="")
