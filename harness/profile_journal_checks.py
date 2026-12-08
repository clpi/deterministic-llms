"""Bounded local cProfile of unchanged Journal checks on original-evidence copies.

This is not a model call, producer change, worker-time attribution, or answer
hot-path benchmark. It profiles audit_storage + replay + current answer on two
copied DEV3 Journals, under a process CPU ceiling of 240 seconds.
"""
from __future__ import annotations
import argparse
import cProfile
import hashlib
import json
from pathlib import Path
import platform
import pstats
import resource
import shutil
import sys
import tempfile
import time

import analyze_executable_relations_cost as A
import executable_relations_benchmark as B
import executable_work as W
import incremental_journal as J
import incremental_runtime as R
import measure_journal_payloads as M


def function_name(key):
    path, line, name = key
    try:
        path = str(Path(path).resolve().relative_to(A.ROOT))
    except ValueError:
        path = Path(path).name
    return {"file": path, "line": line, "function": name}


def profile(root, output):
    resource.setrlimit(resource.RLIMIT_CPU, (240, 250))
    root, output = Path(root), Path(output)
    if (root / "experiment").is_dir():
        root = root / "experiment"
    A.require(not output.exists(), "fresh profile output directory required")
    manifest = A.ROOT / A.MANIFEST_PATH
    A.require(A.identity(manifest)["sha256"] == A.MANIFEST_SHA, "published DEV3 manifest differs")
    inventory = json.loads(manifest.read_bytes())["files"]
    source_path = root / "SOURCE.json"
    A.require(A.identity(source_path) == inventory["experiment/SOURCE.json"], "source manifest changed")
    source = json.loads(source_path.read_bytes())
    A.require(source["declared_source_commit"] == A.PRODUCER, "profile uses another original producer")
    executed = {}
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if not filename:
            continue
        path = Path(filename)
        if path.suffix == ".py" and path.parent.resolve() == A.ROOT / "harness":
            relative = "harness/" + path.name
            actual = A.identity(path)["sha256"]
            if relative in source["files_sha256"]:
                A.require(actual == source["files_sha256"][relative], "executed producer source changed: " + relative)
            executed[relative] = actual
    output.mkdir(parents=True)
    profiles = []
    for name in ("orders-0-retained_repair.sqlite", "ranking-0-retained_repair.sqlite"):
        original = root / "journals" / name
        before = A.identity(original)
        A.require(before == inventory["experiment/journals/" + name], "original Journal differs")
        with tempfile.TemporaryDirectory(prefix="journal-profile-copy-") as temporary:
            copied = Path(temporary) / name
            shutil.copyfile(original, copied)
            profiler = cProfile.Profile()
            wall, cpu = time.perf_counter(), time.process_time()
            checked = profiler.runcall(M.legacy_checks, copied)
            wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
            stats = pstats.Stats(profiler)
            records = []
            for key, (primitive, calls, own, cumulative, callers) in stats.stats.items():
                records.append({**function_name(key), "primitive_calls": primitive, "total_calls": calls,
                    "self_seconds": own, "cumulative_seconds": cumulative,
                    "callers": [{**function_name(parent), "counts_and_times": list(values)}
                                for parent, values in sorted(callers.items())]})
            records.sort(key=lambda value: (-value["cumulative_seconds"], value["file"], value["line"], value["function"]))
            item = {"journal": name, "original_main_file": before, "profiled_wall_seconds": wall,
                    "profiled_process_cpu_seconds": cpu, "total_function_calls": stats.total_calls,
                    "profile_total_self_seconds": stats.total_tt, "unchanged_journal_checks": checked,
                    "functions": records}
            (output / (name + ".json")).write_text(json.dumps(item, sort_keys=True, indent=2) + "\n")
            profiles.append({k: v for k, v in item.items() if k != "functions"})
        A.require(A.identity(original) == before, "original main file changed during copied profile")
    for relative, expected in executed.items():
        A.require(A.identity(A.ROOT / relative)["sha256"] == expected, "executed source changed during profile")
    result = {"schema": "prlm.journal-checks-local-profile.v1", "scope": "Local instrumented audit_storage + branch replay + current-answer checks on copies; no original worker/hot-path timing attribution.",
              "source_commit": A.PRODUCER, "archive_manifest_sha256": A.MANIFEST_SHA,
              "source_sha256": executed, "new_model_calls": 0, "original_main_files_unchanged": True,
              "process_cpu_soft_limit_seconds": 240, "python": platform.python_version(),
              "platform": platform.platform(), "profiles": profiles,
              "interpretation": "cProfile adds overhead. Cumulative times are nested and must not be summed. Function self times separate observed local CPU paths; they do not allocate the original HF worker's unallocated timers."}
    (output / "SUMMARY.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(profile(args.root, args.output), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
