"""Exercise persisted policy revisions on the retained finite MATH domain.

One explicitly synthetic one-token table edit tests dependency invalidation;
it is not a new empirical measurement. No model, labels or paid job are used.
"""
from copy import deepcopy
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

import live_policy as L
import pareto_policy as P

ROOT = Path(__file__).resolve().parents[1]


def exercise(output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("fresh output directory required")
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "out/value/math-primary-cpu-pareto"
    domain = json.loads((source / "DOMAIN.json").read_text())
    selection = json.loads((source / "SELECTION.json").read_text())
    query = selection["route_choice"]["query"]
    revisions = {}
    with tempfile.TemporaryDirectory(prefix="prlm-live-policy-") as temp:
        controller = L.Controller(temp)
        revisions["original"] = controller.update(domain, query)
        original = revisions["original"]
        alternative = deepcopy(query)
        alternative["upper_bounds"][0]["maximum"] = 125 * 768
        revisions["query_only"] = L.Controller(temp).update(domain, alternative, previous=original["sha256"])
        changed = deepcopy(domain)
        changed["groups"][3]["options"][1]["values"][0] += 1
        changed["groups"][3]["options"][1]["payload"]["integration_what_if"] = "synthetic one-token increase; not new evidence"
        revisions["interrupted_edit"] = L.Controller(temp).update(changed, query,
            previous=original["sha256"], max_expansions=0)
        revisions["resumed_edit"] = L.Controller(temp).update(changed, query,
            previous=revisions["interrupted_edit"]["sha256"])
        revisions["rollback"] = L.Controller(temp).update(domain, query, previous=original["sha256"])
        if (revisions["query_only"]["certificate"]["new_expansions"] != 0
                or revisions["query_only"]["certificate"]["reused_stages"] != 7
                or revisions["interrupted_edit"]["selection"] is not None
                or revisions["interrupted_edit"]["status"] != "unresolved"
                or revisions["interrupted_edit"]["certificate"]["reused_stages"] != 3
                or revisions["resumed_edit"]["selection"]["selected"] != P.choose(P.solve(changed), query)["selected"]
                or revisions["rollback"]["selection"]["selected"] != original["selection"]["selected"]
                or revisions["rollback"]["certificate"]["new_expansions"] != 0):
            raise AssertionError("persistent policy integration invariant failed")
        # Every revision is reverified from persisted bytes in a new controller.
        for value in revisions.values():
            L.Controller(temp).read_revision(value["sha256"])
        with sqlite3.connect(Path(temp) / "contexts.sqlite") as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        for path in sorted(Path(temp).rglob("*")):
            if path.is_file() and (path.suffix == ".json" or path.name == "contexts.sqlite"):
                target = output / "store" / (path.relative_to(temp).as_posix() + ".gz")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(gzip.compress(path.read_bytes(), mtime=0))
    summary = {"schema": "prlm.live-policy.exercise.v1", "verified": True,
        "domain_sha256": original["domain_sha256"], "domain_configurations": original["audit"]["domain_configurations"],
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
            ("harness/live_policy.py", "harness/live_context.py", "harness/pareto_policy.py", "harness/demo_live_policy.py")},
        "scope": "Persistent controller integration on retained125 calibration metric table; edited metric is synthetic",
        "no_new_inference": True, "no_new_accuracy_measurement": True, "verifier_rechecks_all_stages": True,
        "stages": {name: {"revision": value["sha256"], "status": value["status"],
            "new_expansions": value["certificate"]["new_expansions"],
            "reused_stages": value["certificate"]["reused_stages"], "selection": value["selection"],
            "changed_dependencies": value["delta"]["changed"] if value["delta"] else None}
            for name, value in revisions.items()}}
    (output / "REPORT.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    files = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(output.rglob("*")) if p.is_file()}
    (output / "SHA256SUMS.json").write_text(json.dumps(files, sort_keys=True, indent=2) + "\n")
    return summary


def audit(directory):
    directory = Path(directory)
    files = json.loads((directory / "SHA256SUMS.json").read_text())
    for name, sha in files.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or hashlib.sha256((directory / path).read_bytes()).hexdigest() != sha:
            raise ValueError("exercise artifact identity mismatch")
    report = json.loads((directory / "REPORT.json").read_text())
    with tempfile.TemporaryDirectory(prefix="prlm-policy-restore-") as temp:
        for name in files:
            if name.startswith("store/") and name.endswith(".gz"):
                target = Path(temp) / name[len("store/"):-3]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(gzip.decompress((directory / name).read_bytes()))
        controller = L.Controller(temp)
        for stage in report["stages"].values():
            value = controller.read_revision(stage["revision"])
            if (value["status"] != stage["status"] or value["selection"] != stage["selection"]
                    or value["certificate"]["new_expansions"] != stage["new_expansions"]
                    or value["certificate"]["reused_stages"] != stage["reused_stages"]):
                raise ValueError("persisted revision disagrees with exercise report")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--outdir", type=Path)
    choice.add_argument("--audit", type=Path)
    args = parser.parse_args()
    report = audit(args.audit) if args.audit else exercise(args.outdir)
    print(json.dumps({k: {m: v[m] for m in ("status", "new_expansions", "reused_stages")}
                      for k, v in report["stages"].items()}, indent=2))
