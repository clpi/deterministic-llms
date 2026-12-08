"""Replay published Idol evidence using the existing bounded verification tools.

    python harness/verify_idol_publication.py --mode python
    python harness/verify_idol_publication.py --mode lean --lean lean/.lake/build/bin/prlm

The reviewed PUBLICATION.json supplies literal evidence-manifest pins. Python
mode rechecks retained rows/vectors, dataset labels, scoring and deterministic
reports. Lean mode reexecutes compiled Idol and the existing Lean checker on
retained raw vectors. Neither mode repeats the full cold Journal audit,
tokenizer downloads, neural inference or provider authentication.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.metadata as metadata
import math
from pathlib import Path
import re
import tempfile

import analyze_idol_hf as A
import idol_evidence as E
import idol_prlm_verify as V


ROOT = Path(__file__).resolve().parents[1]
CATALOG = "results/idol-hf-e2e/PUBLICATION.json"
SCHEMA = "prlm.idol-hf-publication-verification.v1"
FLOAT_TOLERANCE = 1e-12
SCORER_PACKAGES = {"numpy", "pyarrow", "math-verify", "sympy", "latex2sympy2-extended",
                   "antlr4-python3-runtime", "mpmath"}
SELECTOR_LEAN_SOURCES = {"Main.lean", "Prlm/Core.lean", "Prlm/AlgoSearch.lean",
                        "Prlm/Sparse.lean", "Prlm/Robust.lean"}
REVIEWED_ADDITIONAL_LEAN_ROOT = "Prlm.ExecutableLearning"


def same(actual, retained, label="report"):
    """Compare semantic results; float rounding never relaxes artifact hashes."""
    V.require(type(actual) is type(retained), "report type differs: " + label)
    if type(actual) is dict:
        V.require(set(actual) == set(retained), "report fields differ: " + label)
        for key in actual:
            same(actual[key], retained[key], label + "/" + str(key))
    elif type(actual) is list:
        V.require(len(actual) == len(retained), "report length differs: " + label)
        for index, (first, second) in enumerate(zip(actual, retained)):
            same(first, second, label + "/" + str(index))
    elif type(actual) is float:
        V.require(math.isfinite(actual) and math.isfinite(retained)
                  and math.isclose(actual, retained, rel_tol=FLOAT_TOLERANCE, abs_tol=FLOAT_TOLERANCE),
                  "recomputed floating result differs: " + label)
    else:
        V.require(actual == retained, "recomputed result differs: " + label)


def semantic_judgments(record):
    result = deepcopy(record)
    symbolic = result["scorer"].get("math")
    if symbolic is not None:
        # Python's annotation rendering is runtime metadata, not a judgment.
        symbolic.pop("parse_signature", None)
        symbolic.pop("verify_signature", None)
    return result


def lean_source_compatibility(current, retained, lean_root):
    """Keep historical selector bytes exact across one reviewed library addition.

    The complete snapshots remain different. Only the appended, unrelated
    ExecutableLearning library root may be removed from the current Lake bytes;
    the reconstructed historical file must match the retained cryptographic
    pin. No other build configuration, toolchain or selector change is ignored.
    This does not establish a source-to-binary compiler refinement.
    """
    expected = SELECTOR_LEAN_SOURCES | {"lakefile.lean", "lean-toolchain"}
    for label, snapshot in (("current", current), ("retained", retained)):
        V.require(type(snapshot) is dict and set(snapshot) == expected
                  and all(V.digest(value) for value in snapshot.values()),
                  label + " Lean source snapshot inventory differs")
    for name in sorted(SELECTOR_LEAN_SOURCES | {"lean-toolchain"}):
        same(current[name], retained[name], "native/Lean/source/" + name)
    change = None
    if current["lakefile.lean"] != retained["lakefile.lean"]:
        lakefile = V.artifact(Path(lean_root), "lakefile.lean").read_bytes()
        V.require(V.sha(lakefile) == current["lakefile.lean"],
                  "current Lake bytes differ from replay source snapshot")
        declaration = re.compile(rb"(?m)^lean_lib Prlm where\n  roots := #\[([^\]\n]*)\]$")
        matches = list(declaration.finditer(lakefile))
        addition = (", `" + REVIEWED_ADDITIONAL_LEAN_ROOT).encode()
        V.require(len(matches) == 1 and matches[0].group(1).endswith(addition)
                  and lakefile.count(addition) == 1,
                  "Lake change is not the reviewed additional library root")
        end = matches[0].end(1)
        historical = lakefile[:end - len(addition)] + lakefile[end:]
        V.require(V.sha(historical) == retained["lakefile.lean"],
                  "Lake configuration differs beyond the reviewed library root")
        change = {"kind": "appended_library_root", "module": REVIEWED_ADDITIONAL_LEAN_ROOT,
                  "current_sha256": current["lakefile.lean"],
                  "retained_sha256": retained["lakefile.lean"],
                  "reconstructed_historical_sha256": V.sha(historical)}
    return {"source_hashes_match": current == retained,
            "selector_source_hashes_match": True, "lean_toolchain_hash_matches": True,
            "current_lean_source_snapshot_sha256": deepcopy(current),
            "retained_lean_source_snapshot_sha256": deepcopy(retained),
            "reviewed_lakefile_change": change}


def catalog(root, name=CATALOG):
    value = A.read(root, E._name(name))
    V.require(type(value) is dict and set(value) == {"schema", "datasets", "runs"}
              and value["schema"] == "prlm.idol-hf-publication.v1", "incompatible publication catalog")
    V.require(type(value["datasets"]) is dict and set(value["datasets"]) == {"gsm8k", "math"},
              "both frozen dataset declarations are required")
    datasets = {}
    for benchmark, record in value["datasets"].items():
        V.require(type(record) is dict and set(record) == {"path", "sha256"} and V.digest(record["sha256"]),
                  "invalid published dataset identity")
        path = V.artifact(root, E._name(record["path"]))
        V.require(A.file_hash(path) == record["sha256"], "published dataset bytes differ: " + benchmark)
        datasets[benchmark] = path
    V.require(type(value["runs"]) is list and bool(value["runs"]), "nonempty published run inventory required")
    names, phases = set(), set()
    for run in value["runs"]:
        V.require(type(run) is dict and set(run) == {"id", "phase", "source_sha", "contract_sha256",
                  "evidence_path", "manifest_sha256"}, "invalid published run declaration")
        V.require(type(run["id"]) is str and re.fullmatch(r"[a-z0-9_-]+", run["id"])
                  and run["id"] not in names and run["phase"] in {"smoke", "main"}
                  and run["phase"] not in phases, "duplicate or undeclared published run/phase")
        V.require(type(run["source_sha"]) is str and re.fullmatch(r"[0-9a-f]{40}", run["source_sha"])
                  and V.digest(run["contract_sha256"]) and V.digest(run["manifest_sha256"]),
                  "literal source, contract and manifest pins required")
        E._name(run["evidence_path"])
        V.artifact(root, run["evidence_path"] + "/MANIFEST.json")
        names.add(run["id"])
        phases.add(run["phase"])
    return value, datasets


def analysis_identity(restored):
    """Bind the prior analysis to exactly the packaged input cut and outputs."""
    analysis, bundle = Path(restored) / "analysis", Path(restored) / "bundle"
    manifest = A.read(analysis, "MANIFEST.json")
    V.require(manifest.get("schema") == A.SCHEMA, "incompatible retained analysis manifest")
    provenance = manifest["provenance"]
    inputs = A.tree_identity(bundle)
    V.require(provenance["inputs"] == inputs and provenance["inputs_sha256"] == A.value_hash(inputs),
              "retained analysis input inventory differs from published bundle")
    V.require(provenance["analysis_code_sha256"] == A.value_hash(provenance["analysis_code"]),
              "historical analysis code inventory digest differs")
    V.require(set(manifest["outputs"]) == set(A.OUTPUTS), "retained analysis output inventory differs")
    for name, identity in manifest["outputs"].items():
        V.require(A.file_identity(V.artifact(analysis, name)) == identity,
                  "retained analysis output digest differs: " + name)
    return manifest


def python_replay(restored, declaration, datasets, manifest):
    bundle, analysis = Path(restored) / "bundle", Path(restored) / "analysis"
    experiment = bundle / "experiment"
    source = A.validate_source(bundle, declaration["contract_sha256"], declaration["source_sha"])
    contract, run = A.read(experiment, "CONTRACT.json"), A.read(experiment, "RUN.json")
    V.require(run["phase"] == declaration["phase"], "published run phase differs")
    A.population(contract, run)
    provenance = manifest["provenance"]
    V.require(all(provenance[field] == declaration[field] for field in ("source_sha", "contract_sha256", "phase")),
              "retained analysis identifies another source, contract or phase")
    for name, record in provenance["packages"].items():
        if name in SCORER_PACKAGES:
            V.require(metadata.version(name) == record["version"], "published scorer package version differs: " + name)
    rows, questions = V.json_lines(V.artifact(experiment, "records.jsonl")), V.json_lines(V.artifact(experiment, "QUESTIONS.jsonl"))
    selected = {benchmark: datasets[benchmark] for benchmark in {q["benchmark"] for q in questions}}
    dataset_identities = A.validate_datasets(questions, contract, selected)
    same(dataset_identities, provenance["datasets"], "datasets")
    A.validate_models(experiment, contract, source)
    verified = V.verify(experiment, questions=questions, contract=contract)
    previous = A.read(analysis, "VERIFIED.json")
    same(verified, {key: previous[key] for key in verified}, "retained-row verification")
    V.require(previous["inputs_sha256"] == provenance["inputs_sha256"]
              and previous["analysis_code_sha256"] == provenance["analysis_code_sha256"],
              "retained verification provenance differs")
    judged = A.judgments(rows, questions)
    judged.update(phase=run["phase"], qualification_only=run["phase"] == "smoke")
    same(semantic_judgments(judged), semantic_judgments(A.read(analysis, "JUDGMENTS.json")), "judgments")
    policy = A.read(experiment, "POLICY.json") if (experiment / "POLICY.json").exists() else None
    reports = A.reports(run["phase"], rows, questions, run, policy, judged)
    for name, result in zip(("ANALYSIS.json", "POLICY_AUDIT.json", "POLICY_EVAL.json"), reports):
        same(result, A.read(analysis, name), name)
    return {"verified": True, "runs": len(rows), "questions": len(questions),
            "independently_replayed_raw_steps": verified["independently_replayed_raw_steps"],
            "judgments_recomputed": len(judged["judgments"]), "semantic_reports_match": True,
            "full_cold_journal_audit_repeated": False, "current_all_harness_hashes_required": False,
            "qualification_only": run["phase"] == "smoke"}


def lean_replay(restored, declaration, output, lean):
    import idol_lean_replay as L
    bundle, retained = Path(restored) / "bundle", Path(restored) / "replay"
    A.validate_source(bundle, declaration["contract_sha256"], declaration["source_sha"])
    run, contract = A.read(bundle, "experiment/RUN.json"), A.read(bundle, "experiment/CONTRACT.json")
    V.require(run["phase"] == declaration["phase"], "published run phase differs")
    A.population(contract, run)
    previous = A.read(retained, "REPLAY.json")
    fresh = L.replay(bundle / "experiment", output, lean=lean)
    for field in ("schema", "verified", "steps", "native", "records_sha256", "models_sha256",
                  "retained_evidence_verification", "replay_sha256", "step_records_sha256",
                  "lean_tally"):
        same(fresh[field], previous[field], "native/Lean/" + field)
    source_comparison = lean_source_compatibility(fresh["lean_source_snapshot_sha256"],
        previous["lean_source_snapshot_sha256"], L.REPOSITORY / "lean")
    for name in ("steps.bin", "steps.json"):
        V.require(A.file_identity(V.artifact(retained, name)) == A.file_identity(Path(output) / name),
                  "new native replay differs from retained vectors or selections: " + name)
    same(L.check_output(V.artifact(retained, "lean.stdout.txt").read_text(), A.read(retained, "steps.json")),
         fresh["lean_tally"], "retained Lean observations")
    return {"verified": True, "steps": fresh["steps"], "lean_tally": fresh["lean_tally"],
            "replay_sha256": fresh["replay_sha256"], "current_lean_binary_sha256": fresh["lean_binary_sha256"],
            "retained_lean_binary_sha256": previous["lean_binary_sha256"], **source_comparison,
            "new_binary_may_differ": True, "native_and_lean_reexecuted": True,
            "compiler_refinement_proved": False, "whole_sequence_reweighting_proved": False}


def verify(*, root=ROOT, catalog_path=CATALOG, mode="python", lean=None):
    V.require(mode in {"python", "lean"}, "python or lean publication replay required")
    root = Path(root).resolve()
    declaration, datasets = catalog(root, catalog_path)
    results = []
    for run in declaration["runs"]:
        with tempfile.TemporaryDirectory(prefix="idol-publication-") as temporary:
            restored = Path(temporary) / "restored"
            package = root / run["evidence_path"]
            archive = E.unpack(package, restored, manifest_sha256=run["manifest_sha256"])
            V.require(set(archive["roots"]) == {"bundle", "analysis", "replay"},
                      "published evidence requires bundle, analysis and replay roots")
            manifest = analysis_identity(restored)
            result = (python_replay(restored, run, datasets, manifest) if mode == "python" else
                      lean_replay(restored, run, Path(temporary) / "fresh-replay", lean))
            results.append({"id": run["id"], "phase": run["phase"], "source_sha": run["source_sha"],
                            "manifest_file_sha256": run["manifest_sha256"], **result})
    return {"schema": SCHEMA, "verified": True, "mode": mode, "runs": results,
            "catalog_sha256": A.file_hash(V.artifact(root, catalog_path)),
            "main_covered": any(row["phase"] == "main" for row in results),
            "floating_comparison_tolerance": FLOAT_TOLERANCE,
            "full_cold_journal_audit_repeated": False, "tokenizer_reexecuted": False,
            "new_model_calls": 0, "model_logits_recomputed": False, "network_calls": 0,
            "provider_execution_authenticated": False,
            "scope": ("Publication bytes, retained-row consistency, pinned dataset labels and independent scoring/report replay."
                      if mode == "python" else
                      "Publication bytes and actual compiled Idol/Lean replay of retained original-prefix integer vectors.")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=CATALOG)
    parser.add_argument("--mode", choices=("python", "lean"), default="python")
    parser.add_argument("--lean", help="Freshly built existing Lean prlm checker.")
    args = parser.parse_args(argv)
    print(V.canonical(verify(catalog_path=args.catalog, mode=args.mode, lean=args.lean)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
