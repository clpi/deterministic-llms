"""Collect the four fixed PRLM GPU cohorts without recomputing any model.

python harness/hf_campaign.py DIR1 DIR2 DIR3 DIR4 --provider-jobs inspections.json \
    --math-data test.jsonl --gsm-data test.parquet --output CAMPAIGN.json \
    --import-dir NEW_SCORING_DIRECTORY

The campaign source pin is immutable. A complete archive is evidence of retained
generation, not a passed scientific claim. Replay and argmax controls are
reported separately, including failures. Provider completion, source and data
identities, complete populations, phase links, and checkpoint reconstruction
must all validate before an import is allowed. Original inputs are never edited.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from evaluation_integrity import canonical, expected_indices, validate_phase
import evaluation_integrity

SOURCE_PIN = "4a2ac39143945ca4a4dcf874ae0d013a07d0af6d"
LEGACY_PROFILE = "legacy-4a2"
PERSISTENT_PROFILE = "persistent-v2"
PRM_REPO = "Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B"
COHORTS = (("gsm8k", "Qwen/Qwen3-0.6B-Base", 400, "float32"),
           ("gsm8k", "Qwen/Qwen3-1.7B-Base", 400, "float32"),
           ("math", "Qwen/Qwen3-1.7B-Base", 500, "float32"),
           ("math", "Qwen/Qwen3-4B-Base", 100, "bfloat16"))
PHASES = ("base", "verify", "extra", "stack")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
COMMIT = re.compile(r"[0-9a-f]{40}\Z")
EOS = (151643, 151645)
PACKAGES = {"torch": "2.15.0", "transformers": "5.24.1", "numpy": "2.5.3",
            "huggingface_hub": "2.6.0", "safetensors": "0.8.0", "pyarrow": "26.0.1",
            "sympy": "1.14.0", "math-verify": "0.8.0"}
CONFIDENCE_FIELDS = {"tokens", "mean", "bottom10", "lowest", "tail", "selfcert",
                     "mean_lp", "argmax_rate", "cert_share", "cert_low"}


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path):
    def reject(value):
        raise ValueError(f"nonfinite JSON number {value}")
    with open(path) as stream:
        return json.load(stream, parse_constant=reject)


def _rows(path):
    with open(path) as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    canonical(rows)                         # reject NaN/Infinity throughout
    return rows


def cohort_key(bench, repo):
    return f"{bench}:{repo}"


def names(bench, repo):
    tag = repo.replace("/", "_")
    return {"base": f"{'fresh' if bench == 'gsm8k' else 'math'}-{tag}-gpu.jsonl",
            "verify": f"verify-{bench}-{tag}-gpu.jsonl",
            "extra": f"stackgen-{bench}-{tag}-gpu.jsonl",
            "stack": f"stack-{bench}-{tag}-gpu.jsonl",
            "manifest": f"manifest-{bench}-{tag}.json",
            "receipt": "JOB_RECEIPT.json", "checkpoints": "CHECKPOINT_IDENTITIES.json"}


def source_profile(source_pin, profile):
    """An explicit immutable source may opt into the newer checkpoint contract."""
    _require(isinstance(source_pin, str) and COMMIT.fullmatch(source_pin), "exact immutable source pin required")
    _require(profile in (LEGACY_PROFILE, PERSISTENT_PROFILE), "unknown source profile")
    _require((profile == LEGACY_PROFILE) == (source_pin == SOURCE_PIN), "legacy source/profile cannot be relabeled")
    return profile


def trusted_source_files(source_root, source_pin=SOURCE_PIN):
    """Hash exactly the immutable Git blobs fetched by the pinned hf_run.py."""
    listing = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", source_pin], cwd=source_root, text=True)
    paths = [p for p in listing.splitlines() if
             (p.startswith("harness/") and p.endswith(".py")) or
             (p.startswith("tasks/") and p.endswith(".json")) or p == "out/value/final/CERTIFY.json"]
    if "harness/gpu_gen.py" not in paths or "harness/hf_run.py" not in paths:
        raise ValueError("pinned generation source is unavailable")
    return {p: hashlib.sha256(subprocess.check_output(["git", "show", f"{source_pin}:{p}"], cwd=source_root)).hexdigest()
            for p in paths}


def load_problem_inputs(math_data=None, gsm_data=None):
    """Recreate the exact problem dictionaries used by the pinned generation.

    Explicit files are preferred. Otherwise the public original datasets are
    downloaded by huggingface_hub. File hashes, resolved snapshot revisions
    when available, and problem digests are retained in the campaign manifest.
    """
    paths, meta = {}, {}
    specs = {"math": ("HuggingFaceH4/MATH-500", "test.jsonl", math_data),
             "gsm8k": ("openai/gsm8k", "main/test-00000-of-00001.parquet", gsm_data)}
    for bench, (repo, filename, given) in specs.items():
        if given is None:
            from huggingface_hub import hf_hub_download
            given = hf_hub_download(repo, filename, repo_type="dataset")
        path = Path(given)
        sha = file_digest(path)
        parts = path.parts
        revision = parts[parts.index("snapshots") + 1] if "snapshots" in parts else None
        provenance = path.parent / f"{bench}-provenance.json"
        if provenance.is_file():
            declared = _json(provenance)
            if declared.get("repo") != repo or declared.get("sha256") != sha:
                raise ValueError(f"{bench} dataset provenance disagrees with its bytes")
            revision = declared.get("revision", revision)
        meta[bench] = {"repo": repo, "filename": filename, "sha256": sha,
                       "resolved_snapshot_revision": revision, "bytes": path.stat().st_size}
        paths[bench] = path
    raw = _rows(paths["math"])
    if len(raw) != 500:
        raise ValueError("MATH-500 must contain exactly 500 examples")
    math_problems = [{"index": i, "problem": r["problem"], "gold": r["answer"],
                      "level": r.get("level"), "subject": r.get("subject"),
                      "data_sha256": meta["math"]["sha256"]} for i, r in enumerate(raw)]
    import pyarrow.parquet as pq
    raw = pq.read_table(paths["gsm8k"]).to_pylist()
    if len(raw) != 1319:
        raise ValueError("GSM8K test must contain exactly 1319 examples")
    # This is value.to_num at the pinned source, without importing model code.
    def number(text):
        text = text.replace(",", "").replace("$", "").rstrip(".")
        try:
            return float(text)
        except ValueError:
            return None
    gsm_problems = [{"index": i, "question": raw[i]["question"],
                     "gold": number(raw[i]["answer"].split("####")[-1].strip()),
                     "data_sha256": meta["gsm8k"]["sha256"]}
                    for i in expected_indices("gsm8k", COHORTS[0][1])]
    return {"math": math_problems, "gsm8k": gsm_problems}, meta


def provider_jobs(value):
    """Extract raw job objects from saved inspect responses, without trusting text."""
    if isinstance(value, list):
        return [job for item in value for job in provider_jobs(item)]
    if not isinstance(value, dict):
        return []
    if "id" in value and isinstance(value.get("status"), dict) and "command" in value:
        return [value]
    for key in ("structuredContent", "outcome", "inspections", "job"):
        if key in value:
            return provider_jobs(value[key])
    return []


def _argument(command, name):
    positions = [i for i, token in enumerate(command) if token == name]
    if len(positions) != 1 or positions[0] + 1 >= len(command):
        raise ValueError(f"provider command must declare one {name}")
    return command[positions[0] + 1]


def _provider_map(value, errors, allow_attempts=False):
    out, ids = {}, set()
    for job in provider_jobs(value):
        try:
            command = job["command"]
            key = cohort_key(_argument(command, "--bench"), _argument(command, "--model"))
            if (key in out and not allow_attempts) or job["id"] in ids:
                raise ValueError("duplicate provider job or cohort")
            ids.add(job["id"])
            if allow_attempts:
                out.setdefault(key, []).append(job)
            else:
                out[key] = job
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"provider metadata: {exc}")
    return out


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hash(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _model_inputs(inputs, repo, dtype, receipt):
    _require(inputs.get("repo") == repo and inputs.get("dtype") == dtype, "wrong model/dtype provenance")
    _require(inputs.get("batched") is True and inputs.get("amendment") == "VALUE_AMEND_18", "non-GPU or wrong amendment provenance")
    _require(isinstance(inputs.get("commit"), str) and COMMIT.fullmatch(inputs["commit"]), "missing immutable model revision")
    _require(inputs.get("device") == receipt.get("device") and "A100" in str(inputs.get("device")), "model hardware disagrees with A100 receipt")
    weights = inputs.get("weights_sha256")
    _require(isinstance(weights, dict) and weights and all(_hash(v) for v in weights.values()), "missing model weight hashes")
    _require(str(inputs.get("torch", "")).split("+")[0] == receipt.get("packages", {}).get("torch", "").split("+")[0], "torch package provenance mismatch")


def _tokens(path, maximum):
    _require(isinstance(path, list) and 1 <= len(path) <= maximum and all(_integer(t) for t in path), "invalid generated token path")
    first_eos = next((i for i, t in enumerate(path) if t in EOS), None)
    _require(first_eos is None or first_eos == len(path) - 1, "tokens recorded after end of document")
    return len(path) if first_eos is None else first_eos


def _confidence(conf, path, maximum):
    counted = _tokens(path, maximum)
    if counted == 0:
        _require(conf is None, "confidence present for empty decoded path")
        return
    _require(isinstance(conf, dict) and set(conf) == CONFIDENCE_FIELDS
             and type(conf.get("tokens")) is int and conf["tokens"] == counted, "confidence/token alignment mismatch")
    _require(all(_number(v) for v in conf.values()), "nonfinite confidence statistic")
    _require(_number(conf.get("argmax_rate")) and 0 <= conf["argmax_rate"] <= 1, "missing/invalid argmax observation")


def _reward(row, source, receipt):
    inputs = row.get("prm_inputs", {})
    _require(inputs.get("repo") == PRM_REPO, "missing/wrong reward model")
    _require(isinstance(inputs.get("commit"), str) and COMMIT.fullmatch(inputs["commit"]), "missing reward model revision")
    _require(_hash(inputs.get("weights_sha256")), "missing reward weights hash")
    _require(inputs.get("device") == receipt.get("device") and inputs.get("batched") is True
             and inputs.get("dtype") == "float32" and inputs.get("batch") == 32 and inputs.get("chunk") == 32,
             "wrong reward execution provenance")
    _require(str(inputs.get("torch", "")).split("+")[0] == receipt.get("packages", {}).get("torch", "").split("+")[0], "reward torch provenance mismatch")
    _require(row.get("reward_source_sha256") == digest(source), "reward source generation hash mismatch")
    lengths = row.get("prm16_input_tokens")
    _require(isinstance(lengths, list) and len(lengths) == 16 and all(_integer(n) for n in lengths), "missing/invalid reward token lengths")
    for score, steps in zip(row["prm16"], row["prm16_steps"]):
        _require(isinstance(steps, list) and all(_number(x) and 0 <= x <= 1 for x in steps), "invalid reward step scores")
        _require((score is None and not steps) or (_number(score) and 0 <= score <= 1 and steps
                 and math.isclose(score, sum(steps) / len(steps), rel_tol=1e-12, abs_tol=1e-12)), "reward score/steps mismatch")
    reward_only = {"prm_inputs", "reward_source_sha256", "prm16", "prm16_steps", "prm16_input_tokens"}
    _require(canonical({k: v for k, v in row.items() if k not in reward_only})
             == canonical({k: v for k, v in source.items() if k != "texts16"}), "reward row mixes generation cohorts")


def _controls(base, ids):
    controls = {name: {"observed": 0, "expected": len(ids[:3]) * 2, "failures": [], "missing": []}
                for name in ("replay_identical", "replay_alone_identical")}
    controls["greedy_argmax"] = {"observed": 0, "expected": 0, "failures": [], "missing": []}
    indexed = {r["index"]: r for r in base}
    for name in ("replay_identical", "replay_alone_identical"):
        c = controls[name]
        for i in ids[:3]:
            for side in ("cot", "pal"):
                value = indexed.get(i, {}).get(name, {}).get(side)
                if type(value) is not bool:
                    c["missing"].append([i, side])
                else:
                    c["observed"] += 1
                    if not value:
                        c["failures"].append([i, side])
    c = controls["greedy_argmax"]
    for row in base:
        for side in ("cot", "pal"):
            conf = row.get("conf", {}).get(side + "-greedy", [None])[0]
            if conf is not None:
                c["expected"] += 1
                if not _number(conf.get("argmax_rate")):
                    c["missing"].append([row["index"], side])
                else:
                    c["observed"] += 1
                    if conf["argmax_rate"] != 1:
                        c["failures"].append([row["index"], side])
    for c in controls.values():
        c["status"] = "missing" if c["missing"] or not c["observed"] else "failed" if c["failures"] else "passed"
    return controls


def _cost(rows):
    base = sum(len(t) for r in rows["base"] for m in r["methods"].values() for t in m["paths"])
    extra = sum(len(t) for r in rows["extra"] for t in r["extra"]["paths"])
    checker = sum(c["tokens"] for r in rows["verify"] for c in r["checkers"])
    csv = sum(c["tokens"] for r in rows["verify"] for c in r["csv"])
    return {"base_generated_tokens": base, "extra_generated_tokens": extra,
            "checker_generated_tokens": checker, "csv_generated_tokens": csv,
            "retained_generation_tokens": base + extra + checker + csv,
            "reward_input_tokens": sum(sum(r["prm16_input_tokens"]) for r in rows["stack"]),
            "reward_sequences": sum(len(r["prm16"]) for r in rows["stack"]),
            "reward_scored_steps": sum(len(s) for r in rows["stack"] for s in r["prm16_steps"]),
            "checker_result_slots": sum(len(c["results"]) + len(c["shuffled"]) for r in rows["verify"] for c in r["checkers"]),
            "csv_result_slots": sum(len(r["csv"]) for r in rows["verify"]),
            "replay_generation_tokens": None, "prompt_prefill_tokens": None,
            "padded_compute_tokens": None, "checker_cpu_seconds": None,
            "total_compute": None, "actual_billing_usd": None}


def reconstructed_checkpoints(recipe, rows, bench, repo, profile=LEGACY_PROFILE):
    """Reconstruct the explicitly selected checkpoint format, including prefixes."""
    expected, source = {}, digest(rows["base"])
    prefix = f"checkpoints/{bench}-{repo.replace('/', '_')}/"
    for phase, stage in (("base", "base"), ("verify", "verify"), ("extra", "extra"), ("stack", "reward")):
        for start in range(0, len(rows[phase]), 32):
            block = rows[phase][start:start + 32]
            wanted = recipe["ids"][start:start + 32]
            _require([r["index"] for r in block] == wanted, "aggregate omits or reorders a checkpoint row")
            if phase != "base":
                _require(len(rows["base"]) == len(recipe["ids"]), "dependent checkpoint has incomplete base source")
            if stage == "reward":
                _require(len(rows["extra"]) == len(recipe["ids"]), "reward checkpoint has incomplete extra source")
                inputs = {"source": digest(rows["extra"][start:start + 32]),
                          "reward": block[0]["prm_inputs"], "code": recipe["source_sha256"]}
                if profile == PERSISTENT_PROFILE:
                    inputs.update(prepare_code=recipe["harness_sha256"]["value_stack.py"],
                                  questions=recipe["problem_sha256"])
            else:
                inputs = {"recipe": recipe, "stage": stage, "start": start}
                if stage != "base":
                    inputs["source"] = source
            expected[prefix + f"{stage}-{start}.json"] = {
                "input_sha256": digest(inputs), "row_sha256": digest(block),
                "rows": block}
    return expected


def _checkpoints(records, recipe, rows, bench, repo, profile=LEGACY_PROFILE):
    rebuilt = reconstructed_checkpoints(recipe, rows, bench, repo, profile)
    expected = {name: {"input_sha256": value["input_sha256"], "row_sha256": value["row_sha256"],
                       "ids": [row["index"] for row in value["rows"]]} for name, value in rebuilt.items()}
    _require(canonical(records) == canonical(expected), "checkpoint identities differ from reconstructed canonical rows/inputs")
    return {"verified": len(expected), "reconstructed_sha256": digest(expected)}


def _persistent_evidence(directory, receipt, jobs, fingerprints, source_pin, repo, bench):
    """Bind retrieved mounted bytes and every bounded provider attempt."""
    _require(receipt.get("schema") == "prlm.hf.job.v2" and receipt.get("source_profile") == PERSISTENT_PROFILE,
             "receipt does not declare the persistent source profile")
    args = receipt.get("arguments", {})
    streamed = args.get("export_mode") == "checkpoints" and receipt.get("transport_mode") == "checkpoint_frames"
    _require(streamed or (receipt.get("mount_required") is True and receipt.get("mount_observed") is True
             and args.get("require_mounted_output") is True and Path(args.get("output_dir", "")).is_absolute()),
             "campaign requires verified checkpoint frames or an observed output mount")
    _require(receipt.get("durability_guaranteed") is False, "mount presence is not a durability guarantee")
    attempt = receipt.get("attempt_id")
    _require(isinstance(attempt, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", attempt)
             and args.get("attempt_id") == attempt, "missing stable provider attempt label")
    history = receipt.get("prior_attempts")
    _require(isinstance(history, list) and len(history) <= 64, "invalid attempt history")
    evidence = {attempt: receipt}
    for position, entry in enumerate(history):
        _require(isinstance(entry, dict), "invalid prior attempt record")
        prior_id = entry.get("attempt_id")
        _require(isinstance(prior_id, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", prior_id)
                 and prior_id not in evidence, "conflicting attempt identity")
        name = f"attempts/{prior_id}.json"
        path = directory / name
        _require(entry.get("receipt") == name and path.is_file() and not path.is_symlink()
                 and entry.get("sha256") == file_digest(path), "prior receipt missing or digest mismatch")
        prior = _json(path)
        old = prior.get("arguments", {})
        _require(prior.get("attempt_id") == prior_id and prior.get("source_sha") == source_pin
                 and old.get("source_sha") == source_pin and old.get("model") == repo and old.get("bench") == bench
                 and old.get("batch") == 64 and old.get("limit") is None
                 and prior.get("scope_complete") is False and prior.get("prior_attempts") == history[:position],
                 "prior receipt mixes source, scope, or attempt chain")
        evidence[prior_id] = prior
        fingerprints[name] = {"sha256": file_digest(path), "bytes": path.stat().st_size}
    _require(bool(args.get("resume")) == bool(history), "resume flag and archived attempts disagree")
    mapped = {}
    for job in jobs or []:
        command = job["command"]
        label = _argument(command, "--attempt-id")
        _require(label not in mapped and label in evidence, "provider attempts conflict or lack retained receipts")
        _require(job.get("owner", {}).get("name") == "clpi" and job.get("flavor") == "a100-large"
                 and source_pin in command and _argument(command, "--model") == repo
                 and _argument(command, "--bench") == bench and _argument(command, "--batch") == "64"
                 and "--limit" not in command
                 and ("--require-mounted-output" in command or _argument(command, "--export-mode") == "checkpoints"),
                 "provider attempt does not match declared source/cohort/mount")
        _require(("--resume" in command) == bool(evidence[label].get("prior_attempts")),
                 "provider resume flag differs from retained attempt chain")
        state = job.get("status", {}).get("stage")
        _require(state == "COMPLETED" if label == attempt else state in ("COMPLETED", "CANCELED", "ERROR", "FAILED"),
                 "provider attempt is not terminal with successful final completion")
        mapped[label] = job
    _require(set(mapped) == set(evidence), "missing provider evidence for retained attempt chain")
    manifest_path = directory / "ARTIFACT_MANIFEST.json"
    _require(manifest_path.is_file() and not manifest_path.is_symlink(), "missing retained artifact manifest")
    manifest = _json(manifest_path)
    expected = {name: value for name, value in fingerprints.items() if name != "JOB_RECEIPT.json"}
    _require(manifest.get("schema") == "prlm.hf.retained.v1" and manifest.get("source_sha") == source_pin
             and manifest.get("attempt_id") == attempt and manifest.get("files") == expected,
             "retained artifact files differ from independently retrieved bytes")
    _require(manifest.get("manifest_sha256") == digest({k: v for k, v in manifest.items() if k != "manifest_sha256"})
             == receipt.get("retained_manifest_sha256"), "retained artifact manifest digest mismatch")
    fingerprints["ARTIFACT_MANIFEST.json"] = {"sha256": file_digest(manifest_path), "bytes": manifest_path.stat().st_size}
    return mapped[attempt], [mapped[key] for key in list(evidence)[1:] + [attempt]], evidence


def _cohort(directory, cohort, trusted, problems, job, source_pin=SOURCE_PIN, profile=LEGACY_PROFILE):
    bench, repo, count, dtype = cohort
    key, files = cohort_key(bench, repo), names(bench, repo)
    errors, paths, fingerprints = [], {}, {}
    for kind, filename in files.items():
        path = directory / filename
        if not path.is_file() or path.is_symlink():
            errors.append(f"missing/unsafe {filename}")
        else:
            paths[kind] = path
            fingerprints[filename] = {"sha256": file_digest(path), "bytes": path.stat().st_size}
    out = {"cohort": key, "expected_problems": count, "files": fingerprints,
           "generation_complete": False, "control_passed": False, "errors": errors}
    if errors:
        return out
    try:
        receipt, recipe, checkpoints = (_json(paths[k]) for k in ("receipt", "manifest", "checkpoints"))
        if profile == PERSISTENT_PROFILE:
            job, attempts, prior_receipts = _persistent_evidence(directory, receipt, job, fingerprints, source_pin, repo, bench)
            out["provider_attempts"] = attempts
            out["attempts"] = {key: {k: r.get(k) for k in ("exit_code", "status", "elapsed_seconds", "scope_complete")}
                               for key, r in prior_receipts.items()}
        rows = {phase: _rows(paths[phase]) for phase in PHASES}
        ids = expected_indices(bench, repo)
        out["phases"] = {phase: validate_phase(rs, bench, repo, ids, phase, require_provenance=True)
                         for phase, rs in rows.items()}
        out["controls"] = _controls(rows["base"], ids)
        out["control_passed"] = all(c["status"] == "passed" for c in out["controls"].values())
        out["receipt"] = {k: receipt.get(k) for k in ("source_sha", "production", "exit_code", "scope_complete", "complete", "campaign_complete", "elapsed_seconds", "device", "gpu_memory_bytes", "cuda", "packages")}
        _require(receipt.get("source_sha") == source_pin, "wrong source pin")
        _require(receipt.get("source_files") == trusted, "receipt source blobs differ from pinned Git source")
        _require({k: str(v).split("+")[0] for k, v in receipt.get("packages", {}).items()} == PACKAGES,
                 "runtime packages differ from pinned dependencies")
        _require(receipt.get("production") is True and receipt.get("scope_complete") is True
                 and type(receipt.get("exit_code")) is int and receipt["exit_code"] == 0
                 and not receipt.get("error") and not receipt.get("timeout"), "receipt does not declare successful production scope")
        args = receipt.get("arguments", {})
        _require(args.get("source_sha") == source_pin and args.get("model") == repo
                 and args.get("bench") == bench and args.get("batch") == 64 and args.get("limit") is None,
                 "receipt arguments do not match the fixed cohort")
        _require(receipt.get("complete") is False and receipt.get("campaign_complete") is False,
                 "single-cohort receipt incorrectly claims whole-campaign completion")
        _require(_number(receipt.get("elapsed_seconds")) and receipt["elapsed_seconds"] >= 0
                 and _integer(receipt.get("gpu_memory_bytes"), 1), "invalid hardware/time receipt")
        _require(isinstance(job, dict), "missing provider final-state evidence")
        _require(job.get("status", {}).get("stage") == "COMPLETED" and job.get("owner", {}).get("name") == "clpi"
                 and job.get("flavor") == "a100-large", "provider job is not a completed clpi A100 job")
        command = job["command"]
        _require(source_pin in command and "--limit" not in command and _argument(command, "--batch") == "64",
                 "provider command does not match fixed production source/batch")
        out["provider"] = {k: job.get(k) for k in ("id", "status", "owner", "flavor", "docker_image", "command", "created_at", "finished_at", "timeout_seconds")}
        _require(recipe.get("version") == "prlm-gpu-chunks-v1" and recipe.get("bench") == bench
                 and recipe.get("ids") == ids and recipe.get("planned_problems") == count
                 and recipe.get("partial") is False and recipe.get("batch") == 64
                 and recipe.get("chunk") == 32 and recipe.get("max_batch_positions") == 65536,
                 "manifest population or generation recipe differs from fixed contract")
        selected = problems[bench][:count]
        _require([r["index"] for r in selected] == ids, "trusted problem population differs from declared indices")
        _require(recipe.get("problem_sha256") == digest(selected), "manifest problem hash differs from trusted dataset")
        harness = {Path(p).name: sha for p, sha in trusted.items() if p.startswith("harness/") and len(Path(p).parts) == 2}
        _require(recipe.get("harness_sha256") == harness and recipe.get("source_sha256") == trusted["harness/gpu_gen.py"],
                 "manifest harness source differs from immutable source blobs")
        _model_inputs(recipe.get("model_inputs", {}), repo, dtype, receipt)
        _require(all(r["complete"] for r in out["phases"].values()), "missing, duplicate, unexpected, or invalid phase rows")
        for phase, records in rows.items():
            _require([r["index"] for r in records] == ids, f"{phase} row order differs from checkpoint order")
            _require(all(r.get("inputs") == recipe["model_inputs"] for r in records), f"{phase} model provenance mixes execution cohorts")
            amendment = "VALUE_AMEND_15" if phase == "base" and bench == "math" else "VALUE_AMEND_12" if phase == "base" else "VALUE_AMEND_16" if phase == "verify" else "VALUE_AMEND_17"
            _require(all(r.get("amendment") == amendment for r in records), f"{phase} row amendment differs from source contract")
        q = {p["index"]: p for p in selected}
        verification = {r["index"]: r for r in rows["verify"]}
        maximum = 512 if bench == "math" else 256
        for base, verify, extra, reward in zip(*(rows[p] for p in PHASES)):
            i = base["index"]
            _require(base.get("data_sha256") == q[i]["data_sha256"] and canonical(base.get("gold")) == canonical(q[i]["gold"]), f"base dataset/gold mismatch at {i}")
            if bench == "math":
                _require(base.get("level") == q[i]["level"] and base.get("subject") == q[i]["subject"], f"MATH metadata mismatch at {i}")
            _require(set(base["methods"]) == {"cot-greedy", "cot-8", "pal-greedy", "pal-8"}, "unexpected base generation methods")
            for method, item in base["methods"].items():
                for path, conf in zip(item["paths"], base["conf"][method]):
                    _confidence(conf, path, maximum)
            for path, conf in zip(extra["extra"]["paths"], extra["conf_extra"]):
                _confidence(conf, path, maximum)
            _require(all(isinstance(text, str) for text in extra["texts16"]), "invalid reward source text")
            for program in verify["checkers"] + verify["csv"]:
                _require(_integer(program.get("tokens"), 1) and program["tokens"] <= 256 and isinstance(program.get("program"), str), "invalid verification generation cost/program")
            nxt = ids[(ids.index(i) + 1) % len(ids)]
            _require(verify.get("next_index") == nxt, "shuffled checker uses wrong global next problem")
            _require(verify.get("next_clusters") == verification[nxt].get("clusters"), "shuffled checker candidate identity mismatch")
            _reward(reward, extra, receipt)
        _require(len({digest(r["prm_inputs"]) for r in rows["stack"]}) == 1, "mixed reward model execution identities")
        out["checkpoint_reconstruction"] = _checkpoints(checkpoints, recipe, rows, bench, repo, profile)
        out["problem_sha256"] = recipe["problem_sha256"]
        out["model_inputs"] = recipe["model_inputs"]
        out["reward_inputs"] = rows["stack"][0]["prm_inputs"]
        out["cost"] = _cost(rows)
        out["generation_complete"] = True
    except (KeyError, TypeError, ValueError, IndexError, OSError) as exc:
        errors.append(str(exc))
    return out


def validate_campaign(directories, *, source_root=None, math_data=None, gsm_data=None, provider=None,
                      source_pin=SOURCE_PIN, profile=LEGACY_PROFILE):
    """Return a digest-bound report; errors always keep complete=False."""
    errors, found = [], {}
    source_root = Path(source_root or Path(__file__).resolve().parents[1])
    try:
        source_profile(source_pin, profile)
        trusted = trusted_source_files(source_root, source_pin)
        problems, datasets = load_problem_inputs(math_data, gsm_data)
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as exc:
        trusted, problems, datasets = {}, {}, {}
        errors.append(f"trusted input validation unavailable: {exc}")
    allowed = {cohort_key(b, r) for b, r, _, _ in COHORTS}
    jobs = _provider_map(provider, errors, allow_attempts=profile == PERSISTENT_PROFILE)
    if set(jobs) != allowed:
        errors.append(f"provider cohorts differ: missing={sorted(allowed - set(jobs))}, unexpected={sorted(set(jobs) - allowed)}")
    for directory in map(Path, directories):
        manifests = sorted(directory.glob("manifest-*.json"))
        if len(manifests) != 1:
            errors.append(f"{directory.name}: expected exactly one cohort manifest, found {len(manifests)}")
            continue
        try:
            recipe = _json(manifests[0])
            key = cohort_key(recipe["bench"], recipe["model_inputs"]["repo"])
            _require(key in allowed, f"undeclared cohort {key}")
            _require(key not in found, f"duplicate/conflicting cohort directory {key}")
            found[key] = directory
        except (OSError, KeyError, TypeError, ValueError) as exc:
            errors.append(f"{directory.name}: {exc}")
    if set(found) != allowed:
        errors.append(f"missing campaign cohorts: {sorted(allowed - set(found))}")
    cohorts = {}
    for cohort in COHORTS:
        key = cohort_key(*cohort[:2])
        if key in found and trusted and problems:
            cohorts[key] = _cohort(found[key], cohort, trusted, problems, jobs.get(key), source_pin, profile)
            errors.extend(f"{key}: {error}" for error in cohorts[key]["errors"])
    model_ids = {}
    rewards = set()
    for key, result in cohorts.items():
        if not result["generation_complete"]:
            continue
        inp = result["model_inputs"]
        identity = digest({k: inp[k] for k in ("repo", "commit", "dtype", "weights_sha256")})
        if inp["repo"] in model_ids and model_ids[inp["repo"]] != identity:
            errors.append(f"{inp['repo']}: model weights/revision differ across benchmarks")
        model_ids[inp["repo"]] = identity
        rewards.add(digest({k: result["reward_inputs"][k] for k in ("repo", "commit", "dtype", "weights_sha256")}))
    if len(rewards) > 1:
        errors.append("reward model weights/revision differ across cohorts")
    complete = not errors and set(cohorts) == allowed and all(r["generation_complete"] for r in cohorts.values())
    result = {"schema": "prlm.hf.campaign.v1", "source_pin": source_pin, "source_profile": profile,
              "validator_sha256": file_digest(__file__), "generation_complete": complete,
              "validator_dependencies_sha256": {"evaluation_integrity.py": file_digest(evaluation_integrity.__file__)},
              "complete": complete, "eligible_for_scoring": complete,
              "control_passed": complete and all(r["control_passed"] for r in cohorts.values()),
              "scientific_claims_established": False,
              "completion_scope": "Four complete, provenance-checked retained generation cohorts; scientific controls and scorer results are separate.",
              "cost_scope": "Recorded generated tokens and reward input lengths only. Replay, prompt prefill, padding, checker CPU time, total compute and billed dollars are unmeasured. Wrapper elapsed time excludes later archive emission and provider startup.",
              "datasets": datasets, "pinned_source_files_sha256": digest(trusted) if trusted else None,
              "cohorts": cohorts, "errors": errors}
    result["manifest_sha256"] = digest(result)
    return result


def import_verified(report, directories, destination, *, source_root=None, math_data=None, gsm_data=None):
    """Copy only a complete verified campaign to a fresh scorer input directory."""
    _require(report.get("complete") is True and not report.get("errors"), "cannot import an incomplete or invalid campaign")
    _require(report.get("manifest_sha256") == digest({k: v for k, v in report.items() if k != "manifest_sha256"}), "campaign manifest digest mismatch")
    # A caller-controlled 'complete' flag plus a recomputed hash is not a proof.
    # Recreate the report from bytes and trusted source/data before copying.
    directories = list(directories)
    again = validate_campaign(directories, source_root=source_root, math_data=math_data, gsm_data=gsm_data,
                              provider=[r.get("provider_attempts", [r.get("provider", {})]) for r in report.get("cohorts", {}).values()],
                              source_pin=report.get("source_pin"), profile=report.get("source_profile", LEGACY_PROFILE))
    _require(again.get("complete") is True and again["manifest_sha256"] == report["manifest_sha256"],
             "campaign changed after validation or report does not follow from its inputs")
    destination = Path(destination)
    _require(not destination.exists() and not destination.is_symlink(), "import destination already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".campaign-", dir=destination.parent))
    try:
        sources = {cohort_key(m["bench"], m["model_inputs"]["repo"]): directory
                   for directory in map(Path, directories) for p in directory.glob("manifest-*.json") for m in [_json(p)]}
        for key, row in report["cohorts"].items():
            for name, identity in row["files"].items():
                source = sources[key] / name
                target = (stage / "receipts" / key.replace("/", "_").replace(":", "-") / name
                          if name in ("JOB_RECEIPT.json", "CHECKPOINT_IDENTITIES.json", "ARTIFACT_MANIFEST.json") or name.startswith("attempts/") else stage / name)
                target.parent.mkdir(parents=True, exist_ok=True)
                _require(not source.is_symlink() and source.is_file(), "input changed to a non-regular file")
                shutil.copyfile(source, target)
                _require(file_digest(target) == identity["sha256"] and target.stat().st_size == identity["bytes"], "input changed after validation")
        (stage / "CAMPAIGN.json").write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
        _require(not destination.exists(), "import destination appeared during copying")
        os.rename(stage, destination)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def hydrate_checkpoints(source, destination, *, source_root=None, math_data=None, gsm_data=None,
                        source_pin=SOURCE_PIN, profile=LEGACY_PROFILE):
    """Restore exact checkpoints in a new directory for the original generator.

    An interrupted production job may contain only full completed prefixes.
    Every retained row must have an original checkpoint identity, and every
    identity must reconstruct from retained rows. No missing trace is invented,
    no digest is rewritten, and this never launches or completes a GPU job.
    """
    source, destination = Path(source), Path(destination)
    source_profile(source_pin, profile)
    _require(not destination.exists() and not destination.is_symlink(), "hydration destination already exists")
    manifests = list(source.glob("manifest-*.json"))
    _require(len(manifests) == 1, "hydration requires one cohort manifest")
    recipe = _json(manifests[0])
    bench, repo = recipe["bench"], recipe["model_inputs"]["repo"]
    candidates = [c for c in COHORTS if c[:2] == (bench, repo)]
    _require(len(candidates) == 1, "undeclared hydration cohort")
    _, _, count, dtype = candidates[0]
    files = names(bench, repo)
    receipt, identities = _json(source / files["receipt"]), _json(source / files["checkpoints"])
    trusted = trusted_source_files(source_root or Path(__file__).resolve().parents[1], source_pin)
    problems, _ = load_problem_inputs(math_data, gsm_data)
    ids = expected_indices(bench, repo)
    _require(receipt.get("source_sha") == source_pin and receipt.get("source_files") == trusted,
             "hydration source differs from pinned Git commit")
    args = receipt.get("arguments", {})
    _require(receipt.get("production") is True and args.get("source_sha") == source_pin
             and args.get("model") == repo and args.get("bench") == bench
             and args.get("batch") == 64 and args.get("limit") is None, "not an interrupted fixed production cohort")
    _require(recipe.get("version") == "prlm-gpu-chunks-v1" and recipe.get("ids") == ids
             and recipe.get("partial") is False and recipe.get("planned_problems") == count
             and recipe.get("batch") == 64 and recipe.get("chunk") == 32
             and recipe.get("max_batch_positions") == 65536, "hydration recipe differs from fixed cohort")
    _require(recipe.get("problem_sha256") == digest(problems[bench][:count]), "hydration problem hash mismatch")
    harness = {Path(p).name: sha for p, sha in trusted.items() if p.startswith("harness/") and len(Path(p).parts) == 2}
    _require(recipe.get("source_sha256") == trusted["harness/gpu_gen.py"] and recipe.get("harness_sha256") == harness,
             "hydration harness hash mismatch")
    _model_inputs(recipe["model_inputs"], repo, dtype, receipt)
    rows = {phase: _rows(source / files[phase]) if (source / files[phase]).is_file() else [] for phase in PHASES}
    for phase, records in rows.items():
        _require([r.get("index") for r in records] == ids[:len(records)], f"{phase} is not an ordered retained prefix")
        if records:
            control = validate_phase(records, bench, repo, ids[:len(records)], phase, require_provenance=True)
            _require(control["complete"] and all(r.get("inputs") == recipe["model_inputs"] for r in records),
                     f"invalid/mixed {phase} checkpoint rows")
    for earlier, later in zip(PHASES, PHASES[1:]):
        _require(not rows[later] or len(rows[earlier]) == count, "retained phase ordering is impossible for pinned generator")
    for row, problem in zip(rows["base"], problems[bench][:count]):
        _require(row.get("data_sha256") == problem["data_sha256"]
                 and canonical(row.get("gold")) == canonical(problem["gold"]), "hydration base dataset mismatch")
    for reward, extra in zip(rows["stack"], rows["extra"]):
        _reward(reward, extra, receipt)
    validation = _checkpoints(identities, recipe, rows, bench, repo, profile)
    _require(validation["verified"] > 0, "no completed checkpoint can be hydrated")
    rebuilt = reconstructed_checkpoints(recipe, rows, bench, repo, profile)
    copied = {name: {"sha256": file_digest(source / name), "bytes": (source / name).stat().st_size}
              for name in files.values() if (source / name).is_file()}
    if profile == PERSISTENT_PROFILE:
        for entry in receipt.get("prior_attempts", []):
            _require(isinstance(entry, dict) and isinstance(entry.get("attempt_id"), str)
                     and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", entry["attempt_id"]), "invalid hydration attempt identity")
            name = f"attempts/{entry['attempt_id']}.json"
            path = source / name
            _require(entry.get("receipt") == name and path.is_file() and not path.is_symlink()
                     and file_digest(path) == entry.get("sha256"), "hydration attempt archive missing or changed")
            copied[name] = {"sha256": file_digest(path), "bytes": path.stat().st_size}
    report = {"schema": "prlm.hf.hydration.v1", "source_pin": source_pin, "source_profile": profile,
              "cohort": cohort_key(bench, repo),
              "resume_ready": True, "campaign_complete": False, "checkpoint_reconstruction": validation,
              "retained_rows": {p: len(rs) for p, rs in rows.items()}, "input_files": copied,
              "scope": "Offline restoration only. The original immutable generator independently rechecks recipe, model, row and checkpoint identities on resume."}
    report["manifest_sha256"] = digest(report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".hydrate-", dir=destination.parent))
    try:
        for name, identity in copied.items():
            path = source / name
            _require(not path.is_symlink(), "cannot hydrate symbolic-link inputs")
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, stage / name)
            _require(file_digest(stage / name) == identity["sha256"], "hydration input changed during copying")
        for name, value in rebuilt.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        (stage / "HYDRATION_RECEIPT.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
        _require(not destination.exists(), "hydration destination appeared during writing")
        os.rename(stage, destination)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directories", nargs="+")
    ap.add_argument("--source-root")
    ap.add_argument("--source-pin", default=SOURCE_PIN, help="Exact Git commit; legacy4a2 remains the default")
    ap.add_argument("--source-profile", choices=(LEGACY_PROFILE, PERSISTENT_PROFILE), default=LEGACY_PROFILE)
    ap.add_argument("--math-data")
    ap.add_argument("--gsm-data")
    ap.add_argument("--provider-jobs", help="JSON list of saved complete HF inspect responses")
    ap.add_argument("--output", required=True)
    destinations = ap.add_mutually_exclusive_group()
    destinations.add_argument("--import-dir")
    destinations.add_argument("--hydrate-dir", help="Restore checkpoints from one interrupted cohort into a new directory")
    ap.add_argument("--allow-partial", action="store_true", help="Allow diagnostic exit 0; the manifest remains incomplete")
    args = ap.parse_args()
    if args.hydrate_dir:
        if len(args.directories) != 1:
            ap.error("--hydrate-dir requires exactly one cohort directory")
        result = hydrate_checkpoints(args.directories[0], args.hydrate_dir, source_root=args.source_root,
                                     math_data=args.math_data, gsm_data=args.gsm_data,
                                     source_pin=args.source_pin, profile=args.source_profile)
        Path(args.output).write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: result[k] for k in ("resume_ready", "campaign_complete", "retained_rows", "manifest_sha256")}))
        return 0
    result = validate_campaign(args.directories, source_root=args.source_root, math_data=args.math_data,
                               gsm_data=args.gsm_data, provider=_json(args.provider_jobs) if args.provider_jobs else None,
                               source_pin=args.source_pin, profile=args.source_profile)
    Path(args.output).write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    if args.import_dir:
        import_verified(result, args.directories, args.import_dir, source_root=args.source_root,
                        math_data=args.math_data, gsm_data=args.gsm_data)
    print(json.dumps({k: result[k] for k in ("complete", "control_passed", "manifest_sha256", "errors")}, sort_keys=True))
    return 0 if result["complete"] or args.allow_partial else 2


if __name__ == "__main__":
    raise SystemExit(main())
