"""Pinned offline Nemotron capability worker; never creates a paid job.

run:  python harness/nemotron_eval.py run --phase smoke --outdir OUT --source-sha SHA
grade: python harness/nemotron_eval.py grade OUT --dataset math-test.jsonl

The parent must reserve a provider timeout budget before invoking any GPU phase.
Generation and grading are separate interfaces; labels never reach the backend.
"""
from collections import Counter
from dataclasses import dataclass
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request
import uuid

from selective_policy import Action, ContractViolation, Observation

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_SHA = "ef4e697a8cfadac7244081b88ed9bef4cfb3bbd743eaffca696d26ce2d945693"
AMENDMENT_SHA = "084e62227f737efb875aa94a1290cec607141ee9f1e98db36cef14d7f02789a0"
CUSTOM_SHA = "7b8d97c1c9a3fab9ea1f6ff3cb2f68153f94999f0032df886b6b48593b3f9ef7"
SOURCE_FILES = ("harness/nemotron_eval.py", "harness/nemotron_run.py", "harness/selective_policy.py",
                "harness/hf_receipts.py", "harness/hf_checkpoint_stream.py", "harness/hf_run.py",
                "tasks/NEMOTRON_MATH_CONTRACT.json",
                "tasks/NEMOTRON_MATH_RUNTIME_AMENDMENT.json", "tasks/NEMOTRON_IMAGE_RECEIPT.json",
                "tasks/NEMOTRON_CUSTOM_CONTRACT.json")


class TerminationRequested(RuntimeError):
    pass


def request_termination(signum, frame):
    raise TerminationRequested(f"received signal {signum}")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def contract():
    base = ROOT / "tasks/NEMOTRON_MATH_CONTRACT.json"
    amendment = ROOT / "tasks/NEMOTRON_MATH_RUNTIME_AMENDMENT.json"
    if file_hash(base) != CONTRACT_SHA or file_hash(amendment) != AMENDMENT_SHA:
        raise ValueError("frozen capability contract or amendment changed")
    c, a = json.loads(base.read_text()), json.loads(amendment.read_text())
    if a["base_contract_sha256"] != CONTRACT_SHA:
        raise ValueError("runtime amendment belongs to a different contract")
    c["generation"].update(a["overrides"]["generation"])
    c["base_contract_sha256"], c["runtime_amendment_sha256"] = CONTRACT_SHA, AMENDMENT_SHA
    c["effective_sha256"] = digest(c)
    return c


def custom_configuration():
    c = contract()
    path = ROOT / "tasks/NEMOTRON_CUSTOM_CONTRACT.json"
    if file_hash(path) != CUSTOM_SHA:
        raise ValueError("custom input contract changed")
    extension = json.loads(path.read_text())
    if (extension["base_math_contract_sha256"], extension["runtime_amendment_sha256"]) != (CONTRACT_SHA, AMENDMENT_SHA):
        raise ValueError("custom contract pin mismatch")
    c.pop("dataset")
    c.pop("effective_sha256")
    c["protocol"] = extension["protocol"]
    c["custom_input"] = extension["input"]
    c["custom_contract_sha256"] = CUSTOM_SHA
    c["phases"] = {"custom": {"maximum_generated_tokens": 500 * 8192}}
    c["grading"] = {"judge": None, "benchmark_accuracy_allowed": False,
                    "report": "Custom input and raw generation receipts only; no benchmark score."}
    c["effective_sha256"] = digest(c)
    return c


def dataset_bytes(path, c):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != c["dataset"]["sha256"]:
        raise ValueError("benchmark file digest mismatch")
    data = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(data) != 500 or len({r["unique_id"] for r in data}) != 500:
        raise ValueError("exact 500 distinct benchmark IDs required")
    return data


def load_questions(path, c):
    # Explicit projection: generation has no answer or solution field.
    return [{"index": i, "unique_id": r["unique_id"], "problem": r["problem"]}
            for i, r in enumerate(dataset_bytes(path, c))]


def validate_request(request):
    if (not isinstance(request, dict) or set(request) != {"id", "problem"}
            or any(not isinstance(request[k], str) or not request[k].strip() for k in ("id", "problem"))):
        raise ValueError("custom requests require exactly nonempty string id and problem; no labels")


def load_custom_questions(path, c):
    raw = Path(path).read_bytes()
    if len(raw) > c["custom_input"]["maximum_file_bytes"]:
        raise ValueError("custom input exceeds file byte bound")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not 1 <= len(rows) <= c["custom_input"]["maximum_records"]:
        raise ValueError("custom question count exceeds declared bound")
    for row in rows:
        validate_request(row)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate custom question ID")
    questions = [{"index": i, "unique_id": r["id"], "problem": r["problem"]} for i, r in enumerate(rows)]
    return questions, {"kind": "custom", "input_file_sha256": hashlib.sha256(raw).hexdigest(),
                       "ordered_question_sha256": digest(questions), "records": len(questions),
                       "benchmark": None, "benchmark_scoring_allowed": False}


def expected_ids(phase):
    if phase == "smoke":
        return [0, 127, 255, 383]
    if phase == "primary":
        return list(range(500))
    if phase == "secondary":
        return list(range(0, 500, 5))
    raise ValueError("unknown capability phase")


def specifications(questions, phase):
    if len(questions) != 500 or [q["index"] for q in questions] != list(range(500)):
        raise ValueError("canonical question inventory required")
    if any(set(q) != {"index", "unique_id", "problem"} for q in questions):
        raise ValueError("generation questions must exclude labels and solutions")
    regimes = ("greedy", "sampled") if phase == "smoke" else ("greedy",) if phase == "primary" else ("sampled",)
    return [{**questions[i], "regime": regime, "seed": 1729 + i}
            for regime in regimes for i in expected_ids(phase)]


def messages(spec, c):
    if set(spec) != {"index", "unique_id", "problem", "regime", "seed"}:
        raise ValueError("unexpected generation input field")
    if (type(spec["index"]) is not int or spec["index"] < 0
            or not isinstance(spec["unique_id"], str) or not spec["unique_id"].strip()
            or not isinstance(spec["problem"], str) or not spec["problem"].strip()
            or spec["regime"] not in c["regimes"] or type(spec["seed"]) is not int
            or spec["seed"] != 1729 + spec["index"]):
        raise ValueError("invalid input identity, regime, or fixed seed")
    return [{"role": "system", "content": c["prompt"]["system"]},
            {"role": "user", "content": c["prompt"]["user_prefix"] + spec["problem"]}]


def sampling(spec, c):
    return {**c["regimes"][spec["regime"]], "seed": spec["seed"], "n": 1,
            "max_tokens": c["generation"]["max_new_tokens"], "top_k": -1,
            "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
            "skip_special_tokens": False, "spaces_between_special_tokens": False}


def final_answer(text):
    """Reasoning-on output must reach its final segment before it is answerable."""
    if not isinstance(text, str) or "</think>" not in text:
        return None
    final = text.rsplit("</think>", 1)[1]
    marker = "\\boxed{"
    position, answer = 0, None
    def escaped(index):
        count = 0
        while index > 0 and final[index - 1] == "\\":
            count += 1
            index -= 1
        return count % 2 == 1
    while True:
        start = final.find(marker, position)
        if start < 0:
            return answer
        left, depth, i = start + len(marker), 1, start + len(marker)
        while i < len(final) and depth:
            if final[i] == "{" and not escaped(i):
                depth += 1
            elif final[i] == "}" and not escaped(i):
                depth -= 1
            i += 1
        if depth == 0:
            answer = final[left:i - 1].strip() or None
        position = i if i > start else start + len(marker)


class VLLMBackend:
    def __init__(self, model_path, tokenizer, c, llm_factory=None, sampling_factory=None):
        if llm_factory is None or sampling_factory is None:
            from vllm import LLM, SamplingParams
            llm_factory, sampling_factory = LLM, SamplingParams
        self.tokenizer, self.c, self.sampling_factory = tokenizer, c, sampling_factory
        g = c["generation"]
        self.llm = llm_factory(model=str(model_path), tokenizer=str(model_path),
                               trust_remote_code=True, dtype="bfloat16", tensor_parallel_size=1,
                               max_model_len=g["max_model_len"], max_num_seqs=g["max_num_seqs"],
                               max_num_batched_tokens=g["max_num_batched_tokens"],
                               gpu_memory_utilization=g["gpu_memory_utilization"],
                               enable_prefix_caching=False, mamba_ssm_cache_dtype="float32",
                               enforce_eager=True, seed=1729, generation_config="vllm")

    def generate(self, specs):
        rendered, prompts, params = [], [], []
        for spec in specs:
            chat = messages(spec, self.c)
            text = self.tokenizer.apply_chat_template(chat, tokenize=False, enable_thinking=True, add_generation_prompt=True)
            ids = self.tokenizer.apply_chat_template(chat, tokenize=True, enable_thinking=True, add_generation_prompt=True)
            if not isinstance(ids, list) or any(type(t) is not int or t < 0 for t in ids):
                raise ValueError("invalid rendered prompt token IDs")
            if len(ids) + self.c["generation"]["max_new_tokens"] > self.c["generation"]["max_model_len"]:
                raise ValueError("prompt plus reserved generation exceeds context; no prompt truncation permitted")
            rendered.append(text)
            prompts.append({"prompt_token_ids": ids})
            params.append(self.sampling_factory(**sampling(spec, self.c)))
        outputs = self.llm.generate(prompts, sampling_params=params, use_tqdm=False)
        if len(outputs) != len(specs):
            raise ValueError("backend returned incomplete batch")
        records, request_ids = [], set()
        for spec, prompt, text, output in zip(specs, prompts, rendered, outputs):
            if (not output.finished or list(output.prompt_token_ids) != prompt["prompt_token_ids"]
                    or len(output.outputs) != 1):
                raise ValueError("backend prompt alignment or completion count mismatch")
            if output.request_id in request_ids:
                raise ValueError("duplicate backend request ID")
            request_ids.add(output.request_id)
            completion = output.outputs[0]
            raw_ids = list(completion.token_ids)
            if len(raw_ids) > self.c["generation"]["max_new_tokens"]:
                raise ContractViolation("backend output exceeds declared token bound; cost cap cannot be certified")
            if any(type(t) is not int or t < 0 for t in raw_ids):
                raise ValueError("backend returned invalid output token IDs")
            metric = getattr(output, "metrics", None)
            times = {}
            for key in ("arrival_time", "first_scheduled_time", "first_token_time", "finished_time"):
                value = getattr(metric, key, None)
                times[key] = value if isinstance(value, (int, float)) and math.isfinite(value) else None
            latency = None
            if times["finished_time"] is not None and times["arrival_time"] is not None:
                latency = times["finished_time"] - times["arrival_time"]
                if latency < 0:
                    raise ValueError("invalid backend latency")
            row = {"index": spec["index"], "unique_id": spec["unique_id"],
                            "regime": spec["regime"], "seed": spec["seed"],
                            "problem_sha256": hashlib.sha256(spec["problem"].encode()).hexdigest(),
                            "prompt": text, "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                            "prompt_token_ids": prompt["prompt_token_ids"], "prompt_tokens": len(prompt["prompt_token_ids"]),
                            "output_text": completion.text, "output_token_ids": raw_ids,
                            "generated_tokens": len(raw_ids), "sampling": sampling(spec, self.c),
                            "finish_reason": completion.finish_reason, "stop_reason": completion.stop_reason,
                            "truncated": completion.finish_reason == "length", "answer": final_answer(completion.text),
                            "request_latency_seconds": latency, "backend_times": times}
            validate_generated_row(row, spec, self.c)
            records.append(row)
        return records


GENERATED_FIELDS = {"index", "unique_id", "regime", "seed", "problem_sha256", "prompt", "prompt_sha256",
                    "prompt_token_ids", "prompt_tokens", "output_text", "output_token_ids", "generated_tokens",
                    "sampling", "finish_reason", "stop_reason", "truncated", "answer", "request_latency_seconds",
                    "backend_times"}


def validate_generated_row(row, spec, c):
    """Validate observed data without consulting any reference answer."""
    # Known excess consumption must escape a shared scheduler's ordinary
    # failure charge even if another field/count in the row is malformed.
    cap = c["generation"]["max_new_tokens"]
    if ((isinstance(row.get("output_token_ids"), list) and len(row["output_token_ids"]) > cap)
            or (type(row.get("generated_tokens")) is int and row["generated_tokens"] > cap)):
        raise ContractViolation("observed generation exceeds reservation; cost cap cannot be certified")
    messages(spec, c)
    if set(row) != GENERATED_FIELDS:
        raise ValueError("unexpected or missing backend output field")
    if any(row[k] != spec[k] for k in ("index", "unique_id", "regime", "seed")):
        raise ValueError("batch output identity mismatch")
    if row["problem_sha256"] != hashlib.sha256(spec["problem"].encode()).hexdigest():
        raise ValueError("question text identity mismatch")
    if not isinstance(row["prompt"], str) or row["prompt_sha256"] != hashlib.sha256(row["prompt"].encode()).hexdigest():
        raise ValueError("rendered prompt identity mismatch")
    if spec["problem"] not in row["prompt"] or c["prompt"]["system"] not in row["prompt"]:
        raise ValueError("rendered prompt omits fixed question or system content")
    for ids_name, count_name in (("prompt_token_ids", "prompt_tokens"), ("output_token_ids", "generated_tokens")):
        ids, count = row[ids_name], row[count_name]
        if (not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids)
                or type(count) is not int or count != len(ids)):
            raise ValueError("raw token counts mismatch")
    g = c["generation"]
    if not row["prompt_tokens"] or row["prompt_tokens"] + g["max_new_tokens"] > g["max_model_len"]:
        raise ValueError("token bounds violate declared context or reservation")
    if row["sampling"] != sampling(spec, c):
        raise ValueError("sampling differs from frozen regime")
    if (not isinstance(row["output_text"], str) or row["finish_reason"] not in ("stop", "length")
            or type(row["truncated"]) is not bool or row["truncated"] != (row["finish_reason"] == "length")
            or row["answer"] != final_answer(row["output_text"])):
        raise ValueError("invalid completion, truncation, or answer extraction")
    times = row["backend_times"]
    if (not isinstance(times, dict) or set(times) != {"arrival_time", "first_scheduled_time", "first_token_time", "finished_time"}
            or any(v is not None and (type(v) not in (int, float) or not math.isfinite(v)) for v in times.values())):
        raise ValueError("invalid backend time receipt")
    expected_latency = (times["finished_time"] - times["arrival_time"]
                        if times["finished_time"] is not None and times["arrival_time"] is not None else None)
    latency = row["request_latency_seconds"]
    if (latency != expected_latency or latency is not None
            and (type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0)):
        raise ValueError("invalid measured request latency")


def load_backend(c=None, receipt_directory=None):
    """Load the pinned public model once; reusable by an external Action scheduler.

    Returns (VLLMBackend, metadata). This does not generate, start a server, or
    create a provider job. The caller owns admission, timeout, and paid budget.
    """
    c = c or contract()
    started = time.monotonic()
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    import torch
    version = importlib.metadata.version("vllm")
    if version.split("+")[0] != c["image"]["vllm_version"]:
        raise ValueError("vLLM runtime differs from pinned image contract")
    model_path = Path(snapshot_download(c["model"]["repo"], revision=c["model"]["revision"], token=False,
                                       allow_patterns=["*.json", "*.py", "*.safetensors", "*.jinja"]))
    model_files = {p.relative_to(model_path).as_posix(): {"bytes": p.stat().st_size, "sha256": file_hash(p)}
                   for p in sorted(model_path.rglob("*")) if p.is_file() and p.suffix in (".json", ".py", ".safetensors", ".jinja")}
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True, local_files_only=True)
    runtime = {"python": sys.version, "packages": {p: importlib.metadata.version(p) for p in ("vllm", "torch", "transformers", "huggingface_hub")},
               "cuda": torch.version.cuda, "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
               "declared_image": c["image"]["reference"], "provider_image_independently_verified": False}
    backend = VLLMBackend(model_path, tokenizer, c)
    metadata = {"model": c["model"], "effective_contract_sha256": c["effective_sha256"],
                "runtime": runtime, "runtime_sha256": digest(runtime),
                "model_files": model_files, "model_files_sha256": digest(model_files),
                "model_loading_wall_seconds": time.monotonic() - started}
    if receipt_directory is not None:
        directory = Path(receipt_directory)
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(directory / "MODEL_FILES.json", model_files)
        atomic_json(directory / "RUNTIME.json", runtime)
    return backend, metadata


class LazyVLLMBackend:
    """No model download/loading until the first admitted Action executes.

    `metadata` and `observations` remain available to the caller even when its
    generic decision object omits backend-specific raw data. Optional sidecars
    retain each successful call atomically. Failed calls retain no fake row.
    """
    def __init__(self, c=None, receipt_directory=None, loader=load_backend):
        self.c = c or custom_configuration()
        self.receipt_directory = Path(receipt_directory) if receipt_directory is not None else None
        self.loader, self.backend, self.metadata, self.observations = loader, None, None, []

    def generate(self, specs):
        if self.backend is None:
            self.backend, self.metadata = self.loader(self.c, self.receipt_directory)
        rows = self.backend.generate(specs)
        if len(rows) != len(specs):
            raise ValueError("missing lazy backend output")
        for spec, row in zip(specs, rows):
            validate_generated_row(row, spec, self.c)
        receipt = {"specification_sha256": digest(list(specs)), "rows": rows,
                   "effective_contract_sha256": self.c["effective_sha256"],
                   "runtime_sha256": self.metadata["runtime_sha256"],
                   "model_files_sha256": self.metadata["model_files_sha256"]}
        receipt["sha256"] = digest(receipt)
        if self.receipt_directory is not None:
            self.receipt_directory.mkdir(parents=True, exist_ok=True)
            path = self.receipt_directory / f"call-{len(self.observations):06d}.json"
            if path.exists():
                raise ValueError("existing raw callback receipt; use a fresh output directory")
            atomic_json(path, receipt)
        self.observations.append(receipt)
        return rows


@dataclass(frozen=True)
class BatchObservation(Observation):
    rows: tuple = ()
    batch_wall_seconds: float = 0.0


@dataclass(frozen=True)
class AnswerObservation(Observation):
    row: dict | None = None
    prompt_tokens: int = 0
    wall_seconds: float = 0.0


def make_answer_action(backend, request, index, action_id, regime="greedy", c=None):
    """Expose one custom question as a lazy shared Action with full raw receipt."""
    c = c or backend.c
    validate_request(request)
    if type(index) is not int or not 0 <= index < 500:
        raise ValueError("input ordinal must be within the bounded 500-question scope")
    spec = {"index": index, "unique_id": request["id"], "problem": request["problem"],
            "regime": regime, "seed": 1729 + index}
    batch = make_batch_action(backend, [spec], c, action_id)
    def execute():
        observation = batch.execute()
        row = observation.rows[0]
        answer = row["answer"]
        return AnswerObservation(action_id, answer, answer, observation.consumed_cost, "ok",
                                 dict(row), row["prompt_tokens"], observation.batch_wall_seconds)
    return Action(action_id, batch.worst_case_cost, execute)


def make_batch_action(backend, specs, c, action_id):
    """Reusable Action boundary: backend generation starts only in execute()."""
    specs = tuple(dict(s) for s in specs)
    for spec in specs:
        messages(spec, c)                    # schema and label barrier only
    if not specs or len(specs) > c["generation"]["batch_size"]:
        raise ValueError("invalid bounded batch")
    if len({(s["regime"], s["index"]) for s in specs}) != len(specs):
        raise ValueError("duplicate batch question/regime")
    cap = len(specs) * c["generation"]["max_new_tokens"]
    def execute():
        started = time.monotonic()
        rows = backend.generate(specs)
        elapsed = time.monotonic() - started
        if len(rows) != len(specs):
            raise ValueError("missing batch output")
        total = 0
        for spec, row in zip(specs, rows):
            validate_generated_row(row, spec, c)
            total += row["generated_tokens"]
        return BatchObservation(evidence_id=action_id, answer_key=None, answer=None, consumed_cost=total,
                                status="ok", rows=tuple(rows), batch_wall_seconds=elapsed)
    return Action(action_id, cap, execute)


def write_batch(path, rows):
    with Path(str(path) + ".tmp").open("wb") as raw:
        for row in rows:
            raw.write((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())
        raw.flush()
        os.fsync(raw.fileno())
    os.replace(str(path) + ".tmp", path)


def execute_phase(backend, specs, c, phase, outdir, provenance, deadline=None, checkpoint=None):
    outdir = Path(outdir)
    raw_path = outdir / "nemotron.jsonl"
    if raw_path.exists():
        raise ValueError("output already contains generation rows; use a fresh run directory")
    expected = [(s["regime"], s["index"]) for s in specs]
    if len(set(expected)) != len(expected):
        raise ValueError("duplicate phase specification")
    cap = c["phases"][phase]["maximum_generated_tokens"]
    used = actual = prompts = 0
    observed, batches, files, all_records = [], [], {}, []
    run = {"protocol": c["protocol"], "phase": phase, "run_id": provenance["run_id"], "scope": provenance["scope"],
           "effective_contract_sha256": c["effective_sha256"], "provenance_sha256": digest(provenance),
           "expected": expected, "observed": [], "complete": False, "status": "RUNNING",
           "generation_token_cap": cap, "generation_token_charge": 0, "actual_returned_generated_tokens": 0,
           "prompt_tokens": 0, "total_returned_processed_tokens": 0, "row_population_sha256": digest([]),
           "batches": [], "row_files": {}, "model_billing_actual_usd": None}
    atomic_json(outdir / "RUN.json", run)
    batch_size = c["generation"]["batch_size"]
    # Keep regimes in separate batches so smoke timing remains interpretable.
    chunks = []
    for regime in dict.fromkeys(s["regime"] for s in specs):
        same = [s for s in specs if s["regime"] == regime]
        chunks.extend(same[i:i + batch_size] for i in range(0, len(same), batch_size))
    for number, chunk in enumerate(chunks):
        if deadline is not None and time.monotonic() >= deadline:
            run["status"] = "TIME_LIMIT_BETWEEN_BATCHES"
            break
        action = make_batch_action(backend, chunk, c, f"{provenance['run_id']}:batch:{number}")
        if action.worst_case_cost > cap - used:
            run["status"] = "TOKEN_BUDGET_GUARD"
            break
        # Persist the reservation before any backend execution. A hard kill
        # leaves an explicit unresolved batch, never a fabricated success.
        batch = {"action_id": action.action_id, "reserved_generated_tokens": action.worst_case_cost,
                 "charge_before": used, "specs": [(s["regime"], s["index"]) for s in chunk], "status": "RESERVED"}
        batches.append(batch)
        run.update(batches=batches, generation_token_charge=used + action.worst_case_cost)
        atomic_json(outdir / "RUN.json", run)
        try:
            result = action.execute()
            if not isinstance(result, BatchObservation):
                raise ValueError("invalid batch observation")
            if result.consumed_cost > action.worst_case_cost:
                raise ContractViolation("batch consumed more than its reservation; cost cap cannot be certified")
            records = []
            for row in result.rows:
                record = {**row, "protocol": c["protocol"], "run_id": provenance["run_id"],
                          "phase": phase, "effective_contract_sha256": c["effective_sha256"],
                          "provenance_sha256": digest(provenance), "batch_id": action.action_id,
                          "batch_wall_seconds": result.batch_wall_seconds}
                record["sha256"] = digest(record)
                records.append(record)
            row_start = len(all_records)
            all_records.extend(records)
            write_batch(raw_path, all_records)
            files[raw_path.name] = file_hash(raw_path)
            used += result.consumed_cost
            actual += result.consumed_cost
            prompts += sum(r["prompt_tokens"] for r in records)
            observed.extend((r["regime"], r["index"]) for r in records)
            batch.update(status="COMPLETED", charged_generated_tokens=result.consumed_cost,
                         batch_wall_seconds=result.batch_wall_seconds, rows=len(records))
        except ContractViolation as exc:
            batch.update(status="CONTRACT_VIOLATION", charged_generated_tokens=None,
                         error={"type": type(exc).__name__, "message": str(exc)})
            run.update(status="CONTRACT_VIOLATION", complete=False, cost_cap_certified=False,
                       unresolved_actual_consumption=True)
            raise
        except Exception as exc:
            used += action.worst_case_cost
            batch.update(status="FAILED", charged_generated_tokens=action.worst_case_cost,
                         error={"type": type(exc).__name__, "message": str(exc)})
            run["status"] = "BATCH_FAILED"
            break
        finally:
            run.update(observed=observed, generation_token_charge=used, actual_returned_generated_tokens=actual,
                       prompt_tokens=prompts, total_returned_processed_tokens=actual + prompts, batches=batches, row_files=files,
                       row_population_sha256=digest(sorted(observed)))
            atomic_json(outdir / "RUN.json", run)
        if checkpoint is not None:
            checkpoint(raw_path, row_start)
        print(json.dumps({"phase": phase, "completed": len(observed), "expected": len(expected),
                          "generated_tokens": actual, "batch_wall_seconds": batch["batch_wall_seconds"]}), flush=True)
    if sorted(observed) == sorted(expected) and len(observed) == len(set(observed)):
        run.update(status="COMPLETED", complete=True)
    run["row_population_sha256"] = digest(sorted(observed))
    atomic_json(outdir / "RUN.json", run)
    return run


def source_receipt(source_sha):
    if not re.fullmatch(r"[0-9a-f]{40}", source_sha):
        raise ValueError("immutable source SHA required")
    files = {name: file_hash(ROOT / name) for name in SOURCE_FILES}
    supplied = ROOT / "SOURCE_MANIFEST.json"
    if supplied.exists():
        manifest = json.loads(supplied.read_text())
        if manifest["source_sha"] != source_sha or manifest["files"] != files:
            raise ValueError("downloaded source manifest mismatch")
    else:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        if head != source_sha or subprocess.check_output(["git", "status", "--porcelain", "--", *SOURCE_FILES], cwd=ROOT, text=True).strip():
            raise ValueError("source checkout must match a clean immutable revision")
    return {"repo": "clpi/deterministic-llms", "source_sha": source_sha, "files": files}


def obtain_dataset(path, c, directory):
    if path:
        dataset_bytes(path, c)
        return Path(path)
    d = c["dataset"]
    url = f"https://huggingface.co/datasets/{d['repo']}/resolve/{d['revision']}/{d['filename']}"
    target = Path(directory) / "inputs/math-test.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        raw = response.read(2 * 1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != d["sha256"]:
        raise ValueError("downloaded dataset digest mismatch")
    target.write_bytes(raw)
    return target


def run(args):
    signal.signal(signal.SIGTERM, request_termination)
    signal.signal(signal.SIGINT, request_termination)
    custom = args.phase == "custom"
    c = custom_configuration() if custom else contract()
    if custom and (not args.input_jsonl or args.dataset) or not custom and args.input_jsonl:
        raise ValueError("custom input requires phase custom and excludes the benchmark dataset option")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / "RUN.json").exists() or (outdir / "PROVENANCE.json").exists():
        raise ValueError("fresh output directory required")
    if args.require_mounted_output and not any(os.path.ismount(p) for p in (outdir, *outdir.parents) if str(p) != "/"):
        raise ValueError("requested persistent output mount is not observed")
    started = time.monotonic()
    source = source_receipt(args.source_sha)
    atomic_json(outdir / "SOURCE.json", source)
    atomic_json(outdir / "EFFECTIVE_CONTRACT.json", c)
    atomic_json(outdir / "RUN.json", {"status": "PREPARING", "phase": args.phase, "complete": False})
    attempt_id = args.attempt_id or uuid.uuid4().hex
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", attempt_id):
        raise ValueError("invalid attempt identity")
    job_receipt = {"source_sha": args.source_sha, "attempt_id": attempt_id, "protocol": c["protocol"],
                   "phase": args.phase, "status": "PREPARING", "scope_complete": False,
                   "export_mode": args.export_mode, "retained_manifest_sha256": None,
                   "provider_actual_charge_usd": None}
    atomic_json(outdir / "JOB_RECEIPT.json", job_receipt)
    exit_code = 1
    try:
        if custom:
            questions, scope = load_custom_questions(args.input_jsonl, c)
            scope["regime"] = args.regime
            specs = [{**q, "regime": args.regime, "seed": 1729 + q["index"]} for q in questions]
            (outdir / "INPUT.txt").write_bytes(Path(args.input_jsonl).read_bytes())
        else:
            dataset_path = obtain_dataset(args.dataset, c, outdir)
            questions = load_questions(dataset_path, c)
            specs = specifications(questions, args.phase)
            scope = {"kind": "math500", "dataset": c["dataset"], "phase": args.phase,
                     "ordered_question_sha256": digest(questions), "records": len(questions),
                     "benchmark_scoring_allowed": True}
        backend, metadata = load_backend(c, outdir)
        provenance = {"run_id": uuid.uuid4().hex, "source": source, "model": c["model"], "scope": scope,
                      "effective_contract_sha256": c["effective_sha256"], "runtime_sha256": metadata["runtime_sha256"],
                      "model_files_sha256": metadata["model_files_sha256"],
                      "model_loading_wall_seconds": metadata["model_loading_wall_seconds"]}
        atomic_json(outdir / "PROVENANCE.json", provenance)
        job_receipt.update(status="RUNNING", run_id=provenance["run_id"],
                           provenance_sha256=digest(provenance), scope=scope)
        atomic_json(outdir / "JOB_RECEIPT.json", job_receipt)
        checkpoint = None
        if args.export_mode == "checkpoints":
            from hf_checkpoint_stream import emit_checkpoint
            checkpoint = emit_checkpoint
        receipt = execute_phase(backend, specs, c, args.phase, outdir, provenance,
                                deadline=started + args.seconds, checkpoint=checkpoint)
        exit_code = 0 if receipt["complete"] else 2
    except Exception as exc:
        atomic_json(outdir / "FAILURE.json", {"type": type(exc).__name__, "message": str(exc), "complete": False})
        current = json.loads((outdir / "RUN.json").read_text())
        current.update(status="FAILED", complete=False)
        atomic_json(outdir / "RUN.json", current)
        print(json.dumps({"phase": args.phase, "error": type(exc).__name__, "message": str(exc)}), flush=True)
    finally:
        latest_run = json.loads((outdir / "RUN.json").read_text())
        job_receipt.update(status=latest_run["status"], scope_complete=latest_run["complete"])
        atomic_json(outdir / "JOB_RECEIPT.json", job_receipt)
        retained = sorted(p.relative_to(outdir).as_posix() for p in outdir.rglob("*")
                          if p.is_file() and p.name != "math-test.jsonl" and not p.name.endswith(".tmp")
                          and p.name not in ("ARTIFACT_FILES.json", "EXPORT_ERROR.json", "JOB_RECEIPT.json",
                                             "ARTIFACT_MANIFEST.json", "CHECKPOINT_IDENTITIES.json"))
        atomic_json(outdir / "ARTIFACT_FILES.json", {name: file_hash(outdir / name) for name in retained})
        if args.export_mode == "checkpoints":
            try:
                from hf_checkpoint_stream import emit_terminal
                emit_terminal(outdir)
            except Exception as exc:
                atomic_json(outdir / "EXPORT_ERROR.json", {"type": type(exc).__name__, "message": str(exc),
                                                           "complete_raw_log_export": False})
                print("NEMOTRON_CHECKPOINT_EXPORT_FAILED " + json.dumps({"type": type(exc).__name__, "message": str(exc)}), flush=True)
                exit_code = 3
        elif args.export_mode == "logs":
            try:
                from hf_receipts import emit_artifact
                emit_artifact(outdir, files=retained + ["ARTIFACT_FILES.json", "JOB_RECEIPT.json"])
            except Exception as exc:
                atomic_json(outdir / "EXPORT_ERROR.json", {"type": type(exc).__name__, "message": str(exc),
                                                           "complete_raw_log_export": False})
                print("NEMOTRON_EXPORT_FAILED " + json.dumps({"type": type(exc).__name__, "message": str(exc)}), flush=True)
                exit_code = 3
                # Export the explicit failure and metadata even if the full raw
                # cohort exceeds the capped log transport. The grader still
                # requires every raw row file and will reject this summary.
                try:
                    compact = [name for name in retained if name != "nemotron.jsonl" and name != "INPUT.txt"]
                    emit_artifact(outdir, files=compact + ["EXPORT_ERROR.json", "ARTIFACT_FILES.json", "JOB_RECEIPT.json"])
                except Exception as metadata_exc:
                    print("NEMOTRON_METADATA_EXPORT_FAILED " + type(metadata_exc).__name__, flush=True)
        print(json.dumps({"phase": args.phase, "exit_code": exit_code,
                          "wall_seconds": time.monotonic() - started, "actual_provider_charge_usd": None}), flush=True)
    return exit_code


def validate_run(directory, dataset_path=None):
    """Verify raw identity, exact population, regime, and reservation ledger.

    This checker does not read gold fields or claim that self-recorded runtime
    metadata is independent provider attestation.
    """
    directory = Path(directory)
    read = lambda name: json.loads((directory / name).read_text())
    run_record, provenance = read("RUN.json"), read("PROVENANCE.json")
    custom = run_record.get("phase") == "custom"
    c = custom_configuration() if custom else contract()
    if (run_record.get("protocol") != c["protocol"] or read("EFFECTIVE_CONTRACT.json") != c
            or run_record.get("phase") not in c["phases"]
            or run_record.get("effective_contract_sha256") != c["effective_sha256"]
            or provenance.get("effective_contract_sha256") != c["effective_sha256"]
            or provenance.get("model") != c["model"]
            or run_record.get("provenance_sha256") != digest(provenance)
            or run_record.get("run_id") != provenance.get("run_id")):
        raise ValueError("run provenance differs from frozen protocol")
    source = read("SOURCE.json")
    if (source != provenance.get("source") or source.get("repo") != "clpi/deterministic-llms"
            or not re.fullmatch(r"[0-9a-f]{40}", source.get("source_sha", ""))
            or set(source.get("files", {})) != set(SOURCE_FILES)
            or any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in source["files"].values())):
        raise ValueError("source revision or file manifest mismatch")
    pins = {"tasks/NEMOTRON_MATH_CONTRACT.json": CONTRACT_SHA,
            "tasks/NEMOTRON_MATH_RUNTIME_AMENDMENT.json": AMENDMENT_SHA,
            "tasks/NEMOTRON_CUSTOM_CONTRACT.json": CUSTOM_SHA}
    if any(source["files"][name] != sha for name, sha in pins.items()):
        raise ValueError("source manifest contract pin mismatch")
    runtime, model_files = read("RUNTIME.json"), read("MODEL_FILES.json")
    if (digest(runtime) != provenance.get("runtime_sha256")
            or digest(model_files) != provenance.get("model_files_sha256")
            or runtime.get("packages", {}).get("vllm", "").split("+")[0] != c["image"]["vllm_version"]
            or runtime.get("declared_image") != c["image"]["reference"]
            or not model_files or not any(name.endswith(".safetensors") for name in model_files)):
        raise ValueError("model snapshot or runtime receipt mismatch")
    phase = run_record["phase"]
    if custom:
        questions, scope = load_custom_questions(directory / "INPUT.txt", c)
        regime = provenance.get("scope", {}).get("regime")
        if regime not in c["regimes"]:
            raise ValueError("custom regime not declared")
        scope["regime"] = regime
        specs = [{**q, "regime": regime, "seed": 1729 + q["index"]} for q in questions]
    else:
        if dataset_path is None:
            raise ValueError("exact pinned benchmark input required")
        questions = load_questions(dataset_path, c)
        specs = specifications(questions, phase)
        scope = {"kind": "math500", "dataset": c["dataset"], "phase": phase,
                 "ordered_question_sha256": digest(questions), "records": len(questions),
                 "benchmark_scoring_allowed": True}
    if provenance.get("scope") != scope or run_record.get("scope") != scope:
        raise ValueError("input scope or population identity mismatch")
    expected_list = [[s["regime"], s["index"]] for s in specs]
    expected = {tuple(k) for k in expected_list}
    spec_by_key = {(s["regime"], s["index"]): s for s in specs}
    if run_record.get("expected") != expected_list:
        raise ValueError("expected phase inventory mismatch")
    files = run_record["row_files"]
    actual_files = {p.name for p in directory.glob("*.jsonl")}
    if actual_files != set(files):
        raise ValueError("raw file inventory differs from run receipt")
    rows, ordered_keys = {}, []
    extras = {"protocol", "run_id", "phase", "effective_contract_sha256", "provenance_sha256", "batch_id", "batch_wall_seconds", "sha256"}
    for name, sha in sorted(files.items()):
        if name != "nemotron.jsonl" or file_hash(directory / name) != sha:
            raise ValueError("raw batch path or hash mismatch")
        with (directory / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                key = row["regime"], row["index"]
                if (set(row) != GENERATED_FIELDS | extras or key in rows or key not in expected
                        or row["sha256"] != digest({k: v for k, v in row.items() if k != "sha256"})):
                    raise ValueError("duplicate, foreign, or corrupted generation")
                if (row["run_id"] != run_record["run_id"] or row["provenance_sha256"] != digest(provenance)
                        or row["phase"] != phase or row["protocol"] != c["protocol"]
                        or row["effective_contract_sha256"] != c["effective_sha256"]):
                    raise ValueError("mixed generation cohorts")
                validate_generated_row({k: row[k] for k in GENERATED_FIELDS}, spec_by_key[key], c)
                if (type(row["batch_wall_seconds"]) not in (int, float)
                        or not math.isfinite(row["batch_wall_seconds"]) or row["batch_wall_seconds"] < 0):
                    raise ValueError("invalid batch latency")
                rows[key] = row
                ordered_keys.append(list(key))
    # Independently reconstruct every admitted batch and its full failure charge.
    chunks, size = [], c["generation"]["batch_size"]
    for regime in dict.fromkeys(s["regime"] for s in specs):
        same = [s for s in specs if s["regime"] == regime]
        chunks.extend(same[i:i + size] for i in range(0, len(same), size))
    charged = 0
    completed_keys = set()
    batches = run_record["batches"]
    if len(batches) > len(chunks):
        raise ValueError("too many admitted batches")
    for number, batch in enumerate(batches):
        chunk = chunks[number]
        keys = [(s["regime"], s["index"]) for s in chunk]
        action_id = f"{provenance['run_id']}:batch:{number}"
        reservation = len(chunk) * c["generation"]["max_new_tokens"]
        if (batch["action_id"] != action_id or batch["reserved_generated_tokens"] != reservation
                or batch["charge_before"] != charged or batch["specs"] != [list(k) for k in keys]):
            raise ValueError("batch admission or reservation mismatch")
        if batch["status"] == "COMPLETED":
            if any(key not in rows for key in keys):
                raise ValueError("completed batch has missing row")
            batch_rows = [rows[key] for key in keys]
            actual = sum(r["generated_tokens"] for r in batch_rows)
            if (batch["charged_generated_tokens"] != actual or batch["rows"] != len(chunk)
                    or any(r["batch_id"] != action_id or r["batch_wall_seconds"] != batch["batch_wall_seconds"] for r in batch_rows)):
                raise ValueError("successful batch charge or timing mismatch")
            charged += actual
            completed_keys.update(keys)
        elif batch["status"] in ("FAILED", "RESERVED"):
            if number != len(batches) - 1 or any(key in rows for key in keys):
                raise ValueError("failed or unresolved batch cannot contain completed rows or successors")
            if batch["status"] == "FAILED" and batch["charged_generated_tokens"] != reservation:
                raise ValueError("failed batch must charge full reservation")
            charged += reservation
        else:
            raise ValueError("unknown batch ledger status")
    generated, prompt = sum(r["generated_tokens"] for r in rows.values()), sum(r["prompt_tokens"] for r in rows.values())
    if (completed_keys != set(rows) or set(files) != ({"nemotron.jsonl"} if rows else set())
            or run_record["observed"] != ordered_keys
            or run_record["row_population_sha256"] != digest(sorted(rows))
            or run_record["generation_token_cap"] != c["phases"][phase]["maximum_generated_tokens"]
            or not charged <= run_record["generation_token_cap"]
            or run_record["generation_token_charge"] != charged
            or run_record["actual_returned_generated_tokens"] != generated
            or run_record["prompt_tokens"] != prompt or run_record["total_returned_processed_tokens"] != generated + prompt):
        raise ValueError("phase accounting or observed inventory mismatch")
    if type(run_record["complete"]) is not bool or (run_record["status"] == "COMPLETED") != run_record["complete"]:
        raise ValueError("inconsistent completion status")
    if run_record["complete"] and set(rows) != expected:
        raise ValueError("incomplete population claimed complete")
    if (directory / "ARTIFACT_MANIFEST.json").exists():
        manifest, job = read("ARTIFACT_MANIFEST.json"), read("JOB_RECEIPT.json")
        manifest_sha = digest({k: v for k, v in manifest.items() if k != "manifest_sha256"})
        if (manifest.get("manifest_sha256") != manifest_sha or job.get("retained_manifest_sha256") != manifest_sha
                or job.get("source_sha") != source["source_sha"] or manifest.get("source_sha") != source["source_sha"]
                or manifest.get("attempt_id") != job.get("attempt_id")
                or job.get("scope_complete") != run_record["complete"]):
            raise ValueError("transport source, attempt, or completion binding mismatch")
        for name, identity in manifest["files"].items():
            path = directory / name
            if (Path(name).is_absolute() or ".." in Path(name).parts or not path.is_file() or path.is_symlink()
                    or path.stat().st_size != identity["bytes"] or file_hash(path) != identity["sha256"]):
                raise ValueError("retained transport file identity mismatch")
    return c, run_record, provenance, expected, rows


def grade(directory, dataset_path):
    """Raw validation first, then separate gold evaluation of MATH cohorts."""
    directory = Path(directory)
    if json.loads((directory / "RUN.json").read_text()).get("phase") == "custom":
        raise ValueError("custom input cannot receive MATH-500 accuracy or completeness")
    c, run_record, provenance, expected, rows = validate_run(directory, dataset_path)
    if importlib.metadata.version("math-verify") != "0.8.0":
        raise ValueError("offline judge version must be math-verify 0.8.0")
    from math_verify import parse, verify
    data, judged = dataset_bytes(dataset_path, c), []
    for (regime, index), row in sorted(rows.items()):
        answer, ok, error = row["answer"], False, None
        if answer is not None:
            try:
                gold, predicted = parse(f"${data[index]['answer']}$"), parse(f"${answer}$")
                ok = bool(gold) and bool(predicted) and bool(verify(gold, predicted, timeout_seconds=3))
            except Exception as exc:
                error = type(exc).__name__
        judged.append({"regime": regime, "index": index, "answer": answer, "correct": ok,
                       "judge_error": error, "truncated": row["truncated"], "row_sha256": row["sha256"]})
    metrics = {}
    for regime in sorted({key[0] for key in expected}):
        group = [j for j in judged if j["regime"] == regime]
        records = [r for (s, _), r in rows.items() if s == regime]
        n = len(group)
        metrics[regime] = {"expected": sum(s == regime for s, _ in expected), "observed": n,
                           "correct": sum(j["correct"] for j in group),
                           "observed_accuracy": sum(j["correct"] for j in group) / n if n else None,
                           "truncated": sum(j["truncated"] for j in group),
                           "missing_final_answer": sum(j["answer"] is None for j in group),
                           "judge_errors": sum(j["judge_error"] is not None for j in group),
                           "generated_tokens": sum(r["generated_tokens"] for r in records),
                           "prompt_tokens": sum(r["prompt_tokens"] for r in records)}
    summary = {"protocol": c["protocol"], "phase": run_record["phase"], "complete": run_record["complete"],
               "metrics": metrics, "missing": sorted(expected - set(rows)), "judgments": judged,
               "source_run_sha256": file_hash(directory / "RUN.json"), "dataset_sha256": c["dataset"]["sha256"],
               "effective_contract_sha256": c["effective_sha256"], "claims": c["claims"],
               "scope": "separate new-model capability cohort on reused MATH-500; no accuracy-based smoke selection",
               "actual_provider_charge_usd": None}
    atomic_json(directory / "SCORE.json", summary)
    return summary


def paired_grade(primary_dir, secondary_dir, dataset_path):
    first, second = grade(primary_dir, dataset_path), grade(secondary_dir, dataset_path)
    if (first["phase"] != "primary" or second["phase"] != "secondary"
            or not first["complete"] or not second["complete"]):
        raise ValueError("paired comparison requires complete primary 500 and secondary 100")
    provenance = [json.loads((Path(p) / "PROVENANCE.json").read_text()) for p in (primary_dir, secondary_dir)]
    if (provenance[0]["run_id"] == provenance[1]["run_id"]
            or any(provenance[0][field] != provenance[1][field]
                   for field in ("source", "model", "effective_contract_sha256", "model_files_sha256"))):
        raise ValueError("paired cohorts require identical source, model snapshot, and protocol")
    a = {j["index"]: j for j in first["judgments"] if j["index"] % 5 == 0}
    b = {j["index"]: j for j in second["judgments"]}
    ids = expected_ids("secondary")
    if set(a) != set(ids) or set(b) != set(ids):
        raise ValueError("paired population differs from fixed100")
    counts = Counter((bool(a[i]["correct"]), bool(b[i]["correct"])) for i in ids)
    result = {"population": "fixed100 indices index%5==0; existing reused MATH-500",
              "ids": ids, "n": 100, "greedy_correct": sum(a[i]["correct"] for i in ids),
              "sampled_correct": sum(b[i]["correct"] for i in ids),
              "both_correct": counts[True, True], "greedy_only": counts[True, False],
              "sampled_only": counts[False, True], "neither_correct": counts[False, False],
              "source_scores": {"primary": digest(first), "secondary": digest(second)},
              "policy_selection": None, "generalization_established": False}
    atomic_json(Path(secondary_dir) / "PAIRED.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--phase", choices=("smoke", "primary", "secondary", "custom"), required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--source-sha", required=True)
    p.add_argument("--dataset")
    p.add_argument("--input-jsonl")
    p.add_argument("--regime", choices=("greedy", "sampled"), default="greedy")
    p.add_argument("--attempt-id")
    p.add_argument("--export-mode", choices=("checkpoints", "logs", "local"), default="checkpoints")
    p.add_argument("--seconds", type=int, default=900)
    p.add_argument("--require-mounted-output", action="store_true")
    p = sub.add_parser("grade")
    p.add_argument("directory")
    p.add_argument("--dataset", required=True)
    p.add_argument("--paired-primary", help="complete primary directory when grading the separate secondary100")
    p = sub.add_parser("validate")
    p.add_argument("directory")
    p.add_argument("--dataset", help="required only for MATH scopes; custom uses retained INPUT.txt")
    args = parser.parse_args()
    if args.command == "run":
        if not 1 <= args.seconds <= 86400:
            raise ValueError("bounded cooperative runtime required")
        return run(args)
    if args.command == "validate":
        _, run_record, _, expected, rows = validate_run(args.directory, args.dataset)
        print(json.dumps({"phase": run_record["phase"], "complete": run_record["complete"],
                          "expected": len(expected), "observed": len(rows), "scope": run_record["scope"]}, indent=2))
        return 0 if run_record["complete"] else 2
    if args.paired_primary:
        print(json.dumps(paired_grade(args.paired_primary, args.directory, args.dataset), indent=2))
        return 0
    summary = grade(args.directory, args.dataset)
    print(json.dumps({k: v for k, v in summary.items() if k != "judgments"}, indent=2))
    return 0 if summary["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
