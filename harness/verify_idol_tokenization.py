"""Independent CPU tokenizer and prompt-construction audit for retained HF runs.

Only an explicit tokenizer/config/vocabulary allowlist can be downloaded. Every
download is anonymous, revision-pinned, and checked against the model receipt.
AutoTokenizer then reads a directory containing only verified local files.
No model class, model weights, or inference API is used.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import tempfile
import time

import idol_prlm_verify as V


TOKENIZER_FILES = frozenset({"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model",
    "spiece.model", "sentencepiece.bpe.model", "chat_template.jinja"})
REQUIRED_FILES = {"config.json", "tokenizer.json", "tokenizer_config.json"}
EOS = (151643, 151645)
MAX_FILE_BYTES = 64 * 1024 * 1024
SOURCE_FILES = ("harness/value.py", "harness/value_math.py", "harness/idol_prlm_experiment.py")


def read(root, name):
    return V._json(V.artifact(root, name).read_bytes())


def _shape(node):
    return ast.dump(node, include_attributes=False)


def _assignment(tree, name):
    values = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)]
    V.require(len(values) == 1, "ambiguous or missing frozen prompt assignment: " + name)
    return values[0]


def _prefix(source, exemplar_name, prefix_name, template):
    """Read literal exemplars and verify the exact source join expression.

    This small AST check avoids importing benchmark runners or evaluating
    arbitrary source while still binding the computed PREFIX constant itself.
    """
    tree = ast.parse(source)
    examples = ast.literal_eval(_assignment(tree, exemplar_name))
    V.require(type(examples) is list and bool(examples)
              and all(type(pair) in (tuple, list) and len(pair) == 2
                      and all(type(value) is str for value in pair) for pair in examples),
              "literal string prompt exemplars required")
    expression = '"".join(f' + repr(template) + ' for q, a in ' + exemplar_name + ')'
    expected = ast.parse(expression, mode="eval").body
    V.require(_shape(_assignment(tree, prefix_name)) == _shape(expected), "frozen prefix construction changed")
    return "".join(template.format(q=q, a=a) for q, a in examples)


def prompt_sources(bundle, source_root, *, expected_source_sha=None):
    manifest = read(bundle, "launcher/SOURCE.json")
    V.require(manifest.get("schema") == "prlm.idol-hf.source.v1"
              and (expected_source_sha is None or manifest["source_sha"] == expected_source_sha),
              "tokenizer audit source commit differs")
    sources, hashes = {}, {}
    for name in SOURCE_FILES:
        data = V.artifact(source_root, name).read_bytes()
        V.require(manifest["files"][name]["sha256"] == V.sha(data), "prompt source differs from executed source: " + name)
        hashes[name] = V.sha(data)
        sources[name] = data.decode("utf-8")
    expected_function = ast.parse('''def prompt_for(question):
    if question["benchmark"] == "gsm8k":
        from value import PREFIX
        return PREFIX + "Q: " + question["problem"] + "\\nA:"
    from value_math import COT_PREFIX
    return COT_PREFIX + "Problem:\\n" + question["problem"] + "\\n\\nSolution:\\n"
''').body[0]
    worker = ast.parse(sources["harness/idol_prlm_experiment.py"])
    functions = [node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == "prompt_for"]
    V.require(len(functions) == 1 and _shape(functions[0]) == _shape(expected_function),
              "prompt dispatcher differs from the audited source template")
    suffix = ast.parse('question["problem"] + "\\nShow the arithmetic clearly."', mode="eval").body
    V.require(_shape(_assignment(worker, "changed_problem")) == _shape(suffix), "controlled problem edit differs")
    prefixes = {"gsm8k": _prefix(sources["harness/value.py"], "EXEMPLARS", "PREFIX", "Q: {q}\nA: {a}\n\n"),
                "math": _prefix(sources["harness/value_math.py"], "COT_EXEMPLARS", "COT_PREFIX",
                                "Problem:\n{q}\n\nSolution:\n{a}\n\n")}
    return prefixes, {"source_sha": manifest["source_sha"], "files_sha256": hashes,
                      "prefix_sha256": {name: V.sha(value.encode()) for name, value in prefixes.items()}}


def expected_prompt(question, prefixes, *, edited=False):
    problem = question["problem"] + ("\nShow the arithmetic clearly." if edited else "")
    V.require(type(problem) is str and question["benchmark"] in prefixes, "invalid retained problem")
    if question["benchmark"] == "gsm8k":
        return prefixes["gsm8k"] + "Q: " + problem + "\nA:"
    return prefixes["math"] + "Problem:\n" + problem + "\n\nSolution:\n"


def download_files(receipt, cache_root, fetch):
    """Fetch only admitted small tokenizer files into /tmp and check all bytes."""
    cache_root = Path(cache_root).resolve()
    V.require(cache_root.is_relative_to(Path("/tmp").resolve()), "tokenizer download cache must remain under /tmp")
    files = {name: value for name, value in receipt["files_sha256"].items() if name in TOKENIZER_FILES}
    V.require(REQUIRED_FILES <= set(files) and all(V.digest(value) for value in files.values()),
              "complete hash-pinned tokenizer files required")
    V.require(type(receipt["revision"]) is str and len(receipt["revision"]) == 40
              and all(char in "0123456789abcdef" for char in receipt["revision"]), "exact model revision required")
    identity = V.sha(V.canonical({"repo": receipt["repo"], "revision": receipt["revision"], "files": files}).encode())
    verified = cache_root / "verified" / identity
    verified.mkdir(parents=True, exist_ok=True)
    retained = {}
    for name, expected in sorted(files.items()):
        downloaded = Path(fetch(repo_id=receipt["repo"], filename=name, revision=receipt["revision"],
                                token=False, cache_dir=str(cache_root / "hub"), endpoint="https://huggingface.co",
                                local_files_only=False))
        V.require(downloaded.resolve().is_relative_to(cache_root), "download escaped the isolated tokenizer cache")
        V.require(downloaded.stat().st_size <= MAX_FILE_BYTES, "oversized tokenizer/config file")
        data = downloaded.read_bytes()
        V.require(V.sha(data) == expected, "downloaded tokenizer bytes differ from the worker: " + name)
        with tempfile.NamedTemporaryFile(dir=verified, prefix="fetch-", delete=False) as temporary:
            temporary.write(data)
            staged = Path(temporary.name)
        staged.replace(verified / name)
        retained[name] = {"sha256": expected, "bytes": len(data)}
    V.require({path.name for path in verified.iterdir()} == set(files), "unverified files appeared in tokenizer input directory")
    return verified, retained


def load_tokenizer(receipt, cache_root):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    directory, files = download_files(receipt, cache_root, hf_hub_download)
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False, use_fast=True)
    # Loading must not alter any of the qualified bytes.
    V.require(all(V.sha((directory / name).read_bytes()) == record["sha256"] for name, record in files.items()),
              "qualified tokenizer files changed while loading")
    return tokenizer, files


def verify_row(row, question, prefixes, tokenizer, *, edited=False):
    V.require(row["prompt"] == expected_prompt(question, prefixes, edited=edited),
              "retained prompt does not match the frozen exemplars and question")
    V.token_bytes(row["input_ids"]); V.token_bytes(row["output_ids"])
    encoded = list(tokenizer(row["prompt"], add_special_tokens=False).input_ids)
    V.require(encoded == row["input_ids"], "independent HF prompt tokenization differs")
    output = row["output_ids"]
    ending = next((at for at, token in enumerate(output) if token in EOS), len(output))
    if ending < len(output):
        V.require(ending == len(output) - 1 and row["stop_reason"] == "eos", "tokens appear after an EOS or its stop reason differs")
    else:
        V.require(row["stop_reason"] != "eos", "EOS stopping reason lacks an EOS token")
    decoded = tokenizer.decode(output[:ending], skip_special_tokens=False)
    V.require(decoded == row["text"], "independent HF output detokenization differs")
    return {"run_id": row["run_id"], "input_tokens": len(encoded), "output_tokens": len(output),
            "prompt_sha256": V.sha(row["prompt"].encode()), "text_sha256": V.sha(decoded.encode())}


def verify_bundle(directory, *, source_root=None, cache_root="/tmp/idol-tokenizer-audit-cache", expected_source_sha=None):
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    bundle = Path(directory).resolve()
    root = bundle / "experiment"
    source_root = Path(source_root or Path(__file__).resolve().parents[1])
    prefixes, sources = prompt_sources(bundle, source_root, expected_source_sha=expected_source_sha)
    contract = read(root, "CONTRACT.json")
    questions = V.json_lines(V.artifact(root, "QUESTIONS.jsonl"))
    by_question = {question["question_id"]: question for question in questions}
    V.require(questions and len(by_question) == len(questions), "unique retained question inventory required")
    rows = V.json_lines(V.artifact(root, "records.jsonl"))
    V.require(len({row["run_id"] for row in rows}) == len(rows), "duplicate primary tokenizer audit run")
    V.require(set(row["model_key"] for row in rows) == set(contract["models"]), "tokenizer model coverage differs")
    results, checked_inputs = [], {"records.jsonl": V.sha(V.artifact(root, "records.jsonl").read_bytes()),
                                  "QUESTIONS.jsonl": V.sha(V.artifact(root, "QUESTIONS.jsonl").read_bytes())}
    for model_key, spec in sorted(contract["models"].items()):
        receipt_path = "models/" + model_key + ".json"
        receipt = read(root, receipt_path)
        checked_inputs[receipt_path] = V.sha(V.artifact(root, receipt_path).read_bytes())
        V.require(receipt["repo"] == spec["repo"] and receipt["revision"] == spec["revision"]
                  and receipt["eos_ids"] == list(EOS), "tokenizer model revision or decoding EOS contract differs")
        tokenizer, files = load_tokenizer(receipt, cache_root)
        verified = []
        primary = [row for row in rows if row["model_key"] == model_key]
        for row in primary:
            V.require(row["question_id"] in by_question, "primary prompt uses an undeclared question")
            verified.append(verify_row(row, by_question[row["question_id"]], prefixes, tokenizer))
        for label in ("initial", "edited", "cold-reference"):
            path = "controls/" + model_key + "/" + label + ".json"
            control = read(root, path)
            V.require(control["model_key"] == model_key and control["run_id"] == "control/" + model_key + "/" + label,
                      "tokenizer control row identity differs")
            checked_inputs[path] = V.sha(V.artifact(root, path).read_bytes())
            verified.append(verify_row(control, questions[0], prefixes, tokenizer, edited=label != "initial"))
        results.append({"model_key": model_key, "repo": receipt["repo"], "revision": receipt["revision"],
            "verified_files": files, "tokenizer_class": type(tokenizer).__module__ + "." + type(tokenizer).__name__,
            "is_fast": bool(tokenizer.is_fast), "vocabulary_size": len(tokenizer),
            "worker_transformers": receipt["transformers"], "primary_rows": len(primary), "control_rows": 3,
            "verified_rows": verified})
    versions = {name: importlib.metadata.version(name) for name in ("transformers", "tokenizers", "huggingface_hub")}
    worker_versions = read(bundle, "launcher/RUNTIME.json")["packages"]
    return {"schema": "prlm.idol-hf-tokenization-verification.v1", "verified": True, "sources": sources,
        "inputs_sha256": checked_inputs, "models": results, "local_versions": versions,
        "worker_versions": {name: worker_versions.get(name) for name in versions},
        "all_worker_transformers_versions_match": all(model["worker_transformers"] == versions["transformers"] for model in results),
        "worker_tokenizers_version_recorded": "tokenizers" in worker_versions,
        "primary_rows": len(rows), "control_rows": 3 * len(results),
        "prompt_construction_checked": True, "prompt_tokenization_independently_reexecuted": True,
        "output_detokenization_independently_reexecuted": True,
        "question_dataset_reloaded": False, "model_weights_downloaded": False, "model_forward_calls": 0,
        "downloads_authenticated": False, "tokenizer_remote_code_enabled": False,
        "started_at": started_at, "finished_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="assembled launcher/experiment bundle")
    parser.add_argument("--source-root")
    parser.add_argument("--source-sha")
    parser.add_argument("--cache-root", default="/tmp/idol-tokenizer-audit-cache")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = verify_bundle(args.directory, source_root=args.source_root, cache_root=args.cache_root,
                           expected_source_sha=args.source_sha)
    text = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)
        print(json.dumps({"verified": True, "report": str(output), "elapsed_seconds": result["elapsed_seconds"],
                          "primary_rows": result["primary_rows"], "control_rows": result["control_rows"]}))
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
