"""Real HF generation through compiled Idol and the existing shared Journal.

The native program owns the complete integer-score token selection, including
canonical ties and the runner-up. The neural forward pass and tokenizer remain
the pinned HF implementation. This is a local-token optimum, not an optimal
whole sequence. Every observation is admitted by the existing Bridge/Actuator;
this module introduces no cache, resource ledger, or scheduler of its own.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import context_compiler as X
import incremental_journal as J
import incremental_runtime as R
import journal_inference as I
import journal_policy as P
import pareto_policy as E
import selective_policy as S
from reactive_execution import Refused
from reactive_examples import commit_edit

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
METHODS = ("greedy", "sample", "prlm_zero", "prlm_axes")
INTERPRETATION = {"canonicalizer": {"name": "retained-benchmark-answer", "version": "1"},
                  "verifier": {"name": "generation-only-no-gold", "version": "1"}}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def token_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def axis_features(prefix, vocabulary, window=64):
    """Original named rep/no-loop features generalized to any vocabulary."""
    values = np.zeros((vocabulary, 2), dtype=np.int64)
    for token, count in Counter(prefix[-window:]).items():
        values[token, 0] = -count
    if len(prefix) >= 3:
        a, b = prefix[-2:]
        for i in range(len(prefix) - 2):
            if prefix[i] == a and prefix[i + 1] == b:
                values[prefix[i + 2], 1] = -1
    return values


def reference_selection(base, features, weights):
    """Independent vectorized full-vocabulary oracle; never invokes Idol."""
    scores = base.copy()
    for axis, weight in enumerate(weights):
        scores += features[:, axis] * weight
    token = int(np.argmax(scores))
    score = int(scores[token])
    scores[token] = np.iinfo(np.int64).min
    other = int(np.argmax(scores))
    runner = int(scores[other])
    return {"token": token, "score": score, "runner_up_token": other,
            "runner_up_score": runner, "margin": score - runner,
            "unique": score > runner, "visited": len(base)}


class Model:
    """Pinned HF model with batch decoding and a real compiled Idol selector."""

    def __init__(self, model, tokenizer, metadata, selector, device="cuda"):
        import torch
        self.torch, self.m, self.tok = torch, model, tokenizer
        # Framework versions can be str subclasses (TorchVersion). The Journal
        # intentionally accepts only exact JSON types, so normalize once at the
        # model boundary before any metadata enters an admitted identity.
        self.inputs, self.selector, self.device = json.loads(canonical(metadata)), selector, device
        self.forward_calls = self.generated_tokens = 0
        self.eos = tuple(metadata.get("eos_ids", (151643, 151645)))

    @classmethod
    def load(cls, spec, selector):
        import torch
        import transformers
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError("fresh empirical run requires the declared CUDA hardware")
        path = Path(snapshot_download(spec["repo"], revision=spec["revision"], token=False,
                    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"]))
        hashes = {p.name: file_hash(p) for p in sorted(path.iterdir()) if p.is_file()}
        for name, expected in spec["weights_sha256"].items():
            if hashes.get(name) != expected:
                raise RuntimeError("pinned model weight mismatch: " + name)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True,
                    trust_remote_code=False, torch_dtype=torch.float32,
                    attn_implementation="sdpa").to("cuda").eval()
        metadata = {"repo": spec["repo"], "revision": spec["revision"], "dtype": "float32",
                    "files_sha256": hashes, "torch": str(torch.__version__),
                    "transformers": str(transformers.__version__), "device": torch.cuda.get_device_name(0),
                    "attention": "sdpa", "tf32": False, "eos_ids": [151643, 151645],
                    "adapter_sha256": SOURCE_SHA256, "native": selector.identity,
                    "max_context_tokens": int(model.config.max_position_embeddings)}
        return cls(model, tok, metadata, selector)

    def encode(self, text):
        return list(self.tok(text, add_special_tokens=False).input_ids)

    def decode(self, tokens):
        end = next((i for i, t in enumerate(tokens) if t in self.eos), len(tokens))
        return self.tok.decode(tokens[:end], skip_special_tokens=False)

    def generate(self, requests, output, *, deadline=None, constraints=None):
        """Execute already claimed requests; all batching is an explicit input.

        No gold labels enter this API. Actual CUDA calls, padded positions, and
        emitted tokens are separately counted. Reported per-row elapsed time is
        the whole batch wall time divided by its original number of rows.
        """
        if not requests:
            return []
        if any("gold" in r for r in requests):
            raise ValueError("generation requests must not contain gold labels")
        output, torch = Path(output), self.torch
        for d in ("traces", "audits"):
            (output / d).mkdir(parents=True, exist_ok=True)
        maximum = requests[0]["invocation"]["max_new"]
        if any(r["invocation"]["max_new"] != maximum for r in requests):
            raise ValueError("one batch requires one explicit output ceiling")
        if constraints is not None and len(constraints) != len(requests):
            raise ValueError("one explicit constraint or None is required per row")
        n, width = len(requests), max(len(r["input_ids"]) for r in requests)
        if width + maximum > self.inputs["max_context_tokens"]:
            raise ValueError("prompt plus output reservation exceeds model context")
        ids = torch.full((n, width), self.eos[0], dtype=torch.long, device=self.device)
        mask = torch.zeros((n, width), dtype=torch.long, device=self.device)
        for i, request in enumerate(requests):
            p = request["input_ids"]
            if not p or p != self.encode(request["prompt"]):
                raise ValueError("exact prompt/tokenizer binding changed before inference")
            ids[i, width - len(p):] = torch.tensor(p, device=self.device)
            mask[i, width - len(p):] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        tokens, done, reasons = [[] for _ in requests], [False] * n, [None] * n
        rng = [np.random.default_rng(r["invocation"]["seed"]) if r["method"] == "sample" else None for r in requests]
        native_seconds, reference_seconds = [0.0] * n, [0.0] * n
        traces, audits, native = [None] * n, [[] for _ in requests], [None] * n
        for i, request in enumerate(requests):
            if request["method"].startswith("prlm_"):
                rel = "traces/" + hashlib.sha256(request["run_id"].encode()).hexdigest() + ".jsonl"
                traces[i] = (output / rel).open("x")
                native[i] = {"steps": 0, "mismatches": 0, "audit_steps": [], "trace_path": rel}
        started, batch_forwards, padded_positions = time.perf_counter(), 0, 0
        try:
            with torch.inference_mode():
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("experiment deadline before model dispatch")
                o = self.m(input_ids=ids, attention_mask=mask, position_ids=pos,
                           use_cache=True, logits_to_keep=1)
                past, logits, last = o.past_key_values, o.logits[:, -1], pos[:, -1]
                self.forward_calls += 1; batch_forwards += 1; padded_positions += n * width
                while True:
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("experiment deadline during generation")
                    rows = logits.float().cpu().numpy().astype(np.float64)
                    for i, request in enumerate(requests):
                        if done[i]:
                            continue
                        row, invocation = rows[i], request["invocation"]
                        if not np.isfinite(row).all():
                            raise RuntimeError("nonfinite model logits")
                        if request["method"] == "greedy":
                            token = int(np.argmax(row))
                        elif request["method"] == "sample":
                            p = np.exp((row - row.max()) / invocation["temperature"])
                            p /= p.sum()
                            token = int(rng[i].choice(len(row), p=p))
                        else:
                            constraint = None if constraints is None else constraints[i]
                            q = np.rint(row * invocation["scale"])
                            if np.abs(q).max() >= 2 ** 31:
                                raise RuntimeError("quantized logits exceed retained i32 format")
                            allowed = None
                            if constraint is not None:
                                allowed = constraint.allowed(self.decode(tokens[i]))
                                if not allowed:
                                    raise RuntimeError("guided JSON constraint admits no token")
                                keep = np.zeros(q.shape, dtype=bool)
                                keep[np.fromiter(allowed, dtype=np.int64, count=len(allowed))] = True
                                # Masking happens inside this one call, before both the
                                # compiled selector and its full-vocabulary oracle.
                                q = np.where(keep, q, np.int64(-2147483647))
                            base = q.astype(np.int64)
                            prefix = request["input_ids"] + tokens[i]
                            features = axis_features(prefix, len(base), invocation["repetition_window"])
                            weights = np.asarray(invocation["weights"], dtype=np.int64)
                            t = time.perf_counter()
                            selected = self.selector.select(base, features, weights)
                            native_seconds[i] += time.perf_counter() - t
                            t = time.perf_counter()
                            expected = reference_selection(base, features, weights)
                            reference_seconds[i] += time.perf_counter() - t
                            step = len(tokens[i])
                            raw = base.astype("<i4").tobytes()
                            trace = {"step": step, "prefix_sha256": token_hash(prefix),
                                     "base_sha256": hashlib.sha256(raw).hexdigest(),
                                     "weights": invocation["weights"], "selection": selected,
                                     "oracle_equal": selected == expected}
                            if constraint is not None:
                                trace["constraint_sha256"] = constraint.digest
                                trace["allowed_tokens"] = len(allowed)
                                native[i]["constraint"] = {
                                    "id": constraint.describe()["id"],
                                    "schema_sha256": constraint.schema_sha256,
                                    "digest": constraint.digest,
                                    "masked_steps": native[i].get("constraint", {}).get("masked_steps", 0) + 1}
                            if step in request.get("audit_steps", []):
                                rel = "audits/" + hashlib.sha256(request["run_id"].encode()).hexdigest() + f"-{step:04d}.i32.gz"
                                (output / rel).write_bytes(gzip.compress(raw, mtime=0))
                                trace["raw_base_path"] = rel
                                audits[i].append(step)
                            traces[i].write(canonical(trace) + "\n")
                            native[i]["steps"] += 1
                            if selected != expected:
                                native[i]["mismatches"] += 1
                                traces[i].flush()
                                raise RuntimeError("native Idol selection disagrees with full-vocabulary oracle")
                            token = selected["token"]
                        tokens[i].append(token)
                        self.generated_tokens += 1
                        text = self.decode(tokens[i])
                        if token in self.eos:
                            reasons[i] = "eos"
                        elif any(stop in text for stop in invocation["stops"]):
                            reasons[i] = "stop"
                        elif len(tokens[i]) >= maximum:
                            reasons[i] = "max_new"
                        done[i] = reasons[i] is not None
                    if all(done):
                        break
                    nxt = torch.tensor([t[-1] for t in tokens], device=self.device)[:, None]
                    mask = torch.cat((mask, torch.ones((n, 1), dtype=mask.dtype, device=self.device)), 1)
                    last += 1
                    o = self.m(input_ids=nxt, attention_mask=mask, position_ids=last[:, None],
                               past_key_values=past, use_cache=True, logits_to_keep=1)
                    past, logits = o.past_key_values, o.logits[:, -1]
                    self.forward_calls += 1; batch_forwards += 1; padded_positions += n
        finally:
            for stream in traces:
                if stream is not None:
                    stream.close()
        elapsed = time.perf_counter() - started
        results = []
        for i, request in enumerate(requests):
            if native[i] is not None:
                native[i]["audit_steps"] = audits[i]
                native[i]["trace_sha256"] = file_hash(output / native[i]["trace_path"])
            results.append({"output_ids": tokens[i], "text": self.decode(tokens[i]), "stop_reason": reasons[i],
                "native": native[i], "metrics": {"generation_seconds": elapsed / n,
                "batch_wall_seconds": elapsed, "batch_size": n, "batch_model_forward_passes": batch_forwards,
                "batch_padded_token_positions": padded_positions, "model_forward_passes": len(tokens[i]),
                "native_seconds": native_seconds[i], "reference_seconds": reference_seconds[i]}})
        return results


def registry(models):
    reg = P.install(I.install(X.install(R.Registry())))
    def qualified(reader, params):
        evidence = reader.evidence(params["policy"])
        return (evidence is not None and evidence["definition"] == params["expected_definition"]
                and evidence["value"].get("status") == "closed")
    reg.register("idol.empirical-policy-qualified", "1", qualified)
    tokenizers = {key: X.register_tokenizer(reg, model.inputs["repo"],
                  digest(model.inputs["files_sha256"]), model.encode) for key, model in models.items()}
    return reg, tokenizers


def research_domain():
    return {"schema": E.SCHEMA, "composition": "independent_sum", "metrics": ["errors", "tokens"],
            "context": {"scope": "authorized paired research, no predicted accuracy"},
            "groups": [{"id": "execution", "options": [{"id": "paired-research", "values": [0, 0], "payload": {}}]}]}


class Session:
    """One question, one dependency graph, context compiler, policy and ledger."""

    def __init__(self, path, question, models, prompt, maximum, *, domain=None, query=None, create=True):
        self.path, self.question, self.models = Path(path), question, models
        self.registry, self.tokenizers = registry(models)
        self.journal = J.Journal(self.path, self.registry)
        self.bridge = I.Bridge(self.journal, "live")
        self.policy = P.Controller(self.journal, "live")
        if not create:
            return
        facts = {"problem": question["problem"], "display": "compact", "allow": True,
                 "context-allowed": True, "interpretation": INTERPRETATION,
                 "domain": E.validate_domain(research_domain() if domain is None else domain),
                 "query": {"upper_bounds": [], "lexicographic_minimize": ["errors", "tokens"]} if query is None else query}
        runtime = R.Runtime(facts, {}, self.registry, scope="idol-hf:" + question["question_id"])
        for key, model in models.items():
            runtime.update({"model/" + key: model.inputs})
            compiler = X.Compiler(runtime, key)
            compiler.configure(X.layout_space({"task": [["prompt"]]}),
                {"prompt": X.item(prompt, {}, covers=["task"], guards=["context-allowed"],
                           bindings={"problem": X.value_digest(question["problem"])})},
                metrics={}, tokenizer=self.tokenizers[key], model=model.inputs,
                context_window=model.inputs["max_context_tokens"], output_reserve=maximum,
                required=["task"], frame={"prefix": "", "separator": "", "suffix": ""})
            compiler.packet(compiler.solve())
        self.journal.create("live", "genesis", runtime)
        self.bridge.actuator.configure("resources", {"generated_tokens": maximum * (len(models) * len(METHODS) + 24)})
        revision = self.policy.update("policy-initial", "route", domain_key="domain", query_key="query", guards=["allow"])
        expected_definition = self.journal.checkout("live").demand(self.policy.key("current", "route")).definition
        self.journal.commit("live", "policy-guard", expected_head=self.journal.head("live").event_id,
            definitions={"policy-qualified": R.Definition("idol.empirical-policy-qualified", "1",
                         {"policy": self.policy.key("current", "route"), "expected_definition": expected_definition})})
        self.initial_policy_sha256 = revision["sha256"]

    def reopen(self):
        return Session(self.path, self.question, self.models, None, None, create=False)

    def edit(self, event, updates):
        return self.journal.commit("live", event, expected_head=self.journal.head("live").event_id, updates=updates)

    def packet(self, model_key):
        runtime = self.journal.checkout("live")
        compiler = X.Compiler(runtime, model_key)
        packet = compiler.packet(compiler.solve())
        model = self.models[model_key]
        if packet["model"] != model.inputs or packet["input_ids"] != model.encode(packet["prompt"]):
            raise R.ContractError("compiled context does not match the actual model/tokenizer")
        return packet

    def configure(self, slot, model_key, invocation, batch_identity, *, suffix="initial"):
        packet = self.packet(model_key)
        config_key, batch_key = "decoder/" + slot, "batch/" + slot
        self.edit("config-values:" + slot + ":" + suffix, {config_key: invocation, batch_key: batch_identity})
        selection_key = X.Compiler(self.journal.checkout("live"), model_key).selection_key
        method = slot.split(":")[-1]
        if method not in METHODS:
            raise ValueError("known decoding method required")
        request = {"prompt": packet["prompt"], "input_ids": packet["input_ids"],
                   "invocation": invocation, "model_key": model_key, "method": method,
                   "batch_identity": batch_identity, "adapter_sha256": SOURCE_SHA256}
        spec = {"facts": {"context": selection_key, "model": "model/" + model_key,
                           "decoder": config_key, "batch": batch_key, "display": "display"},
                "nodes": {"answer": {"dependencies": ["context", "model", "decoder", "batch"],
                                      "descriptor": {"adapter_sha256": SOURCE_SHA256}}},
                "target": "answer", "action_id": slot, "worst_case_cost": invocation["max_new"],
                "cost_unit": "generated_tokens", "invocation": {"method": method, "request": request},
                "interpretation_key": "interpretation", "interpretation": INTERPRETATION,
                "guards": ["allow", "context-allowed", "policy-qualified"]}
        self.bridge.configure("configure:" + slot + ":" + suffix, slot, spec)
        return packet

    def prepare(self, slot, attempt, model_key):
        # Re-encode immediately before preparing/claiming. The shared Bridge then
        # checks the current derived context, policy, authority and reservation.
        packet = self.packet(model_key)
        runtime = self.journal.checkout("live")
        binding = runtime.demand(self.bridge.key("binding", slot)).value
        if binding["status"] != "allow":
            raise Refused("current request binding refuses dispatch")
        bound = binding["action"]["identity"]["invocation"]["request"]
        if (bound["prompt"] != packet["prompt"] or bound["input_ids"] != packet["input_ids"]
                or bound["invocation"] != runtime.demand("decoder/" + slot).value
                or bound["batch_identity"] != runtime.demand("batch/" + slot).value
                or runtime.demand("model/" + model_key).value != self.models[model_key].inputs
                or bound["model_key"] != model_key or bound["adapter_sha256"] != SOURCE_SHA256):
            raise Refused("driver request changed; explicitly configure the current invocation")
        prepared = self.bridge.prepare("prepare:" + attempt, attempt, slot)
        if prepared["action"] != binding["action"]:
            self.bridge.cancel("cancel-raced:" + attempt, attempt, reason="request changed during driver preflight")
            raise Refused("request changed during driver preflight")
        claim = self.bridge.claim("claim:" + attempt, attempt, worker="hf-idol-worker")
        if prepared["action"] != claim["action"]:
            raise R.ContractError("claimed request differs from prepared dependencies")
        return prepared, claim

    @staticmethod
    def validate_request(prepared, request):
        bound = prepared["action"]["identity"]["invocation"]["request"]
        fields = ("prompt", "input_ids", "invocation", "method")
        if any(request.get(k) != bound[k] for k in fields):
            raise R.ContractError("driver request differs from admitted invocation")
        for optional in ("model_key", "batch_identity"):
            if optional in request and request[optional] != bound[optional]:
                raise R.ContractError("driver request lineage differs from admitted invocation")
        return bound

    def settle(self, slot, attempt, prepared, claim, row):
        # Rejected metadata cannot erase the known physical work or qualify an
        # observation under another admitted prompt/decoder.
        mismatch = None
        try:
            admitted = self.journal.checkout("live").demand(self.bridge.key("attempt", attempt)).value
            if admitted is None or prepared["action"] != admitted["action"] or claim["action"] != admitted["action"]:
                raise R.ContractError("settlement claim differs from admitted request")
            self.validate_request(admitted, row)
        except (KeyError, TypeError, R.ContractError) as error:
            mismatch = str(error)
        if mismatch is not None:
            output_ids = row.get("output_ids")
            known = type(output_ids) is list and all(type(t) is int and t >= 0 for t in output_ids)
            observation = asdict(S.Observation("rejected:" + digest({"attempt": attempt, "row": row}),
                            None, None, len(output_ids), "error")) if known else None
            self.bridge.settle("settle:" + attempt, attempt, worker="hf-idol-worker", fence=claim["fence"],
                status="failed" if known else "uncertain", observation=observation,
                actual_cost=len(output_ids) if known else None)
            raise R.ContractError("observation request mismatch; consumed work retained: " + mismatch)
        answer_key = canonical(row["answer"]) if row["answer"] is not None else None
        observation = asdict(S.Observation("idol-hf:" + digest({"run_id": row["run_id"], "outputs": row["output_ids"]}),
                    answer_key, row["answer"], len(row["output_ids"]), row["status"]))
        observation["raw"] = {"run_id": row["run_id"], "output_sha256": token_hash(row["output_ids"]),
                              "prompt_sha256": token_hash(row["input_ids"]), "row_sha256": digest(row)}
        before = self.bridge.actuator.status()["resources"]
        result = self.bridge.settle("settle:" + attempt, attempt, worker="hf-idol-worker", fence=claim["fence"],
                    status="completed", observation=observation, actual_cost=len(row["output_ids"]))
        after = self.bridge.actuator.status()["resources"]
        if not result["admitted"] or not result["current_eligible"]:
            raise R.ContractError("completed fresh model observation was not admitted")
        return {"path": str(self.path), "branch": "live", "attempt": attempt,
                "action_key": prepared["action"]["action_key"], "fence": claim["fence"],
                "evidence_id": observation["evidence_id"], "settlement": result,
                "resources_before": before, "resources_after": after}

    def selective(self, slot, name):
        bound = self.journal.checkout("live").demand(self.bridge.key("binding", slot)).value["action"]["identity"]["worst_case_cost"]
        key = "vote/" + name
        self.edit("voting-policy:" + name, {key: asdict(S.Policy("idol-single-observation-v1", bound, max_actions=1, min_votes=1,
                                                               cost_unit="generated_tokens"))})
        view = self.bridge.selective("selective:" + name, name, policy_key=key, slots=[slot],
                                     guards=["allow", "policy-qualified"])
        result = self.journal.checkout("live").demand(view["node"]).value
        self.bridge.publish("publish:" + name, view["node"])
        return result
