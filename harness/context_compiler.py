"""Observer-aware finite context compilation on the shared Runtime and Controller.

Layouts are complete ordered selections. Exact token costs come from encoding the
whole rendered string, so tokenizer merges and framing are accounted for. The
existing finite Controller owns coverage, Pareto dominance and preference claims.
Each item's text, qualification, each layout render and each tokenization is a
separate tracked node. Preference, capacity and permission changes can reuse the
same text/token work. All callbacks and source admission remain trusted premises.

The administrative Controller certificate contains its complete source snapshot;
it is not a disclosure-safe payload. Only Compiler.packet / generation_item emits
the selected, currently eligible prompt or token IDs. Source bindings pin values
of admitted artifacts; they do not prove that a summary preserves their meaning.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import itertools
import math

import incremental_runtime as R
import incremental_policy as P

VERSION = "1"
TEXT_OP = "prlm.context.text"
QUALIFY_OP = "prlm.context.qualify"
RENDER_OP = "prlm.context.render"
EVALUATE_OP = "prlm.context.layout"
SELECT_OP = "prlm.context.selection"
SCHEMA = "prlm.context-packet.v1"


def require(value, message):
    if not value:
        raise R.ContractError(message)


def label(value):
    require(type(value) is str and 0 < len(value) <= 256, "nonempty identifier of at most 256 characters required")
    return value


def _part(value):
    return label(value).encode("utf-8").hex()


def value_digest(value):
    return hashlib.sha256(R.canonical(value).encode()).hexdigest()


def _names(values):
    require(type(values) is list and all(type(v) is str for v in values)
            and len(values) == len(set(values)), "unique identifier list required")
    for value in values:
        label(value)
    return list(values)


def _metrics(metrics):
    require(type(metrics) is dict and "tokens" not in metrics, "named metrics excluding reserved tokens required")
    for name, direction in metrics.items():
        label(name)
        require(direction in ("min", "max"), "metric direction must be min or max")
    return R.clone(metrics)


def item(text, metrics=None, *, covers=(), requires=(), excludes=(), guards=(), bindings=None, inherits=()):
    """Construct an admitted artifact. Bind summaries to their actual source values.

    guards are ordinary graph roots with exactly True, False or None. None or a
    missing root means unknown. inherits follows another item's qualifications,
    without requiring that item's text to be selected or adding its metrics.
    """
    return {"text": text, "metrics": {} if metrics is None else R.clone(metrics),
            "covers": list(covers), "requires": list(requires), "excludes": list(excludes),
            "guards": list(guards), "bindings": {} if bindings is None else R.clone(bindings),
            "inherits": list(inherits)}


def _item(value, metrics):
    fields = {"text", "metrics", "covers", "requires", "excludes", "guards", "bindings", "inherits"}
    require(type(value) is dict and set(value) == fields, "exact context item fields required")
    require(type(value["text"]) is str, "context item text must be a string")
    require(type(value["metrics"]) is dict and set(value["metrics"]) == set(metrics), "every item metric required")
    result = R.clone(value)
    result["metrics"] = {k: P.encoded(P.rational(v)) for k, v in value["metrics"].items()}
    for name in ("covers", "requires", "excludes", "guards", "inherits"):
        result[name] = _names(value[name])
    require(type(value["bindings"]) is dict, "source value bindings must be a mapping")
    for key, digest in value["bindings"].items():
        label(key)
        require(type(digest) is str and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest),
                "source bindings need canonical value SHA-256")
    return result


def _check_item_graph(items, metrics):
    result = {label(name): _item(record, metrics) for name, record in items.items()}
    for name, record in result.items():
        for field in ("inherits", "requires", "excludes"):
            require(set(record[field]) <= set(result), "item reference outside declared item domain")
        require(name not in record["excludes"], "item cannot exclude itself")
    active, done = set(), set()
    def visit(name):
        require(name not in active, "cyclic inherited qualifications")
        if name in done:
            return
        active.add(name)
        for ancestor in result[name]["inherits"]:
            visit(ancestor)
            # A stored summary pins its inherited source values at admission.
            # Refreshing a parent's content must not silently refresh its child.
            # Existing child bindings remain stricter obligations when a parent
            # later changes; an explicit new child admission can replace them.
            for source, expected in result[ancestor]["bindings"].items():
                result[name]["bindings"].setdefault(source, expected)
            for guard in result[ancestor]["guards"]:
                if guard not in result[name]["guards"]:
                    result[name]["guards"].append(guard)
        active.remove(name)
        done.add(name)
    for name in result:
        visit(name)
    return result


def layout_space(slots, *, order=None, max_layouts=None):
    """Expand declared slot alternatives into complete layouts, retaining omissions.

    Each slot option is a list of item IDs. An empty list omits that slot; full
    and summary variants are separate options. Slot order is explicit or sorted.
    No partial-layout dominance is assumed. The cap bounds enumeration, not the
    declared domain; omitted layouts remain unresolved in the Controller.
    """
    require(type(slots) is dict, "finite slot mapping required")
    for key, choices in slots.items():
        label(key)
        require(type(choices) is list and bool(choices), "each slot needs nonempty alternatives")
        for choice in choices:
            _names(choice)
        require(len({R.canonical(c) for c in choices}) == len(choices), "duplicate slot option")
    names = sorted(slots) if order is None else _names(order)
    require(set(names) == set(slots), "order must include every slot once")
    require(max_layouts is None or type(max_layouts) is int and max_layouts >= 0, "nonnegative layout cap required")
    total = math.prod(len(slots[k]) for k in names)
    count = total if max_layouts is None else min(total, max_layouts)
    rows = itertools.islice(itertools.product(*(slots[k] for k in names)), count)
    candidates = {"layout-" + str(i): {"items": [name for choice in row for name in choice]}
                  for i, row in enumerate(rows)}
    for candidate in candidates.values():
        _names(candidate["items"])
    return P.CandidateSpace(candidates, total, total - count)


def _frame(frame):
    require(type(frame) is dict and set(frame) == {"prefix", "separator", "suffix"}
            and all(type(v) is str for v in frame.values()), "exact string frame required")
    return R.clone(frame)


def _config(value):
    require(type(value) is dict and set(value) == {"metrics", "required", "context_window", "output_reserve", "model", "tokenizer"},
            "exact context configuration required")
    _metrics(value["metrics"])
    _names(value["required"])
    require(type(value["context_window"]) is int and value["context_window"] > 0
            and type(value["output_reserve"]) is int and value["output_reserve"] >= 0,
            "positive context window and nonnegative output reserve required")
    require(type(value["model"]) is dict and bool(value["model"]), "nonempty exact model identity required")
    token = value["tokenizer"]
    require(type(token) is dict and set(token) == {"op", "version", "identity"}, "tokenizer registration descriptor required")
    label(token["op"]); label(token["version"])
    require(type(token["identity"]) is dict and set(token["identity"]) == {"id", "version"}, "tokenizer identity required")
    label(token["identity"]["id"]); label(token["identity"]["version"])
    require(token["op"] == "prlm.context.tokenize/" + value_digest(token["identity"]["id"])
            and token["version"] == token["identity"]["version"], "tokenizer identity/operation mismatch")
    return R.clone(value)


def _text(reader, params):
    record = reader.get(params["item"])
    require(type(record) is dict and type(record.get("text")) is str, "context text artifact required")
    return record["text"]


def _qualify(reader, params):
    record = _item(reader.get(params["item"], observe="evidence"), params["metrics"])
    rejected, unknown = [], []
    for key in record["guards"]:
        present = reader.exists(key, observe="evidence")
        value = reader.get(key, observe="evidence") if present else None
        require(value is None or type(value) is bool, "context guard must be True, False or None")
        if value is False:
            rejected.append("guard-denied:" + key)
        elif value is None:
            unknown.append("guard-unknown:" + key)
    for key, expected in sorted(record["bindings"].items()):
        present = reader.exists(key, observe="evidence")
        value = reader.get(key, observe="evidence") if present else None
        if not present:
            unknown.append("source-missing:" + key)
        elif value_digest(value) != expected:
            unknown.append("source-changed:" + key)
    for name in record["inherits"]:
        parent = reader.get(params["qualify_prefix"] + _part(name), observe="evidence")
        require(type(parent) is dict and parent.get("status") in ("eligible", "ineligible", "unknown"),
                "inherited qualification result required")
        if parent["status"] == "ineligible":
            rejected.append("inherited-denial:" + name)
        elif parent["status"] == "unknown":
            unknown.append("inherited-unknown:" + name)
    return {"status": "ineligible" if rejected else "unknown" if unknown else "eligible",
            "reasons": rejected + unknown, **{k: record[k] for k in ("metrics", "covers", "requires", "excludes")}}


def _render(reader, params):
    layout = reader.get(params["candidate"])
    require(type(layout) is dict and set(layout) == {"items", "layout"}, "complete context layout required")
    ids = _names(layout["items"])
    frame = _frame(reader.get(params["frame"]))
    texts = [reader.get(params["text_prefix"] + _part(name)) for name in ids]
    require(all(type(t) is str for t in texts), "render requires text artifacts")
    reader.record_work("context_renders")
    return frame["prefix"] + frame["separator"].join(texts) + frame["suffix"]


def register_tokenizer(registry, tokenizer_id, version, encode):
    """Register exact whole-string encoding; the caller pins implementation meaning.

    A callable is trusted pure under this version, like every Runtime evaluator.
    LM dispatch adaptation independently compares the actual model's encoding.
    """
    identity = {"id": label(tokenizer_id), "version": label(version)}
    require(callable(encode), "pure string-to-token-ID callable required")
    descriptor = {"op": "prlm.context.tokenize/" + value_digest(tokenizer_id),
                  "version": version, "identity": identity}
    def evaluate(reader, params):
        require(type(params) is dict and set(params) == {"render", "tokenizer"}
                and params["tokenizer"] == descriptor, "tokenizer identity differs from registered encoder")
        text = reader.get(params["render"])
        require(type(text) is str, "tokenizer requires rendered string")
        ids = encode(text)
        require(type(ids) is list and all(type(t) is int and t >= 0 for t in ids), "encoder must return nonnegative integer token IDs")
        reader.record_work("context_tokenizations")
        reader.record_work("context_characters_encoded", len(text))
        return {"prompt": text, "input_ids": ids, "tokenizer": descriptor["identity"]}
    registry.register(descriptor["op"], version, evaluate)
    return R.clone(descriptor)


def _evaluate(reader, params):
    p = params["parameters"]
    layout = reader.get(params["candidate_key"])
    require(type(layout) is dict and set(layout) == {"items", "layout"}, "complete layout record required")
    ids = _names(layout["items"])
    config = _config(reader.get(p["config"]))
    rows = {name: reader.get(p["qualify_prefix"] + _part(name), observe="evidence") for name in ids}
    rejected, unknown, covers = [], [], set()
    totals = {name: Fraction(0) for name in config["metrics"]}
    for name, row in rows.items():
        require(type(row) is dict and set(row) == {"status", "reasons", "metrics", "covers", "requires", "excludes"}
                and row["status"] in ("eligible", "ineligible", "unknown"), "qualified context item required")
        if row["status"] == "ineligible":
            rejected.extend(name + ":" + reason for reason in row["reasons"])
        elif row["status"] == "unknown":
            unknown.extend(name + ":" + reason for reason in row["reasons"])
        covers.update(row["covers"])
        rejected.extend("requires:" + name + ":" + missing for missing in sorted(set(row["requires"]) - set(ids)))
        rejected.extend("excludes:" + name + ":" + present for present in sorted(set(row["excludes"]) & set(ids)))
        for metric in totals:
            totals[metric] += P.rational(row["metrics"][metric])
    rejected.extend("obligation-uncovered:" + k for k in sorted(set(config["required"]) - covers))
    metrics = {name: P.encoded(value) for name, value in totals.items()}
    if rejected or unknown:
        return {"status": "ineligible" if rejected else "unknown", "metrics": metrics, "reasons": rejected + unknown}
    encoded = reader.get(p["token_prefix"] + params["candidate_id"])
    require(type(encoded) is dict and set(encoded) == {"prompt", "input_ids", "tokenizer"}
            and type(encoded["prompt"]) is str and type(encoded["input_ids"]) is list
            and all(type(t) is int and t >= 0 for t in encoded["input_ids"])
            and encoded["tokenizer"] == config["tokenizer"]["identity"], "exact bound tokenization required")
    count = len(encoded["input_ids"])
    metrics["tokens"] = count
    if not count:
        rejected.append("empty-model-input")
    if count + config["output_reserve"] > config["context_window"]:
        rejected.append("context-capacity-exceeded")
    if rejected:
        return {"status": "ineligible", "metrics": metrics, "reasons": rejected}
    payload = {"schema": SCHEMA, "layout": layout["layout"], "items": ids, **encoded,
               "renderer": {"op": RENDER_OP, "version": VERSION,
                            "frame": _frame(reader.get(p["frame"]))},
               "model": config["model"], "context_window": config["context_window"],
               "output_reserve": config["output_reserve"], "covered_obligations": sorted(covers)}
    payload["request_sha256"] = value_digest(payload)
    return {"status": "eligible", "metrics": metrics, "reasons": [], "payload": payload}


def _select(reader, params):
    """Current all-candidate selection for downstream guards and observers."""
    require(type(params) is dict and set(params) == {"policy_namespace"}, "context policy namespace required")
    prefix = params["policy_namespace"] + "/"
    spec = P.Policy.from_record(reader.get(prefix + "spec", observe="evidence")).to_record()
    require(spec["evaluator_op"] == EVALUATE_OP and spec["evaluator_version"] == VERSION,
            "context selection uses a different evaluator")
    preference = P.preference_record(reader.get(prefix + "preference", observe="evidence"), spec["metrics"])
    bounds = P.bounds_record(reader.get(prefix + "bounds", observe="evidence"), spec["metrics"])
    rows = []
    for name in sorted(spec["candidates"]):
        outcome = P.outcome_record(reader.get(prefix + "evaluation/" + name, observe="evidence"), spec["metrics"])
        rows.append({"id": name, "result": P.filtered_outcome(outcome, bounds)})
    selection = P.select_qualified_rows(rows, spec["metrics"], preference)
    unresolved = [row["id"] for row in rows if row["result"]["status"] == "unknown"]
    complete = not unresolved and spec["unresolved_count"] == 0
    selected = selection["selected"]
    row = next((row for row in rows if row["id"] == selected), None)
    status = ("exact" if complete else "partial") if selected is not None else ("infeasible" if complete else "unknown")
    return {"status": status, **selection, "complete": complete, "unresolved_ids": unresolved,
            "unresolved_count": spec["unresolved_count"],
            "payload": row["result"].get("payload") if row is not None else None,
            "metrics": row["result"]["metrics"] if row is not None else None}


def install(registry):
    registry.register(TEXT_OP, VERSION, _text)
    registry.register(QUALIFY_OP, VERSION, _qualify)
    registry.register(RENDER_OP, VERSION, _render)
    registry.register(EVALUATE_OP, VERSION, _evaluate)
    registry.register(SELECT_OP, VERSION, _select)
    return registry


class Compiler:
    """Finite context view; all data and caches belong to Runtime / Controller."""
    def __init__(self, runtime, namespace="context"):
        self.runtime = runtime
        self.namespace = "context/" + _part(namespace)
        self.controller = P.Controller(runtime, self.namespace + "/policy")

    @property
    def config_key(self):
        return self.namespace + "/configuration"

    @property
    def selection_key(self):
        return self.namespace + "/selection"

    def item_key(self, name):
        return self.namespace + "/item/" + _part(name)

    def qualify_key(self, name):
        return self.namespace + "/qualified/" + _part(name)

    def token_key(self, layout):
        return self.namespace + "/tokens/" + _part(layout)

    def configure(self, space, items, *, metrics, tokenizer, model, context_window,
                  output_reserve, required=(), frame=None, preference=None):
        require(type(space) is P.CandidateSpace, "explicit CandidateSpace with accounted omissions required")
        checked = P.CandidateSpace(space.candidates, space.total_configurations, space.unresolved_count)
        metrics = _metrics(metrics)
        require(type(items) is dict, "explicit item mapping required")
        items = _check_item_graph(items, metrics)
        config = _config({"metrics": metrics, "tokenizer": tokenizer, "model": model,
                          "context_window": context_window, "output_reserve": output_reserve,
                          "required": list(required)})
        frame = _frame({"prefix": "", "separator": "\n", "suffix": ""} if frame is None else frame)
        layouts = {}
        for name, value in checked.candidates.items():
            label(name)
            require(type(value) is dict and set(value) == {"items"}, "layout needs exactly an ordered items list")
            ids = _names(value["items"])
            require(set(ids) <= set(items), "layout references an undeclared context item")
            layouts[_part(name)] = {"layout": name, "items": ids}
        # Stage the existing Controller and our graph in a fork, then admit one
        # transaction. Invalid definitions or fields never leave half a compiler.
        before = self.runtime.export()
        staged = self.runtime.fork()
        prefix = self.namespace + "/"
        staged.update(remove=tuple(k for k in before["facts"] if k.startswith(prefix)),
                      remove_definitions=tuple(k for k in before["definitions"] if k.startswith(prefix)))
        policy = P.Policy("context-selection", layouts, {**metrics, "tokens": "min"}, EVALUATE_OP, VERSION,
                          {"config": self.config_key, "frame": prefix + "frame",
                           "qualify_prefix": prefix + "qualified/", "token_prefix": prefix + "tokens/"},
                          checked.unresolved_count)
        P.Controller(staged, self.controller.namespace).configure(policy, preference=preference)
        updates = {self.config_key: config, prefix + "frame": frame,
                   prefix + "manifest": sorted(items)}
        definitions = {}
        definitions[self.selection_key] = R.Definition(SELECT_OP, VERSION,
            {"policy_namespace": self.controller.namespace})
        for name, record in items.items():
            updates[self.item_key(name)] = record
            definitions[prefix + "text/" + _part(name)] = R.Definition(TEXT_OP, VERSION, {"item": self.item_key(name)})
            definitions[self.qualify_key(name)] = R.Definition(QUALIFY_OP, VERSION,
                {"item": self.item_key(name), "metrics": metrics, "qualify_prefix": prefix + "qualified/"})
        for name in layouts:
            render = prefix + "render/" + name
            definitions[render] = R.Definition(RENDER_OP, VERSION,
                {"candidate": self.controller.candidate_key(name), "frame": prefix + "frame", "text_prefix": prefix + "text/"})
            definitions[prefix + "tokens/" + name] = R.Definition(tokenizer["op"], tokenizer["version"],
                {"render": render, "tokenizer": tokenizer})
        staged.update(updates=updates, definitions=definitions)
        after = staged.export()
        return self.runtime.update(
            updates={k: v for k, v in after["facts"].items() if k not in before["facts"] or R.canonical(v) != R.canonical(before["facts"][k])},
            definitions={k: R.Definition.from_record(v) for k, v in after["definitions"].items()
                         if k not in before["definitions"] or R.canonical(v) != R.canonical(before["definitions"][k])},
            remove=tuple(set(before["facts"]) - set(after["facts"])),
            remove_definitions=tuple(set(before["definitions"]) - set(after["definitions"])),
            expected_revision=before["revision"])

    def update_item(self, name, value):
        snapshot = self.runtime.export()
        config = _config(snapshot["facts"][self.config_key])
        names = snapshot["facts"][self.namespace + "/manifest"]
        require(name in names, "shape changes require configure")
        records = {key: snapshot["facts"][self.item_key(key)] for key in names}
        records[name] = value
        checked = _check_item_graph(records, config["metrics"])
        return self.runtime.update({self.item_key(name): checked[name]}, expected_revision=snapshot["revision"])

    def set_limits(self, *, context_window=None, output_reserve=None, required=None):
        receipt = self.runtime.demand(self.config_key)
        config = receipt.value
        if context_window is not None:
            config["context_window"] = context_window
        if output_reserve is not None:
            config["output_reserve"] = output_reserve
        if required is not None:
            config["required"] = list(required)
        return self.runtime.update({self.config_key: _config(config)}, expected_revision=receipt.revision)

    def reweight(self, preference):
        return self.controller.reweight(preference=preference)

    def solve(self, max_layouts=None):
        return self.controller.solve(max_candidates=max_layouts)

    def audit_cold(self, certificate):
        return self.controller.audit_cold(certificate)

    def packet(self, certificate):
        """Selected disclosure payload only. Administrative certificates are private."""
        self.controller.validate_current(certificate)
        selected = certificate["selected"]
        require(selected is not None, "no currently eligible context packet")
        row = next(row for row in certificate["rows"] if row["id"] == selected)
        payload = row["result"].get("payload")
        require(row["result"]["status"] == "eligible" and type(payload) is dict
                and payload.get("schema") == SCHEMA, "context selection has no admitted packet")
        return {**R.clone(payload), "selection_complete": certificate["complete"],
                "finite_domain_optimum_established": certificate["finite_domain_optimum_established"],
                "snapshot_sha256": certificate["snapshot_sha256"], "revision": certificate["revision"]}

    def generation_item(self, certificate, lm, *, mode="greedy", seed=None, max_new=None):
        """Return the exact gpu_gen.LM.generate item; never calls generate itself.

        Validate before and after actual-model encoding. No atomic remote effect
        is implied; a provider/Actuator integration still owns dispatch fencing.
        """
        packet = self.packet(certificate)
        require(mode in ("greedy", "sample"), "unsupported generation mode")
        require((mode == "greedy" and seed is None) or (mode == "sample" and type(seed) is int and seed >= 0),
                "greedy uses no seed; sampling requires a nonnegative integer seed")
        max_new = packet["output_reserve"] if max_new is None else max_new
        require(type(max_new) is int and 0 < max_new <= packet["output_reserve"], "generation limit exceeds output reservation")
        require(hasattr(lm, "inputs") and R.canonical(lm.inputs) == R.canonical(packet["model"]), "model identity changed")
        require(callable(getattr(lm, "encode", None)), "actual model encoder required")
        ids = lm.encode(packet["prompt"])
        require(type(ids) is list and all(type(t) is int and t >= 0 for t in ids)
                and ids == packet["input_ids"], "actual model tokenizer disagrees with admitted encoding")
        require(R.canonical(getattr(lm, "inputs", None)) == R.canonical(packet["model"]),
                "model identity changed during encoding")
        self.controller.validate_current(certificate)
        return (list(ids), mode, seed)
