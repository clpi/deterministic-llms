"""Live, source-scoped knowledge and durable subscriptions on the PRLM kernel.

Assertions, source cursors, coverage attestations, query interpretations and
subscriber deliveries are ordinary facts in incremental_runtime. Journal is the
only durable store. The source protocol admits contiguous, explicitly versioned
events; it does not authenticate the source or prove that its assertions or
coverage attestations describe the outside world.

Support and refutation are independent. A complete empty source population is
still epistemically ``neither`` unless a query explicitly chooses a closed-world
interpretation. Time is an admitted integer input, never an untracked wall clock.

Subscriptions are restricted to the knowledge projections defined here. Their
value and semantic-support faces do not read delivery metadata. Source changes,
projection deliveries and polling positions therefore fit in one Journal commit
without embedding a circular prospective Runtime receipt. ``current`` returns
the real receipt for a coherent bundle at the committed current cut.
"""
from __future__ import annotations

import hashlib

import incremental_journal as J
import incremental_runtime as R


SCHEMA = "prlm.live-knowledge.v1"
EVENT_SCHEMA = "prlm.knowledge-source-event.v1"
DELIVERY_SCHEMA = "prlm.knowledge-delivery.v1"
QUERY_OP = "prlm.knowledge-query"
BUNDLE_OP = "prlm.knowledge-bundle"
VERSION = "1"


class AdmissionError(ValueError):
    pass


class SequenceGap(AdmissionError):
    """A missing source event prevents this batch from becoming a complete cut."""


def _require(condition, message):
    if not condition:
        raise AdmissionError(message)


def _name(value):
    _require(type(value) is str and bool(value) and len(value) <= 512,
             "nonempty identifier of at most 512 characters required")
    return value


def _time(value):
    _require(type(value) is int and value >= 0, "nonnegative integer time required")
    return value


def _digest(value):
    return hashlib.sha256(R.canonical(value).encode()).hexdigest()


def _ns(value):
    _name(value)
    _require(len(value) <= 256, "namespace is too long")
    return value.rstrip("/") + "/"


def _key(namespace, kind, *parts):
    return _ns(namespace) + kind + "/" + "/".join(_digest(p) for p in parts)


def query_node(namespace, query_id):
    return _key(namespace, "view", _name(query_id))


def bundle_node(namespace, subscription_id):
    return _key(namespace, "bundle", _name(subscription_id))


def _source(source, epoch, event_id):
    return {"source": source, "epoch": epoch, "epochs": [epoch],
            "started_by": event_id}


def _event(record):
    value = R.clone(record)
    _require(type(value) is dict and set(value) ==
             {"event_id", "source", "epoch", "seq", "kind", "body"},
             "source event must have its exact six fields")
    for field in ("event_id", "source", "epoch"):
        _name(value[field])
    _require(type(value["seq"]) is int and value["seq"] > 0,
             "positive source sequence required")
    kind, body = value["kind"], value["body"]
    fields = {
        "assert": {"claim_id", "proposition", "polarity", "valid_from", "valid_until", "payload", "prior"},
        "retract": {"claim_id", "prior"},
        "watermark": {"scope", "through"},
        "restart": {"next_epoch"},
    }
    _require(type(kind) is str and kind in fields and type(body) is dict
             and set(body) == fields[kind], "unsupported source event body")
    if kind == "assert":
        _name(body["claim_id"])
        _require(body["polarity"] in ("support", "refute"),
                 "assertion polarity must be support or refute")
        _time(body["valid_from"])
        _require(body["valid_until"] is None or
                 (type(body["valid_until"]) is int and body["valid_until"] > body["valid_from"]),
                 "valid interval must be nonempty and half open")
        if body["prior"] is not None:
            _name(body["prior"])
    elif kind == "retract":
        _name(body["claim_id"]); _name(body["prior"])
    elif kind == "watermark":
        _time(body["through"])
    else:
        _name(body["next_epoch"])
        _require(body["next_epoch"] != value["epoch"], "restart must use a new epoch")
    return value


def assertion(event_id, source, epoch, seq, claim_id, proposition, *,
              polarity="support", valid_from=0, valid_until=None, payload=None, prior=None):
    return _event({"event_id": event_id, "source": source, "epoch": epoch, "seq": seq,
                   "kind": "assert", "body": {"claim_id": claim_id, "proposition": proposition,
                   "polarity": polarity, "valid_from": valid_from, "valid_until": valid_until,
                   "payload": payload, "prior": prior}})


def retraction(event_id, source, epoch, seq, claim_id, prior):
    return _event({"event_id": event_id, "source": source, "epoch": epoch, "seq": seq,
                   "kind": "retract", "body": {"claim_id": claim_id, "prior": prior}})


def watermark(event_id, source, epoch, seq, scope, through):
    return _event({"event_id": event_id, "source": source, "epoch": epoch, "seq": seq,
                   "kind": "watermark", "body": {"scope": scope, "through": through}})


def restart(event_id, source, epoch, seq, next_epoch):
    return _event({"event_id": event_id, "source": source, "epoch": epoch, "seq": seq,
                   "kind": "restart", "body": {"next_epoch": next_epoch}})


def _query_spec(query_id, proposition, sources, positive_quorum, negative_quorum,
                absence_as_negative):
    _name(query_id)
    sources = R.clone(sources)
    _require(type(sources) is list and bool(sources) and all(type(s) is str for s in sources)
             and len(sources) == len(set(sources)),
             "a nonempty list of distinct source identifiers is required")
    for source in sources:
        _name(source)
    for quorum in (positive_quorum, negative_quorum):
        _require(type(quorum) is int and 1 <= quorum <= len(sources),
                 "quorums count distinct selected sources and must fit that population")
    _require(type(absence_as_negative) is bool, "closed-world interpretation must be explicit Boolean")
    return {"query_id": query_id, "proposition": R.clone(proposition), "sources": sorted(sources),
            "positive_quorum": positive_quorum, "negative_quorum": negative_quorum,
            "absence_as_negative": absence_as_negative}


def _read_query(reader, params):
    namespace, query_id = params["namespace"], params["query_id"]
    spec = reader.get(_key(namespace, "query", query_id))
    _require(type(spec) is dict and set(spec) == {"query_id", "proposition", "sources",
             "positive_quorum", "negative_quorum", "absence_as_negative"}, "missing or malformed query")
    _require(spec["query_id"] == query_id and
             R.canonical(spec) == R.canonical(_query_spec(**spec)), "noncanonical or mismatched query")
    clock = _time(reader.get(_key(namespace, "clock")))
    source_states, coverage, invalidations = {}, {}, {}
    for source in spec["sources"]:
        config = reader.get(_key(namespace, "source", source))
        _require(type(config) is dict and config.get("source") == source,
                 "query population contains an undeclared source")
        source_states[source] = config
        invalidations[source] = reader.get(_key(namespace, "coverage-invalidation", source))
        cover = reader.get(_key(namespace, "coverage", source, spec["proposition"]))
        valid = (type(cover) is dict and cover.get("epoch") == config["epoch"]
                 and type(cover.get("through")) is int and cover["through"] >= clock)
        coverage[source] = {"complete": valid, "attestation": cover}
    supporting, refuting = [], []
    # A complete membership observation also catches insertion into an empty view.
    for source in spec["sources"]:
        prefix = _key(namespace, "claim", spec["proposition"], source) + "/"
        for claim in reader.scan(prefix).values():
            if (claim["epoch"] != source_states[source]["epoch"] or not claim["active"]
                    or claim["valid_from"] > clock
                    or (claim["valid_until"] is not None and clock >= claim["valid_until"])):
                continue
            target = supporting if claim["polarity"] == "support" else refuting
            target.append(claim)
    supporting.sort(key=lambda claim: (claim["source"], claim["claim_id"]))
    refuting.sort(key=lambda claim: (claim["source"], claim["claim_id"]))
    positives = len({claim["source"] for claim in supporting})
    negatives = len({claim["source"] for claim in refuting})
    complete = all(row["complete"] for row in coverage.values())
    absence = "refuted" if supporting or refuting else ("established" if complete else "unknown")
    closed_refutation = spec["absence_as_negative"] and complete and positives == 0
    positive, negative = positives >= spec["positive_quorum"], negatives >= spec["negative_quorum"] or closed_refutation
    truth = "both" if positive and negative else "true" if positive else "false" if negative else "neither"
    return {"value": {"proposition": spec["proposition"], "truth": truth,
                      "supporting_sources": positives, "refuting_sources": negatives,
                      "coverage": "complete" if complete else "incomplete", "absence": absence,
                      "closed_world_refutation": closed_refutation},
            "evidence": {"interpreter": {"op": QUERY_OP, "version": VERSION},
                         "interpretation": spec, "clock": clock, "support": supporting,
                         "refutation": refuting, "sources": source_states, "coverage": coverage,
                         "latest_coverage_invalidations": invalidations}}


def _read_bundle(reader, params):
    namespace, subscription_id = params["namespace"], params["subscription_id"]
    spec = reader.get(_key(namespace, "subscription", subscription_id))
    _require(type(spec) is dict and spec.get("subscription_id") == subscription_id,
             "missing subscription")
    return {query: reader.get(query_node(namespace, query)) for query in spec["queries"]}


def install(registry):
    """Install these pure interpreters before constructing Runtime or Journal."""
    registry.register(QUERY_OP, VERSION, _read_query)
    registry.register(BUNDLE_OP, VERSION, _read_bundle)
    return registry


class Knowledge:
    """Source admission and projections over one existing Journal branch."""
    def __init__(self, journal, branch, namespace="knowledge"):
        _require(type(journal) is J.Journal, "Journal required")
        self.journal, self.branch, self.namespace = journal, _name(branch), namespace
        _ns(namespace)

    @classmethod
    def bootstrap(cls, journal, branch, event_id, sources, *, clock=0,
                  namespace="knowledge", facts=None, definitions=None):
        _name(branch); _name(event_id); _time(clock); _ns(namespace)
        _require(type(sources) is dict, "source/initial-epoch mapping required")
        data = R.clone({} if facts is None else facts)
        _require(type(data) is dict and not any(key.startswith(_ns(namespace)) for key in data),
                 "initial application facts overlap the knowledge namespace")
        _require(definitions is None or (type(definitions) is dict and
                 not any(key.startswith(_ns(namespace)) for key in definitions)),
                 "initial application definitions overlap the knowledge namespace")
        data[_key(namespace, "schema")] = SCHEMA
        data[_key(namespace, "clock")] = clock
        data[_key(namespace, "delivery-sequence")] = 0
        for source, epoch in sources.items():
            _name(source); _name(epoch)
            data[_key(namespace, "source", source)] = _source(source, epoch, event_id)
            data[_key(namespace, "cursor", source)] = {"epoch": epoch, "seq": 0, "event_id": event_id}
        runtime = R.Runtime(data, {} if definitions is None else definitions,
                            journal.registry, scope=branch)
        journal.create(branch, event_id, runtime)
        return cls(journal, branch, namespace)

    def query_node(self, query_id):
        return query_node(self.namespace, query_id)

    def bundle_node(self, subscription_id):
        return bundle_node(self.namespace, subscription_id)

    def _read_cut(self):
        head = self.journal.head(self.branch)
        runtime = self.journal.checkout(self.branch)
        if head.state_id != runtime.snapshot_sha256:
            raise J.Conflict("branch advanced while acquiring a coherent admission cut")
        _require(runtime.export()["facts"].get(_key(self.namespace, "schema")) == SCHEMA,
                 "knowledge namespace is not initialized")
        return head, runtime

    def _transact(self, batch_id, request, expected_head, change):
        _name(batch_id)
        if expected_head is not None:
            J.label(expected_head)
        request = R.clone({"operation": request, "expected_head": expected_head,
                           "branch": self.branch, "namespace": self.namespace, "batch_id": batch_id})
        head, runtime = self._read_cut()
        facts = runtime.export()["facts"]
        request_key = _key(self.namespace, "request", self.branch, batch_id)
        previous = facts.get(request_key)
        if previous is not None:
            if R.canonical(previous["request"]) != R.canonical(request):
                raise J.Conflict("knowledge batch ID has different request bytes")
            return R.clone(previous["result"])
        if expected_head is not None and head.event_id != expected_head:
            raise J.Conflict("branch advanced before knowledge admission")
        working = R.clone(facts)
        definitions, remove_definitions = {}, []
        event_ids = change(working, definitions, remove_definitions, runtime.revision + 1)
        raw_updates = {key: value for key, value in working.items()
                       if key not in facts or R.canonical(value) != R.canonical(facts[key])}
        removals = sorted(set(facts) - set(working))
        stage = runtime.fork()
        stage.update(raw_updates, remove=removals, definitions=definitions,
                     remove_definitions=remove_definitions)
        deliveries = self._project(working, stage, head, batch_id, event_ids)
        journal_event = "knowledge:" + _digest([self.namespace, self.branch, batch_id])
        result = {"schema": SCHEMA, "batch_id": batch_id, "event_id": journal_event,
                  "branch": self.branch, "revision": runtime.revision + 1,
                  "admitted_source_events": event_ids, "delivery_sequences": deliveries,
                  "delivery_cursor": working[_key(self.namespace, "delivery-sequence")]}
        working[request_key] = {"request": request, "result": result}
        updates = {key: value for key, value in working.items()
                   if key not in facts or R.canonical(value) != R.canonical(facts[key])}
        committed = self.journal.commit(self.branch, journal_event, expected_head=head.event_id,
            updates=updates, remove=removals, definitions=definitions,
            remove_definitions=remove_definitions)
        if committed.revision != result["revision"]:
            raise J.IntegrityError("knowledge admission revision mismatch")
        return R.clone(result)

    def _project(self, working, stage, head, batch_id, event_ids):
        prefix = _ns(self.namespace) + "subscription/"
        deliveries = []
        sequence_key = _key(self.namespace, "delivery-sequence")
        sequence = working[sequence_key]
        for key in sorted(k for k in working if k.startswith(prefix)):
            spec = working[key]
            sub_id = spec["subscription_id"]
            for query in spec["queries"]:
                definition = stage.export()["definitions"].get(self.query_node(query))
                expected = R.Definition(QUERY_OP, VERSION,
                    {"namespace": self.namespace, "query_id": query}).to_record()
                _require(definition == expected, "subscriptions require intact knowledge query definitions")
            observed = stage.demand(self.bundle_node(sub_id)).value
            values = {query: row["value"] for query, row in observed.items()}
            support = {query: row["evidence"] for query, row in observed.items()}
            value_id, support_id = _digest(values), _digest(support)
            last_key = _key(self.namespace, "subscription-last", sub_id)
            previous = working.get(last_key)
            value_changed = previous is None or previous["value_identity"] != value_id
            support_changed = previous is None or previous["support_identity"] != support_id
            notify = value_changed or (spec["observe"] == "evidence" and support_changed)
            if notify:
                sequence += 1
                delivery = {"schema": DELIVERY_SCHEMA, "sequence": sequence,
                    "branch": self.branch, "namespace": self.namespace,
                    "subscription_id": sub_id, "batch_id": batch_id,
                    "source_base": {"event_id": head.event_id, "state_id": head.state_id,
                                    "revision": head.revision},
                    "source_revision": head.revision + 1, "source_events": event_ids,
                    "value_changed": value_changed, "support_changed": support_changed,
                    "value_identity": value_id, "support_identity": support_id,
                    "values": values, "evidence": support,
                    "binding": "semantic source witnesses; final-cut Runtime receipt is obtained with current()"}
                working[_key(self.namespace, "delivery", sequence)] = delivery
                deliveries.append(sequence)
            working[last_key] = {"value_identity": value_id, "support_identity": support_id,
                                 "last_delivery": sequence if notify else previous["last_delivery"]}
        working[sequence_key] = sequence
        return deliveries

    def declare_source(self, batch_id, source, epoch, *, expected_head=None):
        _name(source); _name(epoch)
        def change(facts, definitions, removals, revision):
            key = _key(self.namespace, "source", source)
            _require(key not in facts, "source already declared; restart uses the sequenced source protocol")
            facts[key] = _source(source, epoch, batch_id)
            facts[_key(self.namespace, "cursor", source)] = {"epoch": epoch, "seq": 0, "event_id": batch_id}
            return []
        return self._transact(batch_id, {"kind": "declare", "source": source, "epoch": epoch}, expected_head, change)

    def invalidate_coverage(self, batch_id, source, reason, *, expected_head=None):
        """Admit a local observation that withdraws a source's coverage promises.

        Rejecting an out-of-sequence source batch does not mutate the prior cut.
        A connector observing that gap or a disconnect can separately record its
        loss of completeness through this operation. The source sequence and
        its valid claims are retained. Fresh sequenced watermarks may reattest
        each proposition scope independently.
        """
        _name(source)
        _require(type(reason) is str and bool(reason) and len(reason) <= 4096,
                 "nonempty bounded coverage-invalidation reason required")
        def change(facts, definitions, removals, revision):
            source_key = _key(self.namespace, "source", source)
            _require(source_key in facts, "cannot invalidate an undeclared source")
            epoch = facts[source_key]["epoch"]
            event_id = "knowledge:" + _digest([self.namespace, self.branch, batch_id])
            facts[_key(self.namespace, "coverage-invalidation", source)] = {
                "source": source, "epoch": epoch, "reason": reason, "event_id": event_id,
                "batch_id": batch_id, "recorded_revision": revision,
                "recorded_clock": facts[_key(self.namespace, "clock")]}
            prefix = _key(self.namespace, "coverage", source) + "/"
            for key in list(facts):
                if key.startswith(prefix) and facts[key]["epoch"] == epoch:
                    facts[key] = {**facts[key], "through": None, "event_id": None,
                                  "invalidated_by": event_id, "invalidation_reason": reason,
                                  "local_invalidation": True, "recorded_revision": revision}
            return []
        return self._transact(batch_id, {"kind": "invalidate_coverage", "source": source,
                                        "reason": reason}, expected_head, change)

    def define_query(self, batch_id, query_id, proposition, sources, *, positive_quorum=1,
                     negative_quorum=1, absence_as_negative=False, expected_head=None):
        spec = _query_spec(query_id, proposition, sources, positive_quorum, negative_quorum,
                           absence_as_negative)
        def change(facts, definitions, removals, revision):
            _require(all(_key(self.namespace, "source", source) in facts for source in spec["sources"]),
                     "every query source must be explicitly declared")
            facts[_key(self.namespace, "query", query_id)] = spec
            definitions[self.query_node(query_id)] = R.Definition(QUERY_OP, VERSION,
                {"namespace": self.namespace, "query_id": query_id})
            return []
        return self._transact(batch_id, {"kind": "query", "spec": spec}, expected_head, change)

    def subscribe(self, batch_id, subscription_id, queries, *, observe="value", expected_head=None):
        _name(subscription_id)
        queries = R.clone(queries)
        _require(type(queries) is list and bool(queries) and all(type(q) is str for q in queries)
                 and len(queries) == len(set(queries)), "distinct nonempty query ID list required")
        for query in queries:
            _name(query)
        _require(observe in ("value", "evidence"), "subscription observation must be value or evidence")
        spec = {"subscription_id": subscription_id, "queries": sorted(queries), "observe": observe}
        def change(facts, definitions, removals, revision):
            _require(all(_key(self.namespace, "query", query) in facts for query in queries),
                     "subscription references an undefined query")
            key = _key(self.namespace, "subscription", subscription_id)
            _require(key not in facts, "subscription exists; unsubscribe before replacing its contract")
            facts[key] = spec
            definitions[self.bundle_node(subscription_id)] = R.Definition(BUNDLE_OP, VERSION,
                {"namespace": self.namespace, "subscription_id": subscription_id})
            return []
        return self._transact(batch_id, {"kind": "subscribe", "spec": spec}, expected_head, change)

    def unsubscribe(self, batch_id, subscription_id, *, expected_head=None):
        _name(subscription_id)
        def change(facts, definitions, removals, revision):
            key = _key(self.namespace, "subscription", subscription_id)
            _require(key in facts, "subscription is absent")
            del facts[key]
            facts.pop(_key(self.namespace, "subscription-last", subscription_id), None)
            removals.append(self.bundle_node(subscription_id))
            return []
        return self._transact(batch_id, {"kind": "unsubscribe", "subscription_id": subscription_id}, expected_head, change)

    def admit(self, batch_id, events, *, clock=None, expected_head=None):
        _require(type(events) is list, "a source-event list is required")
        events = [_event(event) for event in events]
        _require(len({event["event_id"] for event in events}) == len(events),
                 "event identifiers must be distinct within a batch")
        if clock is not None:
            _time(clock)
        def change(facts, definitions, removals, revision):
            clock_key = _key(self.namespace, "clock")
            if clock is not None:
                _require(clock >= facts[clock_key], "recorded clock cannot move backwards")
                facts[clock_key] = clock
            admitted = []
            for event in events:
                event_key = _key(self.namespace, "source-event", event["event_id"])
                old = facts.get(event_key)
                if old is not None:
                    if R.canonical(old["event"]) != R.canonical(event):
                        raise J.Conflict("source event ID has different bytes")
                    continue
                source, epoch = event["source"], event["epoch"]
                config_key, cursor_key = _key(self.namespace, "source", source), _key(self.namespace, "cursor", source)
                _require(config_key in facts, "source is undeclared")
                config, cursor = facts[config_key], facts[cursor_key]
                _require(epoch == config["epoch"] == cursor["epoch"], "event belongs to a stale or undeclared source epoch")
                if event["seq"] != cursor["seq"] + 1:
                    raise SequenceGap("source sequence must be exactly the next admitted position")
                self._apply_source(facts, event, config_key, cursor_key, batch_id, revision)
                facts[event_key] = {"schema": EVENT_SCHEMA, "event": event,
                    "recorded_batch": batch_id, "recorded_clock": facts[clock_key], "recorded_revision": revision}
                admitted.append(event["event_id"])
            return admitted
        return self._transact(batch_id, {"kind": "events", "events": events, "clock": clock}, expected_head, change)

    def _apply_source(self, facts, event, config_key, cursor_key, batch_id, revision):
        source, epoch, event_id = event["source"], event["epoch"], event["event_id"]
        kind, body = event["kind"], event["body"]
        facts[cursor_key] = {"epoch": epoch, "seq": event["seq"], "event_id": event_id}
        if kind == "restart":
            config = facts[config_key]
            _require(body["next_epoch"] not in config["epochs"], "source epochs cannot be reused")
            facts[config_key] = {**config, "epoch": body["next_epoch"],
                "epochs": config["epochs"] + [body["next_epoch"]], "started_by": event_id}
            facts[cursor_key] = {"epoch": body["next_epoch"], "seq": 0, "event_id": event_id}
            return
        if kind == "watermark":
            key = _key(self.namespace, "coverage", source, body["scope"])
            old = facts.get(key)
            _require(old is None or old["epoch"] != epoch or old["through"] is None
                     or body["through"] >= old["through"], "coverage watermark cannot retreat within an epoch")
            facts[key] = {"source": source, "epoch": epoch, "scope": body["scope"],
                          "through": body["through"], "event_id": event_id, "seq": event["seq"]}
            return
        claim_id = body["claim_id"]
        head_key = _key(self.namespace, "claim-head", source, claim_id)
        old = facts.get(head_key)
        current = old if old is not None and old["epoch"] == epoch else None
        expected_prior = current["event_id"] if current is not None else None
        _require(body["prior"] == expected_prior, "claim correction/retraction requires its current predecessor")
        if kind == "retract":
            _require(current is not None and current["active"], "cannot retract an absent or withdrawn claim")
            claim = {**current, "active": False, "event_id": event_id, "seq": event["seq"]}
        else:
            claim = {"source": source, "epoch": epoch, "claim_id": claim_id,
                "event_id": event_id, "seq": event["seq"], "proposition": body["proposition"],
                "polarity": body["polarity"], "valid_from": body["valid_from"],
                "valid_until": body["valid_until"], "payload": body["payload"], "active": True}
        claim.update({"recorded_batch": batch_id, "recorded_clock": facts[_key(self.namespace, "clock")],
                      "recorded_revision": revision})
        affected = [claim["proposition"]]
        if old is not None:
            old_key = _key(self.namespace, "claim", old["proposition"], source, claim_id)
            facts.pop(old_key, None)
            if R.canonical(old["proposition"]) != R.canonical(claim["proposition"]):
                affected.append(old["proposition"])
        facts[head_key] = claim
        facts[_key(self.namespace, "claim", claim["proposition"], source, claim_id)] = claim
        # A correction can be valid in the past. It reopens coverage; a later
        # attestation must explicitly re-establish completeness for that scope.
        for proposition in affected:
            facts[_key(self.namespace, "coverage", source, proposition)] = {
                "source": source, "epoch": epoch, "scope": proposition, "through": None,
                "event_id": None, "invalidated_by": event_id, "seq": event["seq"]}

    def current_query(self, query_id):
        return self.journal.evaluate(self.branch, self.query_node(query_id))

    def current(self, subscription_id):
        return self.journal.evaluate(self.branch, self.bundle_node(subscription_id))

    def poll(self, *, after=0, subscription_id=None, limit=None):
        _require(type(after) is int and after >= 0, "nonnegative delivery cursor required")
        if subscription_id is not None:
            _name(subscription_id)
        _require(limit is None or (type(limit) is int and limit > 0), "positive polling limit required")
        _, runtime = self._read_cut()
        prefix = _ns(self.namespace) + "delivery/"
        deliveries = [record for key, record in runtime.export()["facts"].items()
            if key.startswith(prefix) and record["sequence"] > after
            and (subscription_id is None or record["subscription_id"] == subscription_id)]
        deliveries.sort(key=lambda row: row["sequence"])
        return R.clone(deliveries if limit is None else deliveries[:limit])

    def acknowledge(self, batch_id, consumer, through, *, expected_head=None):
        _name(consumer)
        _require(type(through) is int and through >= 0, "nonnegative acknowledged cursor required")
        def change(facts, definitions, removals, revision):
            key = _key(self.namespace, "ack", consumer)
            _require(facts.get(key, 0) <= through <= facts[_key(self.namespace, "delivery-sequence")],
                     "acknowledgement must advance within the admitted delivery range")
            facts[key] = through
            return []
        return self._transact(batch_id, {"kind": "ack", "consumer": consumer, "through": through}, expected_head, change)

    def acknowledged(self, consumer):
        _name(consumer)
        _, runtime = self._read_cut()
        return runtime.export()["facts"].get(_key(self.namespace, "ack", consumer), 0)

    def audit_current(self, subscription_id):
        """Rebuild the same current bundle from empty computation caches."""
        _, runtime = self._read_cut()
        node = self.bundle_node(subscription_id)
        actual, cold = runtime.demand(node), runtime.cold(node)
        _require(R.canonical(actual.to_record()) == R.canonical(cold.to_record()),
                 "incremental subscription disagrees with cold execution")
        return cold
