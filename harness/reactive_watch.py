"""Level-triggered, durable publication of arbitrary shared Runtime projections.

Knowledge admission separately records every source transition it accepts.
This generic watcher reconciles subscriptions to a coherent *current* cut.
Concurrent updates may supersede intermediate cuts; refresh after a crash
converges to the latest cut. Publications do not mutate the context graph.
"""
import hashlib
import json

from incremental_runtime import ContractError, Definition, canonical, clone
from incremental_journal import Conflict


OP = "prlm.watch-bundle"
VERSION = "1"


def _label(value):
    if type(value) is not str or not value or len(value) > 1024:
        raise ContractError("nonempty identifier required")
    return value


def _bundle(reader, params):
    spec = reader.get(params["spec"])
    return {root: {"present": reader.exists(root, observe=spec["observe"]),
                   "value": reader.get(root, observe=spec["observe"])} for root in spec["roots"]}


def install(registry):
    registry.register(OP, VERSION, _bundle)
    return registry


class Watcher:
    def __init__(self, journal, branch, namespace="watch"):
        self.journal, self.branch, self.namespace = journal, _label(branch), _label(namespace)

    def _key(self, kind, name):
        return self._prefix(kind) + canonical(name)

    def _prefix(self, kind):
        return canonical(self.namespace) + "/" + kind + "/"

    def subscribe(self, event_id, name, roots, *, observe="value"):
        _label(event_id); _label(name)
        if type(roots) is not list or not roots:
            raise ContractError("nonempty list of unique root IDs required")
        roots = sorted(_label(root) for root in roots)
        if len(roots) != len(set(roots)):
            raise ContractError("duplicate subscription root")
        if observe not in ("value", "evidence"):
            raise ContractError("observer must be value or evidence")
        if any(root.startswith(canonical(self.namespace) + "/") for root in roots):
            raise ContractError("subscription root cannot be watcher configuration")
        spec = {"name": name, "roots": roots, "observe": observe}
        head = self.journal.head(self.branch)
        runtime = self.journal.checkout(self.branch)
        if runtime.snapshot_sha256 != head.state_id:
            raise Conflict("branch changed during subscription")
        facts = runtime.export()["facts"]
        request_key = self._key("request", event_id)
        if request_key in facts:
            if canonical(facts[request_key]) != canonical(spec):
                raise Conflict("subscription event has different bytes")
            return self._key("bundle", name)
        for root in roots:
            runtime.demand(root)
        key = self._key("subscription", name)
        self.journal.commit(self.branch, event_id, expected_head=head.event_id,
            updates={key: spec, request_key: spec},
            definitions={self._key("bundle", name): Definition(OP, VERSION, {"spec": key})})
        return self._key("bundle", name)

    def poll(self, name, *, after=0, limit=100):
        _label(name)
        if type(after) is not int or after < 0 or type(limit) is not int or limit < 1:
            raise ContractError("nonnegative cursor and positive limit required")
        records, cursor = [], after
        while len(records) < limit:
            page = self.journal.publications(self.branch, after=cursor, limit=100)
            if not page:
                break
            for item in page:
                cursor = item["sequence"]
                if item["publication"]["receipt"]["node_id"] == self._key("bundle", name):
                    records.append(item)
                    if len(records) == limit:
                        break
        return records

    def refresh(self):
        """Publish each changed root bundle at the cut actually checked by Journal.

        A racing writer produces Conflict rather than mixed-cut data. A caller can
        retry refresh; publication IDs are deterministic per subscription/cut.
        """
        runtime = self.journal.checkout(self.branch)
        specs = [value for key, value in runtime.export()["facts"].items()
                 if key.startswith(self._prefix("subscription"))]
        output = []
        for captured_spec in sorted(specs, key=lambda v: v["name"]):
            name = captured_spec["name"]
            head, receipt = self.journal.evaluate(self.branch, self._key("bundle", name))
            # The spec used to evaluate may have been replaced after the initial
            # subscription inventory. Pin its meaning to the receipt's trace.
            spec = None
            for dep in receipt.dependencies:
                if dep.key == self._key("subscription", name) and dep.kind == "read":
                    observed = json.loads(dep.observed_identity)
                    spec = observed["value"]
            if spec is None:
                raise ContractError("watch bundle lacks its subscription dependency")
            previous = self.journal.latest_publication(self.branch, self._key("bundle", name))
            if previous is not None:
                last = previous["publication"]["receipt"]
                same_value = canonical(last["value"]) == canonical(receipt.value)
                same_support = last["evidence_identity"] == receipt.evidence_identity
                if same_value and (spec["observe"] == "value" or same_support):
                    continue
            event_id = "watch-publication-" + hashlib.sha256(canonical({
                "branch": self.branch, "namespace": self.namespace,
                "subscription": name, "head": head.event_id}).encode()).hexdigest()
            self.journal.publish(self.branch, event_id, expected_head=head.event_id, receipt=receipt)
            output.append(self.journal.publication(event_id))
        return clone(output)
