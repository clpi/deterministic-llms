"""Two durable executable-answer workloads and honest cache/program controls.

Providers below are deterministic fixtures, not neural models. Every program,
request, cost and source update is explicit. Callback avoidance is measured;
model accuracy, token savings and neural inference latency are not measured.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import statistics
import tempfile
from time import perf_counter

import executable_work as W
from incremental_journal import Journal
import incremental_runtime as R
from reactive_execution import Refused
from selective_policy import Observation


SCHEMA = "prlm.executable-work.examples.v1"
COST_UNIT = "fixture_proposal_units"
ACTUAL_COST = 3
MAX_COST = 5


def _fraction(value):
    """Independent scalar decoder: do not import the proposed interpreter."""
    if type(value) is int:
        return Fraction(value)
    if (type(value) is list and len(value) == 2 and type(value[0]) is int
            and type(value[1]) is int and value[1] > 0):
        return Fraction(value[0], value[1])
    raise ValueError("example oracle requires an exact integer or rational pair")


def _encoded(value):
    value = Fraction(value)
    return value.numerator if value.denominator == 1 else [value.numerator, value.denominator]


def procurement_reference(values, parameters):
    v = {key: _fraction(value) for key, value in values.items()}
    subtotal = v["quantity"] * v["price"]
    total = (subtotal + v["shipping"]) * (1 + v["tax_rate"])
    total += _fraction(parameters["handling_fee"])
    return {"subtotal": _encoded(subtotal), "total": _encoded(total),
            "headroom": _encoded(v["budget"] - total),
            "approved": int(total <= v["budget"])}


def scheduling_reference(values, parameters):
    v = {key: _fraction(value) for key, value in values.items()}
    first_finish = v["start"] + v["duration_a"]
    second_start = max(first_finish + _fraction(parameters["handoff"]), v["release_b"])
    finish = second_start + v["duration_b"]
    return {"first_finish": _encoded(first_finish), "second_start": _encoded(second_start),
            "finish": _encoded(finish), "slack": _encoded(v["deadline"] - finish),
            "on_time": int(finish <= v["deadline"])}


REFERENCES = {"procurement": procurement_reference, "scheduling": scheduling_reference}


def _checker(reference):
    def check(reader, inputs, metrics, parameters):
        # These are fresh tracked observations, independent of the proposed AST.
        values = {local: reader.get(actual) for local, actual in inputs.items()}
        try:
            expected = reference(values, parameters)
        except (ValueError, TypeError, KeyError):
            return {"accepted": False, "reason": "reference-input-unavailable"}
        accepted = R.canonical(metrics) == R.canonical(expected)
        return {"accepted": accepted, "reason": "independent-fraction-oracle" if accepted
                else "outputs-disagree-with-independent-fraction-oracle"}
    return check


def registry():
    result = W.install(R.Registry())
    for task, reference in REFERENCES.items():
        W.register_checker(result, "example." + task + "-checker", "1", _checker(reference))
    return result


def procurement_program(handling_fee=3):
    read = lambda name: ["read", name]
    subtotal = ["mul", read("quantity"), read("price")]
    total = ["add", ["mul", ["add", subtotal, read("shipping")],
                            ["add", ["lit", 1], read("tax_rate")]], ["lit", handling_fee]]
    return {"metrics": {"subtotal": subtotal, "total": total,
                        "headroom": ["sub", read("budget"), total],
                        "approved": ["if", ["le", total, read("budget")], ["lit", 1], ["lit", 0]]},
            "constraints": []}


def scheduling_program(handoff=2):
    read = lambda name: ["read", name]
    first_finish = ["add", read("start"), read("duration_a")]
    second_start = ["max", ["add", first_finish, ["lit", handoff]], read("release_b")]
    finish = ["add", second_start, read("duration_b")]
    return {"metrics": {"first_finish": first_finish, "second_start": second_start,
                        "finish": finish, "slack": ["sub", read("deadline"), finish],
                        "on_time": ["if", ["le", finish, read("deadline")], ["lit", 1], ["lit", 0]]},
            "constraints": []}


def task_contract(task, *, parameter=None):
    if task == "procurement":
        inputs = ["quantity", "price", "shipping", "tax_rate", "budget"]
        outputs = ["subtotal", "total", "headroom", "approved"]
        params = {"handling_fee": 3 if parameter is None else parameter}
        intent = ("Maintain procurement outputs for changing exact-rational inputs. "
                  "subtotal = quantity * price; "
                  "total = (subtotal + shipping) * (1 + tax_rate) + "
                  + R.canonical(params["handling_fee"]) + "; "
                  "headroom = budget - total; approved = 1 if total <= budget, otherwise 0. "
                  "tax_rate is a fraction, not a percentage. All four outputs are numeric. "
                  "Return a parametric expression program that reads the inputs rather than embedding their current values.")
    elif task == "scheduling":
        inputs = ["start", "duration_a", "duration_b", "release_b", "deadline"]
        outputs = ["first_finish", "second_start", "finish", "slack", "on_time"]
        params = {"handoff": 2 if parameter is None else parameter}
        intent = ("Maintain sequential task timings for changing exact-rational inputs. "
                  "first_finish = start + duration_a; "
                  "second_start = max(first_finish + " + R.canonical(params["handoff"])
                  + ", release_b); finish = second_start + duration_b; "
                  "slack = deadline - finish; on_time = 1 if finish <= deadline, otherwise 0. "
                  "All five outputs are numeric in the same time units. "
                  "Return a parametric expression program that reads the inputs rather than embedding their current values.")
    else:
        raise ValueError("unknown example task")
    return {"intent": intent, "inputs": {local: task + "/" + local for local in inputs},
            "outputs": outputs, "checker": {"op": "example." + task + "-checker",
                                              "version": "1", "params": params},
            "guards": ["permission/" + task]}


def initial_values(task):
    if task == "procurement":
        return {"quantity": 1, "price": [37, 7], "shipping": [11, 3],
                "tax_rate": [9, 100], "budget": 300}
    if task == "scheduling":
        return {"start": 0, "duration_a": [23, 3], "duration_b": [19, 4],
                "release_b": 6, "deadline": 70}
    raise ValueError("unknown example task")


def update_values(task, step):
    if task == "procurement":
        result = {"quantity": step + 1}
        if step % 16 == 0:
            result.update(price=[37 + step, 7], budget=300 + step * 11)
        return result
    if task == "scheduling":
        result = {"start": [step, 7]}
        if step % 16 == 0:
            result.update(release_b=[step * 5, 11], duration_a=[step % 19 + 1, 3])
        return result
    raise ValueError("unknown example task")


class FixtureProgramProvider:
    """Explicitly authored program fixture; no inference is hidden here."""
    max_cost = MAX_COST
    cost_unit = COST_UNIT

    def __init__(self, task, program):
        self.identity = {"kind": "deterministic-fixture", "name": task + "-program", "version": "1"}
        self.program = deepcopy(program)
        self.requests = []

    @property
    def calls(self):
        return len(self.requests)

    def propose(self, request):
        self.requests.append(deepcopy(request))
        answer = R.canonical(self.program)
        identity = hashlib.sha256(answer.encode()).hexdigest()
        return Observation(evidence_id=self.identity["name"] + ":" + str(self.calls),
                           answer_key=identity, answer=answer, consumed_cost=ACTUAL_COST)


class ExactRequestCache:
    """A full-request cache with a counted deterministic answer callback.

    It performs actual lookups and calls, but those calls are fixture computation,
    not measured model calls. Keys contain no artificial timestamps/nonces.
    """
    def __init__(self):
        self.cache = {}
        self.calls = 0
        self.hits = 0

    def answer(self, task, contract, values):
        request = {"task": task, "contract": contract, "inputs": values}
        key = R.canonical(request)
        if key in self.cache:
            self.hits += 1
        else:
            self.calls += 1
            self.cache[key] = REFERENCES[task](values, contract["checker"]["params"])
        return deepcopy(self.cache[key])


def _commit(journal, event_id, *, updates=None, remove=()):
    return journal.commit("live", event_id, expected_head=journal.head("live").event_id,
                          updates={} if updates is None else updates, remove=remove)


def _assert_current(journal, work, task, expected):
    receipt = work.current(task)
    if receipt.value["status"] != "ready" or receipt.value["answer"] != expected:
        raise AssertionError("checked " + task + " answer disagrees with independent oracle")
    runtime = journal.checkout("live")
    if R.canonical(receipt.to_record()) != R.canonical(runtime.cold(work.node_id(task)).to_record()):
        raise AssertionError("current " + task + " receipt differs from cold evaluation")
    return receipt


def _timing(samples):
    values = sorted(samples)
    return {"count": len(values), "total_seconds": sum(values),
            "p50_seconds": statistics.median(values) if values else 0,
            "p95_seconds": values[min(len(values) - 1, (95 * len(values) + 99) // 100 - 1)] if values else 0}


def run_examples(updates=128):
    if type(updates) is not int or not 1 <= updates <= 1024:
        raise ValueError("updates must be an integer in [1, 1024]")
    tasks = tuple(REFERENCES)
    contracts = {task: task_contract(task) for task in tasks}
    values = {task: initial_values(task) for task in tasks}
    providers = {"procurement": FixtureProgramProvider("procurement", procurement_program()),
                 "scheduling": FixtureProgramProvider("scheduling", scheduling_program())}
    cache = ExactRequestCache()
    cache_times, conventional_times, prlm_update_times = [], [], []
    answer_digests, requests_seen = [], {task: set() for task in tasks}
    conventional_executions = 0
    start = perf_counter()
    with tempfile.TemporaryDirectory(prefix="prlm-executable-work-") as directory:
        path = Path(directory) / "work.sqlite"
        reg = registry()
        facts = {actual: values[task][local] for task in tasks
                 for local, actual in contracts[task]["inputs"].items()}
        facts.update({"permission/" + task: True for task in tasks})
        facts["display/theme"] = "light"
        journal = Journal(path, reg)
        journal.create("live", "genesis", R.Runtime(facts, {}, reg, scope="executable-work-example"))
        work = W.Work(journal, "live")
        work.bridge.actuator.configure("resource-capacity", {COST_UNIT: 100})
        for task in tasks:
            work.configure("configure-" + task, task, contracts[task])
            first = work.answer(task, provider=providers[task])
            if first.value["status"] != "ready":
                raise AssertionError("fixture proposal was not admitted: " + R.canonical(first.value))
            expected = REFERENCES[task](values[task], contracts[task]["checker"]["params"])
            _assert_current(journal, work, task, expected)
        initial_seconds = perf_counter() - start
        initial_cost = work.bridge.actuator.status()["resources"][COST_UNIT]["spent"]

        def compare(task):
            nonlocal conventional_executions
            before = perf_counter()
            direct = REFERENCES[task](values[task], contracts[task]["checker"]["params"])
            conventional_times.append(perf_counter() - before)
            conventional_executions += 1
            before = perf_counter()
            cached = cache.answer(task, contracts[task], values[task])
            cache_times.append(perf_counter() - before)
            if direct != cached:
                raise AssertionError("request-cache control changed answer meaning")
            requests_seen[task].add(R.canonical(values[task]))
            return direct

        for task in tasks:
            compare(task)
        for step in range(1, updates + 1):
            changed = {}
            for task in tasks:
                patch = update_values(task, step)
                values[task].update(patch)
                changed.update({contracts[task]["inputs"][local]: value for local, value in patch.items()})
            before = perf_counter()
            _commit(journal, "source-update-" + str(step), updates=changed)
            for task in tasks:
                expected = REFERENCES[task](values[task], contracts[task]["checker"]["params"])
                receipt = _assert_current(journal, work, task, expected)
                answer_digests.append(hashlib.sha256(R.canonical(receipt.value["answer"]).encode()).hexdigest())
            prlm_update_times.append(perf_counter() - before)
            for task in tasks:
                compare(task)

        main_calls = sum(provider.calls for provider in providers.values())
        main_cost = work.bridge.actuator.status()["resources"][COST_UNIT]["spent"]
        main_cache_calls = cache.calls
        if main_calls != len(tasks) or main_cost != ACTUAL_COST * len(tasks):
            raise AssertionError("new inputs unexpectedly requested a new parametric program")
        if any(len(requests_seen[task]) != updates + 1 for task in tasks):
            raise AssertionError("workload contains a repeated input instead of a novel request")
        if main_cache_calls != len(tasks) * (updates + 1):
            raise AssertionError("exact-request cache did not execute every distinct request")

        # An actual exact-repeat control prevents treating caching as disabled.
        for task in tasks:
            expected = cache.answer(task, contracts[task], values[task])
            _assert_current(journal, work, task, expected)
        if cache.calls != main_cache_calls or cache.hits != len(tasks):
            raise AssertionError("exact-request cache failed its unchanged-request control")
        main_cache_hits = cache.hits
        main_conventional_executions = conventional_executions

        lifecycle_start = perf_counter()
        lifecycle = {}
        receipt = work.current("procurement")
        _commit(journal, "unrelated-edit", updates={"display/theme": "dark"})
        lifecycle["unrelated_evidence_unchanged"] = receipt.evidence_identity == work.current("procurement").evidence_identity
        if not lifecycle["unrelated_evidence_unchanged"]:
            raise AssertionError("unrelated fact edit changed procurement support")
        compare("procurement")

        _commit(journal, "remove-price", remove=[contracts["procurement"]["inputs"]["price"]])
        removed = work.answer("procurement", provider=providers["procurement"])
        lifecycle["removed_source_status"] = removed.value["status"]
        if removed.value["status"] != "unknown":
            raise AssertionError("missing active source did not remain unknown")
        _commit(journal, "restore-price", updates={"procurement/price": values["procurement"]["price"]})
        _assert_current(journal, work, "procurement", procurement_reference(values["procurement"], {"handling_fee": 3}))
        compare("procurement")
        lifecycle["restored_source_ready"] = True

        _commit(journal, "revoke-permission", updates={"permission/procurement": False})
        denied = work.answer("procurement", provider=providers["procurement"])
        lifecycle["revoked_authority_status"] = denied.value["status"]
        refused = False
        try:
            work.publish("forbidden-publication", "procurement")
        except Refused:
            refused = True
        lifecycle["revoked_publication_refused"] = refused
        if denied.value["status"] != "blocked" or not refused:
            raise AssertionError("revoked authority did not block publication")
        _commit(journal, "missing-permission", remove=["permission/procurement"])
        lifecycle["missing_authority_status"] = work.answer("procurement", provider=providers["procurement"]).value["status"]
        if lifecycle["missing_authority_status"] != "unknown":
            raise AssertionError("missing authority did not remain unknown")
        _commit(journal, "restore-permission", updates={"permission/procurement": True})
        _assert_current(journal, work, "procurement", procurement_reference(values["procurement"], {"handling_fee": 3}))
        compare("procurement")
        lifecycle["revocation_and_source_recovery_new_calls"] = sum(p.calls for p in providers.values()) - main_calls
        if lifecycle["revocation_and_source_recovery_new_calls"]:
            raise AssertionError("authority/source recovery unexpectedly called a provider")

        contracts["procurement"] = task_contract("procurement", parameter=5)
        changed_contract = work.configure("revise-handling-policy", "procurement", contracts["procurement"])
        lifecycle["changed_contract_status"] = changed_contract.value["status"]
        if changed_contract.value["status"] != "needs_model":
            raise AssertionError("revised contract reused old program admission")
        providers["procurement"].program = procurement_program(handling_fee=5)
        revised = work.answer("procurement", provider=providers["procurement"])
        if revised.value["status"] != "ready":
            raise AssertionError("revised program was not admitted")
        _assert_current(journal, work, "procurement", procurement_reference(values["procurement"], {"handling_fee": 5}))
        compare("procurement")
        lifecycle["contract_revision_new_calls"] = sum(p.calls for p in providers.values()) - main_calls

        # Global input perturbation is a no-locality correctness control. It is
        # intentionally not labelled an incremental CPU speedup.
        global_patch = {}
        previous_answers = {task: work.current(task).value["answer"] for task in tasks}
        for task in tasks:
            for local, previous in values[task].items():
                replacement = _encoded(_fraction(previous) + Fraction(1001, 13))
                values[task][local] = replacement
                global_patch[contracts[task]["inputs"][local]] = replacement
        _commit(journal, "all-inputs-changed", updates=global_patch)
        final_answers = {}
        for task in tasks:
            expected = REFERENCES[task](values[task], contracts[task]["checker"]["params"])
            final_answers[task] = _assert_current(journal, work, task, expected).value["answer"]
            compare(task)
        lifecycle["all_input_change"] = {"changed_input_count": len(global_patch), "checked": True,
            "every_task_answer_changed": all(final_answers[t] != previous_answers[t] for t in tasks),
            "new_provider_calls": sum(p.calls for p in providers.values()) - main_calls - lifecycle["contract_revision_new_calls"],
            "claim": "correctness under global change; no local-repair speedup claim"}

        expected_before_restart = {task: work.current(task).to_record() for task in tasks}
        journal = Journal(path, registry())
        work = W.Work(journal, "live")
        for task in tasks:
            current = _assert_current(journal, work, task, final_answers[task])
            if current.to_record() != expected_before_restart[task]:
                raise AssertionError("restart changed the current receipt")
        # Compare every receipt before observation/publication extends either
        # corpus and therefore changes the shared Journal snapshot.
        for task in tasks:
            # Recovered observation must not require the provider to be present.
            if work.answer(task, max_proposals=0).value["answer"] != final_answers[task]:
                raise AssertionError("provider-free restart recovery changed output")
            compare(task)
            work.publish("publish-" + task, task)
        lifecycle["restart_receipts_equal"] = True
        lifecycle["published_current_answers"] = len(tasks)
        lifecycle["replay_equal"] = journal.replay("live").export() == journal.checkout("live").export()
        lifecycle["storage_verified"] = journal.audit_storage()["verified"]
        if not lifecycle["replay_equal"] or not lifecycle["storage_verified"]:
            raise AssertionError("journal replay or storage qualification failed")
        lifecycle_seconds = perf_counter() - lifecycle_start
        resources = work.bridge.actuator.status()["resources"][COST_UNIT]
        total_calls = sum(p.calls for p in providers.values())
        if resources["spent"] != total_calls * ACTUAL_COST or resources["held"] != 0:
            raise AssertionError("provider charges did not survive recovery exactly")
        journal_bytes = path.stat().st_size
        total_seconds = perf_counter() - start
        return {"schema": SCHEMA, "scope": "deterministic fixture integration; no neural provider run",
                "updates_per_domain": updates, "domains": list(tasks),
                "main_workload": {"distinct_requests": main_cache_calls,
                    "novel_updates": len(tasks) * updates, "checked_cold_equal_snapshots": len(tasks) * (updates + 1),
                    "prlm_fixture_provider_calls": main_calls,
                    "request_cache_fixture_provider_calls": main_cache_calls,
                    "fixture_callback_reduction_factor": main_cache_calls / main_calls,
                    "request_cache_exact_repeat_hits": main_cache_hits,
                    "conventional_program_provider_calls": 0,
                    "conventional_program_executions": main_conventional_executions,
                    "initial_fixture_charge": initial_cost, "total_fixture_charge": main_cost,
                    "cost_unit": COST_UNIT,
                    "answer_digest_chain_sha256": hashlib.sha256(R.canonical(answer_digests).encode()).hexdigest()},
                "lifecycle": lifecycle,
                "accounting": {"total_fixture_provider_calls": total_calls, "actual_resources": resources,
                               "cost_unit": COST_UNIT, "journal_bytes": journal_bytes,
                               "matched_request_cache_total_calls": cache.calls,
                               "matched_request_cache_total_hits": cache.hits,
                               "matched_request_cache_lifecycle_new_calls": cache.calls - main_cache_calls,
                               "whole_lifecycle_fixture_callback_reduction_factor": cache.calls / total_calls,
                               "conventional_program_total_executions": conventional_executions,
                               "conventional_program_total_provider_calls": 0},
                "timing": {"prlm_initial_seconds_including_admission_and_audit": initial_seconds,
                           "prlm_updates_including_journal_checker_cold_oracle": _timing(prlm_update_times),
                           "request_cache_fixture_only": _timing(cache_times),
                           "conventional_program_only": _timing(conventional_times),
                           "lifecycle_seconds_including_recovery_audit": lifecycle_seconds,
                           "whole_harness_seconds": total_seconds,
                           "interpretation": "local CPU wall times; controls omit Journal/audits; no neural latency comparison"},
                "final_answers": final_answers,
                "claim_boundaries": ["No fresh model outputs or model-quality result.",
                    "A fixture callback reduction is not an LLM speedup or billing reduction.",
                    "A program supplied from the start uses zero providers and can be faster on CPU.",
                    "Every answer is qualified at its current source cut, not proved for all possible inputs.",
                    "The all-input-change control establishes correctness, not work locality."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=128, help="novel source updates per domain (default: 128)")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    names = ["executable_work.py", "executable_program.py", "executable_work_examples.py",
             "incremental_runtime.py", "incremental_journal.py", "residual_bounds.py",
             "incremental_policy.py", "journal_inference.py", "reactive_execution.py", "selective_policy.py"]
    before = {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in names}
    report = run_examples(args.updates)
    after = {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in names}
    if before != after:
        raise RuntimeError("source changed during workload; rerun at one implementation cut")
    report["source_sha256"] = before
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
