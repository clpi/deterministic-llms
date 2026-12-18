"""Independent bounded checks for the live incremental reference prototype.

The powerset oracle intersects *all* closed supersets of the roots; it does not
reuse either fixed-point evaluator. Exhaustive cases are deliberately finite:
all 1-atom state pairs, and all 2-atom Horn programs/root sets with every single
root or rule toggle. These are executable checks, not an unbounded proof.
"""
from dataclasses import replace
import copy
import itertools
import json
import unittest

import live_incremental as L
import selective_policy as S


def subsets(values):
    return [frozenset(value for index, value in enumerate(values) if mask & (1 << index))
            for mask in range(1 << len(values))]


def oracle(snapshot):
    models = [candidate for candidate in subsets(snapshot.atoms)
              if set(snapshot.roots) <= candidate
              and all(not set(rule.body) <= candidate or rule.head in candidate
                      for rule in snapshot.rules)]
    return frozenset.intersection(*models)


def snap(atoms=("a", "b", "c", "stable"), roots=(), rules=(), revision=0, scope="fixture"):
    return L.Snapshot(scope, revision, atoms, roots, rules)


def rule_pool(atoms):
    return tuple(L.Rule(f"r{index}", head, tuple(body))
                 for index, (head, body) in enumerate(itertools.product(atoms, subsets(atoms))))


class IncrementalTests(unittest.TestCase):
    def test_exhaustive_one_atom_all_state_pairs_64(self):
        atoms = ("a",)
        pool = rule_pool(atoms)
        programs = [snap(atoms, tuple(roots), tuple(rules))
                    for roots in subsets(atoms) for rules in subsets(pool)]
        comparisons = 0
        for previous in programs:
            self.assertEqual(L.cold(previous), oracle(previous))
            for following in programs:
                engine = L.Engine(previous)
                following = replace(following, revision=1)
                self.assertEqual(engine.update(following).facts, oracle(following))
                comparisons += 1
        self.assertEqual(comparisons, 64)

    def test_exhaustive_two_atom_single_edits_10240(self):
        atoms = ("a", "b")
        pool = rule_pool(atoms)
        results = {}
        programs = {}
        for roots_mask in range(4):
            roots = tuple(atom for i, atom in enumerate(atoms) if roots_mask & (1 << i))
            for rules_mask in range(256):
                rules = tuple(rule for i, rule in enumerate(pool) if rules_mask & (1 << i))
                initial = snap(atoms, roots, rules)
                key = roots_mask, rules_mask
                programs[key] = initial
                results[key] = oracle(initial)
                self.assertEqual(L.cold(initial), results[key])
                self.assertEqual(L.Engine(initial).facts, results[key])
        comparisons = 0
        for (roots_mask, rules_mask), previous in programs.items():
            targets = [(roots_mask ^ (1 << i), rules_mask) for i in range(2)]
            targets += [(roots_mask, rules_mask ^ (1 << i)) for i in range(8)]
            for target in targets:
                engine = L.Engine(previous)
                receipt = engine.update(replace(programs[target], revision=1))
                self.assertEqual(receipt.facts, results[target], (previous, target))
                self.assertEqual(set(receipt.retained) & set(receipt.affected), set())
                comparisons += 1
        self.assertEqual(comparisons, 10240)

    def test_bulk_replacement_three_atom_graphs_512(self):
        atoms = ("a", "b", "c")
        pool = rule_pool(atoms)
        engine = L.Engine(snap(atoms))
        # Deterministic state traversal, with simultaneous root/rule replacements.
        # The independent oracle enumerates all 8 assignments for each state.
        state = 17
        for revision in range(1, 513):
            state = (state * 1103515245 + 12345) & 0x7fffffff
            roots = tuple(a for i, a in enumerate(atoms) if state & (1 << i))
            rules = tuple(rule for i, rule in enumerate(pool) if state & (1 << (i + 3)))
            following = snap(atoms, roots, rules, revision)
            self.assertEqual(engine.update(following).facts, oracle(following))

    def test_root_withdrawal_removes_recursive_self_support(self):
        rules = (L.Rule("ab", "b", ("a",)), L.Rule("ba", "a", ("b",)),
                 L.Rule("bc", "c", ("b",)))
        engine = L.Engine(snap(roots=("a", "stable"), rules=rules))
        previous_facts = engine.facts
        following = snap(roots=("stable",), rules=rules, revision=1)
        receipt = engine.update(following)
        self.assertEqual(receipt.facts, {"stable"})
        self.assertEqual(receipt.retained, ("stable",))
        self.assertEqual(receipt.affected, ("a", "b", "c"))
        # Mutation control: an insert-only updater seeds from old facts and is wrong.
        mutant = set(previous_facts)
        for rule in rules:
            if set(rule.body) <= mutant:
                mutant.add(rule.head)
        self.assertNotEqual(mutant, oracle(following))

    def test_alternate_rooted_support_survives_then_expires(self):
        rules = (L.Rule("ab", "b", ("a",)), L.Rule("cb", "b", ("c",)))
        engine = L.Engine(snap(roots=("a", "c"), rules=rules))
        self.assertEqual(engine.support("b"), L.Support(("a",), ("ab",)))
        engine.update(snap(roots=("c",), rules=rules, revision=1))
        self.assertEqual(engine.facts, {"b", "c"})
        self.assertEqual(engine.support("b"), L.Support(("c",), ("cb",)))
        engine.update(snap(roots=(), rules=rules, revision=2))
        self.assertEqual(engine.facts, set())
        with self.assertRaisesRegex(ValueError, "no current derivation"):
            engine.support("b")

    def test_hyperedge_needs_every_premise_and_support_tracks_rules(self):
        rules = (L.Rule("join", "c", ("a", "b")),)
        engine = L.Engine(snap(roots=("a",), rules=rules))
        self.assertEqual(engine.facts, {"a"})
        engine.update(snap(roots=("a", "b"), rules=rules, revision=1))
        self.assertEqual(engine.support("c"), L.Support(("a", "b"), ("join",)))
        engine.update(snap(roots=("b",), rules=rules, revision=2))
        self.assertEqual(engine.facts, {"b"})

    def test_rule_insert_remove_and_same_id_replacement(self):
        engine = L.Engine(snap(roots=("a",)))
        engine.update(snap(roots=("a",), rules=(L.Rule("r", "b", ("a",)),), revision=1))
        self.assertEqual(engine.facts, {"a", "b"})
        receipt = engine.update(snap(roots=("a",), rules=(L.Rule("r", "c", ("b",)),), revision=2))
        self.assertEqual(receipt.affected, ("b", "c"))
        self.assertEqual(engine.facts, {"a"})
        engine.update(snap(roots=("a",), rules=(L.Rule("r", "c", ()),), revision=3))
        self.assertEqual(engine.facts, {"a", "c"})
        self.assertEqual(engine.support("c"), L.Support((), ("r",)))
        engine.update(snap(roots=("a",), revision=4))
        self.assertEqual(engine.facts, {"a"})

    def test_unaffected_region_and_noop_do_no_rule_work(self):
        rules = (L.Rule("ab", "b", ("a",)),)
        engine = L.Engine(snap(roots=("a",), rules=rules))
        proof = engine.support("b")
        receipt = engine.update(snap(roots=("a", "stable"), rules=rules, revision=1))
        self.assertEqual(receipt.affected, ("stable",))
        self.assertEqual(receipt.retained, ("a", "b"))
        self.assertEqual((receipt.evaluated_rules, receipt.rule_evaluations), ((), 0))
        self.assertEqual(engine.support("b"), proof)
        receipt = engine.update(replace(engine.snapshot, revision=2))
        self.assertEqual((receipt.affected, receipt.rule_evaluations), ((), 0))
        self.assertEqual(receipt.retained, ("a", "b", "stable"))

    def test_universe_shrink_and_growth(self):
        engine = L.Engine(snap(roots=("a",), rules=(L.Rule("ab", "b", ("a",)),)))
        engine.update(snap(atoms=("a", "c"), roots=("a",), revision=1))
        self.assertEqual(engine.facts, {"a"})
        engine.update(snap(atoms=("a", "c", "d"), roots=("d",),
                           rules=(L.Rule("dc", "c", ("d",)),), revision=2))
        self.assertEqual(engine.facts, {"c", "d"})

    def test_scope_revision_and_failed_update_are_atomic(self):
        engine = L.Engine(snap(roots=("a",)))
        original = engine.to_record()
        for following in (replace(engine.snapshot, scope="other", revision=1),
                          replace(engine.snapshot, revision=0), replace(engine.snapshot, revision=2)):
            with self.assertRaises(ValueError):
                engine.update(following)
            self.assertEqual(engine.to_record(), original)

    def test_identity_is_canonical_and_binds_all_inputs(self):
        initial = snap(roots=("b", "a"), rules=(L.Rule("r", "c", ("b", "a")),))
        same = snap(atoms=("stable", "c", "b", "a"), roots=("a", "b"),
                    rules=(L.Rule("r", "c", ("a", "b")),))
        self.assertEqual(initial.identity, same.identity)
        self.assertEqual(L.Snapshot.from_record(json.loads(initial.identity)), initial)
        for changed in (replace(initial, revision=1), replace(initial, scope="other"),
                        replace(initial, roots=("a",)),
                        replace(initial, rules=(L.Rule("r", "c", ("a",)),))):
            self.assertNotEqual(initial.identity, changed.identity)

    def test_checkpoint_reuses_ordinary_input_validation_and_rejects_tamper(self):
        engine = L.Engine(snap(roots=("a",), rules=(L.Rule("r", "b", ("a",)),)))
        record = json.loads(json.dumps(engine.to_record()))
        restored = L.Engine.from_record(record)
        self.assertEqual(restored.to_record(), record)
        mutations = []
        forged = copy.deepcopy(record)
        forged["facts"].append("c")
        mutations.append((forged, "checkpoint.facts"))
        forged = copy.deepcopy(record)
        forged["snapshot"]["roots"] = []
        mutations.append((forged, "snapshot_identity"))
        forged = copy.deepcopy(record)
        forged["snapshot_identity"] = "forged"
        mutations.append((forged, "snapshot_identity"))
        forged = copy.deepcopy(record)
        forged["snapshot_sha256"] = "0" * 64
        mutations.append((forged, "snapshot_sha256"))
        for forged, error in mutations:
            with self.assertRaisesRegex(ValueError, error):
                L.Engine.from_record(forged)
        # Even updating both identity fields cannot smuggle a forged closure.
        forged = copy.deepcopy(record)
        forged["snapshot"]["roots"] = []
        changed = L.Snapshot.from_record(forged["snapshot"])
        forged["snapshot_identity"], forged["snapshot_sha256"] = changed.identity, changed.sha256
        with self.assertRaisesRegex(ValueError, "least fixed point"):
            L.Engine.from_record(forged)

    def test_checkpoint_resume_after_incremental_alternate_support(self):
        rules = (L.Rule("a", "b", ("a",)), L.Rule("c", "b", ("c",)))
        engine = L.Engine(snap(roots=("a", "c"), rules=rules))
        engine.update(snap(roots=("c",), rules=rules, revision=1))
        restored = L.Engine.from_record(engine.to_record())
        self.assertEqual(restored.facts, engine.facts)
        following = snap(roots=(), rules=rules, revision=2)
        self.assertEqual(restored.update(following), engine.update(following))

    def test_checkpoint_preserves_facts_but_may_choose_another_valid_support(self):
        atoms = ("root", "u", "x", "target")
        rules = (L.Rule("r0", "target", ("u",)), L.Rule("r1", "target", ("x",)),
                 L.Rule("r9", "u", ("root",)))
        engine = L.Engine(snap(atoms, ("root",), rules))
        engine.update(snap(atoms, ("root", "x"), rules, revision=1))
        restored = L.Engine.from_record(engine.to_record())
        self.assertEqual(restored.facts, engine.facts)
        self.assertEqual(restored.to_record(), engine.to_record())
        self.assertEqual(engine.support("target"), L.Support(("root",), ("r0", "r9")))
        self.assertEqual(restored.support("target"), L.Support(("x",), ("r1",)))
        # Both supports derive target independently from admitted roots/rules.
        for instance in (engine, restored):
            support = instance.support("target")
            supported = snap(atoms, support.roots,
                             tuple(rule for rule in rules if rule.rule_id in support.rules))
            self.assertIn("target", oracle(supported))

    def test_refuses_out_of_fragment_and_malformed_records(self):
        invalid = [lambda: snap(roots=("missing",)),
                   lambda: snap(rules=(L.Rule("r", "missing", ()),)),
                   lambda: snap(rules=(L.Rule("r", "a", ()), L.Rule("r", "b", ()))),
                   lambda: snap(revision=True), lambda: snap(atoms=("a", "a")),
                   lambda: snap(atoms=tuple(str(i) for i in range(L.MAX_ATOMS + 1))),
                   lambda: L.Rule("r", "a", "b"),
                   lambda: L.Rule.from_record({"rule_id": "r", "head": "a", "body": [], "not": ["b"]})]
        for make in invalid:
            with self.assertRaises(ValueError):
                make()
        record = snap().to_record()
        record["watchers"] = [{"query": "missing"}]
        with self.assertRaisesRegex(ValueError, "unsupported syntax"):
            L.Snapshot.from_record(record)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.atoms = ("ready", "allow", "deny", "unrelated")
        self.policy = L.HardPolicy("publish", 0, "publish:answer", "allow", "deny")
        self.rules = (L.Rule("allow-ready", "allow", ("ready",)),)
        self.engine = L.Engine(snap(self.atoms, ("ready",), self.rules))

    def eligibility(self):
        return self.engine.evaluate(self.policy, self.policy.action_id)

    def accepted(self):
        observations = [{"answer_key": "x", "answer": "answer", "consumed_cost": 1}] * 2
        return S.decide(S.replay_actions(observations, 1), S.Policy("selective", 2))

    def test_explicit_allow_and_deny_override(self):
        permit = self.eligibility()
        self.assertEqual(permit.status, "allow")
        self.assertEqual(L.simulated_commit(self.engine, self.policy, permit, self.policy.action_id), permit)
        self.engine.update(snap(self.atoms, ("ready", "deny"), self.rules, revision=1))
        denied = self.eligibility()
        self.assertEqual((denied.status, denied.reason), ("deny", "explicit_deny"))
        with self.assertRaisesRegex(ValueError, "eligibility is deny"):
            L.simulated_commit(self.engine, self.policy, denied, self.policy.action_id)

    def test_missing_allow_is_unknown_and_refuses_commit(self):
        self.engine.update(snap(self.atoms, (), self.rules, revision=1))
        unknown = self.eligibility()
        self.assertEqual((unknown.status, unknown.reason), ("unknown", "no_allow_support"))
        with self.assertRaisesRegex(ValueError, "eligibility is unknown"):
            L.simulated_commit(self.engine, self.policy, unknown, self.policy.action_id)

    def test_new_deny_rule_invalidates_prior_absence(self):
        permit = self.eligibility()
        # There was no deny derivation before. A new rule creates it without
        # changing a single positive context root. Whole-snapshot binding is
        # deliberately conservative; this is not an implemented negative query.
        rules = self.rules + (L.Rule("new-denial", "deny", ("ready",)),)
        self.engine.update(snap(self.atoms, ("ready",), rules, revision=1))
        with self.assertRaisesRegex(ValueError, "stale snapshot"):
            L.simulated_commit(self.engine, self.policy, permit, self.policy.action_id)
        self.assertEqual(self.eligibility().status, "deny")
        # Mutation control: blindly retaining the old permit would allow here.
        self.assertNotEqual(permit.status, self.eligibility().status)

    def test_stale_policy_even_when_same_policy_id_or_result(self):
        permit = self.eligibility()
        changed = replace(self.policy, revision=1)
        self.assertEqual(self.engine.evaluate(changed, changed.action_id).status, "allow")
        with self.assertRaisesRegex(ValueError, "stale policy"):
            L.simulated_commit(self.engine, changed, permit, changed.action_id)

    def test_entire_snapshot_binding_is_conservative(self):
        permit = self.eligibility()
        self.engine.update(snap(self.atoms, ("ready", "unrelated"), self.rules, revision=1))
        self.assertEqual(self.eligibility().status, "allow")
        with self.assertRaisesRegex(ValueError, "stale snapshot"):
            L.simulated_commit(self.engine, self.policy, permit, self.policy.action_id)

    def test_eligibility_tamper_wrong_action_and_unknown_atom_refused(self):
        permit = self.eligibility()
        with self.assertRaisesRegex(ValueError, "eligibility record mismatch"):
            L.simulated_commit(self.engine, self.policy, replace(permit, reason="forged"), self.policy.action_id)
        with self.assertRaisesRegex(ValueError, "action identity mismatch"):
            L.simulated_commit(self.engine, self.policy, permit, "other")
        with self.assertRaisesRegex(ValueError, "outside policy scope"):
            self.engine.evaluate(self.policy, "other")
        with self.assertRaisesRegex(ValueError, "outside declared universe"):
            self.engine.evaluate(replace(self.policy, allow_atom="missing"), self.policy.action_id)

    def test_selective_adapter_preserves_decision_and_rejects_abstention(self):
        decision = self.accepted()
        permit = self.eligibility()
        self.assertIs(L.accept_selective(decision, self.engine, self.policy, permit,
                                         self.policy.action_id), decision)
        abstained = S.decide([], S.Policy("abstain", 2))
        with self.assertRaisesRegex(ValueError, "accepted Decision required"):
            L.accept_selective(abstained, self.engine, self.policy, permit, self.policy.action_id)
        self.engine.update(snap(self.atoms, ("ready", "deny"), self.rules, revision=1))
        with self.assertRaisesRegex(ValueError, "eligibility is deny"):
            L.accept_selective(decision, self.engine, self.policy, self.eligibility(), self.policy.action_id)

    def test_adapter_does_not_claim_current_observation_provenance(self):
        decision = self.accepted()
        self.engine.update(snap(self.atoms, ("ready", "unrelated"), self.rules, revision=1))
        # The historical selective Decision has no context identity. This
        # helper checks publication eligibility only and returns it unchanged;
        # a production adapter must separately bind and validate observations.
        self.assertIs(L.accept_selective(decision, self.engine, self.policy, self.eligibility(),
                                         self.policy.action_id), decision)


if __name__ == "__main__":
    unittest.main()
