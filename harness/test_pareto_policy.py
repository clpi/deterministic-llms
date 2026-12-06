"""Independent exhaustive and tamper controls for the reconstructed optimizer."""
from copy import deepcopy
import itertools
import random
import unittest
from unittest.mock import patch
import pareto_policy as P


def domain(groups, dims=3):
    return {"schema":P.SCHEMA,"composition":"independent_sum","metrics":[f"m{i}" for i in range(dims)],"context":{"population":"fixed"},
            "groups":[{"id":f"g{i}","options":[{"id":f"o{j}","values":v,"payload":{}} for j,v in enumerate(options)]} for i,options in enumerate(groups)]}


def exhaustive(d):
    rows=[]
    for choice in itertools.product(*(g["options"] for g in d["groups"])):
        rows.append((tuple(sum(o["values"][j] for o in choice) for j in range(len(d["metrics"]))),tuple(o["id"] for o in choice)))
    return rows


def resign(c):
    c["certificate_sha256"]=P.digest({k:v for k,v in c.items() if k!="certificate_sha256"})
    return c


class ParetoTests(unittest.TestCase):
    def test_random_small_domains_match_exhaustive_and_all_ties(self):
        rng=random.Random(1927)
        for dims in (2,3,4):
            for _ in range(16):
                d=domain([[[rng.randrange(8) for _ in range(dims)] for _ in range(3)] for _ in range(3)],dims)
                c=P.solve(d)
                rows=exhaustive(d)
                values={v for v,_ in rows}
                front={v for v in values if not any(w!=v and all(a<=b for a,b in zip(w,v)) for w in values)}
                self.assertEqual(front,{tuple(r["values"]) for r in c["frontier"]})
                for i,r in enumerate(c["frontier"]):
                    ties={choices for v,choices in rows if v==tuple(r["values"])}
                    self.assertEqual(len(ties),r["equivalent_count"])
                    self.assertEqual(ties,{tuple(x) for x in P.equivalent_configurations(c,i,1000)})

    def test_partial_cannot_claim_optimum_and_resumes_exactly(self):
        d=domain([[[0,4,1],[2,0,0]],[[2,0,2],[0,4,0]],[[1,0,0],[0,2,1]]])
        partial=P.solve(d,max_expansions=2)
        self.assertFalse(partial["complete"])
        with self.assertRaises(ValueError):
            P.choose(partial,{"upper_bounds":[],"lexicographic_minimize":d["metrics"]})
        resumed=P.solve(d,previous=partial)
        self.assertEqual(resumed["reused_stages"],1)
        self.assertEqual(resumed["frontier"],P.solve(d)["frontier"])

    def test_late_change_reuses_only_unchanged_prefix(self):
        d=domain([[[1,4,0],[3,0,1]],[[0,2,1],[4,0,0]],[[2,0,0]]])
        old=P.solve(d)
        newer=deepcopy(d);newer["groups"][2]["options"][0]["values"]=[0,0,0]
        resumed=P.solve(newer,previous=old)
        self.assertEqual(resumed["reused_stages"],2)
        self.assertEqual(resumed["frontier"],P.solve(newer)["frontier"])
        newer["context"]["population"]="changed"
        self.assertEqual(P.solve(newer,previous=old)["reused_stages"],0)

    def test_rehashed_unsafe_pruning_missing_expansions_and_ties_rejected(self):
        c=P.solve(domain([[[0,3,0],[3,0,0],[0,3,0]]]))
        for change in (lambda x:x["stages"][0]["cover"].__setitem__(1,0),
                       lambda x:x["stages"][0].__setitem__("candidate_count",2),
                       lambda x:x["stages"][0]["equivalent_candidates"][0].pop(),
                       lambda x:x.__setitem__("complete",False)):
            bad=deepcopy(c);change(bad)
            with self.assertRaises(ValueError):
                P.verify_certificate(resign(bad))

    def test_certificate_checker_does_not_call_producer(self):
        c=P.solve(domain([[[0,1,0],[1,0,0]],[[1,1,1]]]))
        with patch.object(P,"solve",side_effect=AssertionError),patch.object(P,"_expand",side_effect=AssertionError),patch.object(P,"_prune",side_effect=AssertionError):
            self.assertTrue(P.verify_certificate(c)["verified"])

    def test_expected_domain_prevents_population_substitution(self):
        d=domain([[[1,0,0]]]);c=P.solve(d)
        other=deepcopy(d);other["context"]["population"]="other"
        with self.assertRaises(ValueError):
            P.verify_certificate(c,other)

    def test_unsupported_couplings_and_nonmonotone_constraints_rejected(self):
        d=domain([[[0,0,0],[1,1,1]]]);c=P.solve(d)
        for bad in ({**d,"composition":"shared_cache"},{**d,"interactions":[]}):
            with self.assertRaises(ValueError):
                P.solve(bad)
        for bound in ({"coefficients":[-1,0,0],"maximum":0},{"coefficients":[1,0,0],"minimum":1}):
            with self.assertRaises(ValueError):
                P.choose(c,{"upper_bounds":[bound],"lexicographic_minimize":d["metrics"]})
        # A lower bound would make the dominated [1,1,1] feasible and [0,0,0]
        # infeasible. Refusing this query protects the pruning argument.

    def test_infeasible_query_reports_no_optimum(self):
        d=domain([[[5,1,0]]]);c=P.solve(d)
        q=P.choose(c,{"upper_bounds":[{"coefficients":[1,0,0],"maximum":4}],"lexicographic_minimize":d["metrics"]})
        self.assertFalse(q["feasible"])
        self.assertFalse(q["finite_domain_optimum_established"])
        self.assertIsNone(q["selected"])

    def test_zero_expansion_bounds_and_tie_witness_limit(self):
        d=domain([[[0,2,1],[0,2,1]],[[3,0,2],[3,0,2]]])
        c=P.solve(d,max_expansions=0)
        self.assertEqual(c["remaining_coordinate_bounds"]["lower_added"],[3,2,3])
        self.assertFalse(c["complete"])
        c=P.solve(d)
        self.assertEqual(c["frontier"][0]["equivalent_count"],4)
        self.assertEqual(len(P.equivalent_configurations(c,0,2)),2)

    def test_exact_integers_no_float_rounding(self):
        big=10**30
        d=domain([[[big+1,0,0],[big,1,0]]]);c=P.solve(d)
        q=P.choose(c,{"upper_bounds":[{"coefficients":[1,0,0],"maximum":big}],"lexicographic_minimize":["m1","m0","m2"]})
        self.assertEqual(q["selected"]["choices"],["o1"])
        for invalid in (True,1.0,-1):
            bad=deepcopy(d);bad["groups"][0]["options"][0]["values"][0]=invalid
            with self.assertRaises(ValueError):
                P.solve(bad)


if __name__=="__main__":
    unittest.main()
