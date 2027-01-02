"""Record 5037 (kept apart from test_value_tree.py for the per-script CI time limit): amendment 21 searches
resume mid-search from a JSON checkpoint with a fresh engine and return exactly the uninterrupted result."""
import torch
import value_backtrack as VK
import value_tree as VT
from test_value_tree import setup, PROBLEM


def resumption():
    """Record 5037: an amendment 21 search resumed from its state after an iteration (through JSON, with a fresh
    engine and a zero cache bound) returns exactly what the uninterrupted search returns; and solve() resumed
    from a checkpoint file gives the same back entry."""
    import json, os, tempfile
    lm, prm, B = setup(torch.float32)
    B.install()
    B.prompt = lambda q: "Q: " + q + "\nA:"
    ids = lm.encode(B.prompt(PROBLEM))
    n = 0
    for m, (code, cfg, rb) in VK.METHODS.items():
        snaps = []
        eng = VT.make_tree(lm, prm, B, PROBLEM, ids, 1 << 40)
        full = VK.search(VT.Shim(lm), prm, B, PROBLEM, None, 7, code, cfg, rb, eng=eng,
                         ckpt=lambda st: snaps.append(json.loads(json.dumps(st))))
        assert snaps, m
        for st in [snaps[k] for k in sorted({0, len(snaps) // 2, len(snaps) - 1})]:   # first, middle, last (CI time)
            eng = VT.make_tree(lm, prm, B, PROBLEM, ids, 0 if (m == "B21" and st is snaps[len(snaps) // 2]) else 1 << 40)
            got = VK.search(VT.Shim(lm), prm, B, PROBLEM, None, 7, code, cfg, rb, eng=eng, resume=st)
            assert [list(t) for t, _ in got[0]] == [list(t) for t, _ in full[0]], (m, st["it"])
            assert [s for _, s in got[0]] == [s for _, s in full[0]] and got[1] == full[1], (m, st["it"])
            assert json.dumps(got[2], sort_keys=True) == json.dumps(full[2], sort_keys=True), (m, st["it"])
            n += 1
    pr = {"index": 7, "problem": PROBLEM, "gold": None}
    whole = VT.solve(lm, prm, B, pr, 1 << 40, ("B21",))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ckpt.json")
        seen = []

        class Stop(Exception):
            pass

        def save(m, st, seconds, jobs):
            VT.write_ckpt(path, {"index": 7, "method": m, "repo": "m", "bench": "gsm8k", "engine": VT.ENGINE, "fix": VT.FIX,
                                 "seconds": round(seconds, 1), "jobs": jobs, "state": st})
            seen.append(st["it"])
            if len(seen) == 2:
                raise Stop()                           # the job is stopped after its second iteration
        try:
            VT.solve(lm, prm, B, pr, 1 << 40, ("B21",), save=save)
            raise AssertionError("not stopped")
        except Stop:
            pass
        ck = VT.read_ckpt(path)
        assert ck and ck["state"]["it"] == seen[-1] and ck["jobs"] == 1
        again = VT.solve(lm, prm, B, pr, 1 << 40, ("B21",), resume={"B21": ck}, save=save)
    assert json.dumps(again[1], sort_keys=True) == json.dumps(whole[1], sort_keys=True)
    assert again[2]["B21"]["resumed"]["jobs"] == 2
    print(f"resumption: {n} resumed searches (first, middle and last iteration of B21, F21, R21, fresh engines, one with cache bound 0) identical;"
          " solve() stopped mid-search and resumed from its checkpoint file gives the same B21 entry")


if __name__ == "__main__":
    resumption()
    print("ok")
