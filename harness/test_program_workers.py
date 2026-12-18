"""Real concurrent child programs, unchanged limits, failure/timeout controls."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import time
import unittest
from unittest.mock import patch

import value_math as M
import value_pal as P
import value_verify as W


class ProgramWorkerTests(unittest.TestCase):
    def test_concurrent_children_have_no_preexec_callback(self):
        original_run = subprocess.run
        launches = []

        def observed_run(*args, **kwargs):
            self.assertNotIn("preexec_fn", kwargs)
            self.assertEqual(kwargs["env"], {})
            self.assertIn("-I", args[0])
            launches.append(args[0][-1])
            return original_run(*args, **kwargs)

        jobs = [(P.execute, "    return 6", 6.0),
                (M.execute, M.PAL_BODIES[0], M.EXPECTED[0]),
                (W.run_verify, "def verify():\n    return 2 + 2 == 4", True),
                (P.execute, "    raise ValueError('failure')", None),
                (M.execute, "    return (", None),
                (W.run_verify, "def verify():\n    return 3", None)] * 3
        with patch("subprocess.run", side_effect=observed_run):
            with ThreadPoolExecutor(max_workers=6) as executor:
                futures = [executor.submit(fn, source) for fn, source, _ in jobs]
                got = [f.result(timeout=20) for f in futures]
        self.assertEqual(got, [expected for _, _, expected in jobs])
        self.assertEqual(len(launches), len(jobs))

    def test_limits_are_applied_in_child(self):
        self.assertEqual(P.execute("    import resource\n    return resource.getrlimit(resource.RLIMIT_CPU)[0]"), 5.0)
        self.assertEqual(M.execute("    import resource\n    return resource.getrlimit(resource.RLIMIT_AS)[0]"), str(1 << 30))
        self.assertEqual(W.run_checker("def check(answer):\n    import resource\n    return resource.getrlimit(resource.RLIMIT_CPU)[0] == 20", [("f", "1"), ("f", "2")]), [True, True])

    def test_real_wall_timeout_returns_no_answer(self):
        start = time.monotonic()
        self.assertIsNone(P.execute("    import time\n    time.sleep(60)\n    return 1"))
        self.assertLess(time.monotonic() - start, 12)


if __name__ == "__main__":
    unittest.main()
