"""The historical CLI and reviewed source adapter share one evidence boundary."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

import verify_historical_cut as H
import test_verify_hf_reviewed_cut as controls


class HistoricalCutCompatibilityTests(unittest.TestCase):
    """Reuse the archive fixture; compatibility tests cover the converged CLI."""

    @classmethod
    def setUpClass(cls):
        controls.ReviewedCutTests.setUpClass.__func__(cls)

    setUp = controls.ReviewedCutTests.setUp
    tearDown = controls.ReviewedCutTests.tearDown
    replace = controls.ReviewedCutTests.replace

    def test_architecture_contract_can_evolve_but_experiment_contract_cannot(self):
        name = "tasks/LIVE_INCREMENTAL_CONTRACT.json"
        current = (self.real_root / name).read_bytes() + b"\n"
        (self.root / name).write_bytes(current)
        with redirect_stdout(StringIO()):
            result = H.verify(self.root)
        self.assertTrue(result["verified"])
        self.assertEqual(result["historical_commit"], H.PIN)
        self.assertFalse(result["current_implementation_qualified_by_historical_results"])
        self.assertEqual((self.root / name).read_bytes(), current)
        name = "tasks/HYBRID_CASCADE_CONTRACT.json"
        self.replace(name, (self.root / name).read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "evidence bytes differ"):
            H.verify(self.root)

    def test_other_pinned_campaign_contract_documents_remain_frozen(self):
        name = "tasks/ADAPTIVE_MATH_RESEARCH.md"
        self.replace(name, (self.root / name).read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "evidence bytes differ"):
            H.verify(self.root)

    def test_compatibility_flags_use_the_same_isolated_verifier(self):
        fake = {"verified": True, "current_scientific_closure": {"files": 117},
                "scoring_bundle_verified": True}
        with patch.object(H.reviewed, "verify", return_value=fake) as verify:
            with redirect_stdout(StringIO()):
                result = H.verify(self.root, audit=True, scoring=True)
        verify.assert_called_once_with(root=Path(self.root), audit=True, scoring=True)
        self.assertTrue(result["historical_analysis_reexecuted"])
        self.assertTrue(result["scoring_bundle_verified"])

    def test_full_scoring_bundles_and_audit_remain_available(self):
        with redirect_stdout(StringIO()):
            result = H.verify(self.root, audit=True, scoring=True)
        self.assertTrue(result["verified"])
        self.assertTrue(result["scoring_bundle_verified"])
        self.assertFalse(result["original_verification"]["scientific_controls_passed"])


if __name__ == "__main__":
    unittest.main()
