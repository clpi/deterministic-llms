"""Compatibility entry point for the single reviewed HF evidence verifier.

Both integration branches originally supplied a historical verifier. The
reviewed-source implementation checks the current scientific dependency closure
and every current output against the unchanged manifest, then runs the original
verifier with exact historical source bytes. It permits ordinary project source
and architecture-contract evolution without exempting scientific contracts.

This older command remains supported, including --audit and --scoring, but no
longer maintains a second classification of immutable evidence or needs a Git
checkout/archive. See verify_hf_reviewed_cut for the trust boundary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import verify_hf_reviewed_cut as reviewed


PIN = reviewed.REVIEWED_COMMIT
MANIFEST = reviewed.MANIFEST_PATH
MANIFEST_SHA256 = reviewed.MANIFEST_SHA256


def verify(root, *, audit=False, scoring=False):
    result = reviewed.verify(root=Path(root), audit=audit, scoring=scoring)
    # Retain the old public summary keys without substituting the historical
    # tree for a changed or missing current scientific artifact.
    result.update(
        historical_commit=PIN,
        current_immutable_evidence=result["current_scientific_closure"],
        historical_analysis_reexecuted=audit,
        current_implementation_qualified_by_historical_results=False,
    )
    print(json.dumps(result, sort_keys=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--scoring", action="store_true")
    args = parser.parse_args()
    verify(Path(__file__).resolve().parents[1], audit=args.audit, scoring=args.scoring)


if __name__ == "__main__":
    main()
