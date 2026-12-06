"""Reproduce this frozen public replay, with zero model/service execution."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

BUNDLE = Path(__file__).resolve().parent
ROOT = BUNDLE.parents[2]
sys.path.insert(0, str(ROOT / "harness"))
import public_qwen35_replay as R


def download(url, destination, expected_sha):
    with urllib.request.urlopen(url, timeout=60) as response, destination.open("wb") as stream:
        while block := response.read(1 << 20):
            stream.write(block)
    if R.P.file_digest(destination) != expected_sha:
        raise ValueError("downloaded public input identity differs")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(R.audit(BUNDLE), indent=2))
    if args.verify_only:
        return
    c = R.contract()
    with tempfile.TemporaryDirectory(prefix="prlm-public-replay-") as directory:
        work = Path(directory)
        parquet = args.parquet or download(
            f"https://huggingface.co/datasets/{c['dataset']['repo']}/resolve/{c['dataset']['revision']}/{c['dataset']['path']}",
            work/"math500.parquet", c["dataset"]["sha256"])
        reference = args.reference or download(
            "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl",
            work/"reference.jsonl", c["population"]["reference_dataset_sha256"])
        output = work/"result"
        subprocess.run([sys.executable, str(ROOT/"harness/public_qwen35_replay.py"), "run", str(parquet), str(reference), str(output)], check=True)
        for name in ("CONTRACT.json", "POPULATION.json", "DOMAIN.json", "CERTIFICATE.json", "SELECTION.json", "EVENTS.json",
                     "CALIBRATION_JUDGMENTS.json", "EVALUATION_JUDGMENTS.json", "GRADER_CHECK.json", "AUDIT.json"):
            if json.loads((BUNDLE/name).read_text()) != json.loads((output/name).read_text()):
                raise ValueError("recomputed artifact differs: " + name)
        if R.A.load_descriptor(BUNDLE) != R.A.load_descriptor(output):
            raise ValueError("decision archive identity differs")
        if R.P.file_digest(BUNDLE/"DRAW_GRADES.jsonl.gz") != R.P.file_digest(output/"DRAW_GRADES.jsonl.gz"):
            raise ValueError("individual grader receipts differ")
        reports = [json.loads((path/"REPORT.json").read_text()) for path in (BUNDLE, output)]
        for report in reports:
            report["source_metadata"].pop("runtime", None)
        if reports[0] != reports[1]:
            raise ValueError("recomputed report differs")
        R.audit(BUNDLE)
    print("All decisions, frozen selections, judgments and metrics reproduced exactly.")


if __name__ == "__main__":
    main()
