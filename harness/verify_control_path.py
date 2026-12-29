"""Rebuild the experiment from corpus bytes and compare every nontiming field."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run():
    if not __debug__:
        raise RuntimeError("run without -O")
    with tempfile.TemporaryDirectory() as folder:
        weights = str(Path(folder)/"head.npz")
        def invoke(name,*args):
            env = dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
            return subprocess.check_output([sys.executable,str(ROOT/"harness"/name),weights,*args],env=env)
        invoke("train_control_path.py")
        observed = json.loads(invoke("measure_control_path.py"))
        evidence = ROOT/"out/control-path"
        expected = json.loads((evidence/"PATHS.json").read_text())
        for report in (observed,expected):
            for item in report["observations"]:
                del item["compile_s"],item["verify_s"]
            report["first_prompt_timing"] = report["first_prompt_timing"]["queries"]
        if observed!=expected:
            raise ValueError("path or trained checkpoint mismatch")
        schedule = invoke("measure_schedule.py")
        path = Path(folder)/"schedule.json"
        path.write_bytes(schedule)
        actual,expected = json.loads(schedule),json.loads((evidence/"SCHEDULES.json").read_text())
        del actual["seconds"],expected["seconds"]
        if actual!=expected:
            raise ValueError("schedule mismatch")
        if json.loads(invoke("compare_control_path.py",str(path)))!=json.loads((evidence/"COMPARISON.json").read_text()):
            raise ValueError("ablation mismatch")
        if json.loads(invoke("measure_surface.py"))!=json.loads((evidence/"SURFACE.json").read_text()):
            raise ValueError("coupled continuation mismatch")
        print("Verified trained weights, intervals, schedules, surfaces, optima and ablations.")


if __name__=="__main__":
    run()
