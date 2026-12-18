"""Bounded CUDA driver diagnostic; no model loading, package changes, or jobs API.

Run inside the intended GPU container with its actual host driver mounts:
  python cuda_driver_probe.py --torch --out CUDA_DRIVER_PROBE.json

Default and host-directory-first probes run in fresh processes. A successful
probe establishes driver initialization on this host, not model compatibility.
The proposed environment is reported, never applied to this process or a job.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

HOST_DIRECTORIES = (
    "/usr/local/nvidia/lib64", "/usr/local/nvidia/lib",
    "/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu",
    "/usr/lib64", "/lib64", "/usr/lib", "/lib",
)
LIBRARIES = ("libcuda.so.1", "libnvidia-ptxjitcompiler.so.1", "libnvidia-gpucomp.so")
ENV_KEYS = ("LD_LIBRARY_PATH", "LD_PRELOAD", "CUDA_VISIBLE_DEVICES",
            "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES",
            "VLLM_ENABLE_CUDA_COMPATIBILITY", "CUDA_HOME", "CUDA_PATH")

# Executed in a fresh interpreter; importing this diagnostic never imports torch.
DRIVER_PROBE = r'''
import ctypes, json, os, traceback
r = {"pid": os.getpid(), "cuda_initialized": False, "device_count": None}
try:
    lib = ctypes.CDLL("libcuda.so.1")
    def error(code):
        name, desc = ctypes.c_char_p(), ctypes.c_char_p()
        for fn, output in (("cuGetErrorName", name), ("cuGetErrorString", desc)):
            try:
                f = getattr(lib, fn)
                f.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
                f.restype = ctypes.c_int
                f(code, ctypes.byref(output))
            except Exception:
                pass
        return {"code": code, "name": name.value.decode() if name.value else None,
                "description": desc.value.decode() if desc.value else None}
    version = ctypes.c_int()
    lib.cuDriverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.cuDriverGetVersion.restype = ctypes.c_int
    r["cuDriverGetVersion"] = error(lib.cuDriverGetVersion(ctypes.byref(version)))
    r["driver_api_version"] = version.value
    lib.cuInit.argtypes = [ctypes.c_uint]
    lib.cuInit.restype = ctypes.c_int
    init = lib.cuInit(0)
    r["cuInit"] = error(init)
    if init == 0:
        count = ctypes.c_int()
        lib.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        lib.cuDeviceGetCount.restype = ctypes.c_int
        result = lib.cuDeviceGetCount(ctypes.byref(count))
        r["cuDeviceGetCount"] = error(result)
        r["device_count"] = count.value
        r["cuda_initialized"] = result == 0 and count.value > 0
except Exception as e:
    r["exception"] = {"type": type(e).__name__, "message": str(e)}
try:
    r["loaded_driver_libraries"] = sorted(set(
        l.split(None, 5)[-1].strip() for l in open("/proc/self/maps")
        if any(n in l for n in ("libcuda.so", "libnvidia-ptxjitcompiler", "libnvidia-gpucomp"))
    ))
except OSError as e:
    r["maps_error"] = str(e)
print("PRLM_CUDA_PROBE " + json.dumps(r, sort_keys=True), flush=True)
'''

TORCH_PROBE = r'''
import json
r = {"tiny_cuda_operation": False}
try:
    import torch
    r.update(torch_version=torch.__version__, torch_cuda_version=torch.version.cuda)
    r["available"] = torch.cuda.is_available()
    r["device_count"] = torch.cuda.device_count()
    r["devices"] = [torch.cuda.get_device_name(i) for i in range(r["device_count"])]
    if r["available"]:
        x = torch.ones(1, device="cuda")
        r["tiny_cuda_operation"] = (x + x).item() == 2.0
        torch.cuda.synchronize()
except Exception as e:
    r["exception"] = {"type": type(e).__name__, "message": str(e)}
print("PRLM_CUDA_PROBE " + json.dumps(r, sort_keys=True), flush=True)
'''


def command(argv, *, env=None, timeout=15, include_stdout=()):
    try:
        p = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=timeout)
        stdout = p.stdout
        if include_stdout:
            stdout = "\n".join(l for l in stdout.splitlines() if any(n in l for n in include_stdout))
        return {"argv": argv, "returncode": p.returncode,
                "stdout": stdout[-16384:], "stderr": p.stderr[-8192:]}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"argv": argv, "exception": {"type": type(e).__name__, "message": str(e)}}


def is_host_driver_path(path):
    """Exclude bundled forward-compatibility and toolkit stub libraries."""
    p = Path(path)
    if not p.is_absolute() or not p.exists():
        return False
    for candidate in (p, p.resolve()):
        if "compat" in candidate.parts or "stubs" in candidate.parts:
            return False
    return True


def candidate_directories(cache_text="", extra=()):
    """Only prioritize directories that contain a real non-compat libcuda."""
    directories = list(extra) + list(HOST_DIRECTORIES)
    for line in cache_text.splitlines():
        if re.match(r"\s*libcuda\.so", line) and "=>" in line:
            directories.append(str(Path(line.split("=>", 1)[1].strip()).parent))
    result = []
    for directory in directories:
        p = Path(directory)
        if not p.is_absolute() or not is_host_driver_path(p / "libcuda.so.1"):
            continue
        directory = str(p.resolve())
        if directory not in result:
            result.append(directory)
    return result


def host_first_environment(environment, directories):
    if not directories:
        raise ValueError("no discovered non-compat host-driver candidate directory")
    env = dict(environment)
    paths = list(directories) + [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]
    env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(paths))
    return env


def probe(code, env, timeout):
    output = command([sys.executable, "-c", code], env=env, timeout=timeout)
    for line in output.get("stdout", "").splitlines():
        if line.startswith("PRLM_CUDA_PROBE "):
            output["result"] = json.loads(line[len("PRLM_CUDA_PROBE "):])
    # Keep commands readable; source hashes bind the exact subprocess code.
    output["argv"] = [sys.executable, "-c", "<probe source>"]
    output["source_sha256"] = hashlib.sha256(code.encode()).hexdigest()
    return output


def diagnose(with_torch=False, timeout=30):
    if not 1 <= timeout <= 60:
        raise ValueError("each probe timeout must be between one and sixty seconds")
    cache = command(["ldconfig", "-p"], include_stdout=tuple(n.split(".so")[0] for n in LIBRARIES))
    directories = candidate_directories(cache.get("stdout", ""))
    inventory = []
    for directory in dict.fromkeys(directories + list(HOST_DIRECTORIES) +
                                   [str(p) for p in Path("/usr/local").glob("cuda*/compat")]):
        for name in LIBRARIES:
            p = Path(directory) / name
            if p.exists():
                inventory.append({"path": str(p), "resolved": str(p.resolve()),
                                  "non_compat_candidate": is_host_driver_path(p)})
    report = {"schema": "prlm-cuda-driver-probe-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "python": sys.version, "platform": platform.platform(),
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "environment": {k: os.environ[k] for k in ENV_KEYS if k in os.environ},
              "nvidia_smi": command(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
              "ldconfig_driver_entries": cache, "library_inventory": inventory,
              "host_candidate_directories": directories,
              "default": {"driver": probe(DRIVER_PROBE, dict(os.environ), timeout)}}
    version = Path("/proc/driver/nvidia/version")
    report["kernel_driver"] = version.read_text()[:4096] if version.exists() else None
    if with_torch:
        report["default"]["torch"] = probe(TORCH_PROBE, dict(os.environ), timeout)
    if directories:
        env = host_first_environment(os.environ, directories)
        report["host_first"] = {"environment_change": {"LD_LIBRARY_PATH": env["LD_LIBRARY_PATH"]},
                                "driver": probe(DRIVER_PROBE, env, timeout)}
        if with_torch:
            report["host_first"]["torch"] = probe(TORCH_PROBE, env, timeout)
    def working(result):
        if not result.get("driver", {}).get("result", {}).get("cuda_initialized"):
            return False
        return not with_torch or result.get("torch", {}).get("result", {}).get("tiny_cuda_operation", False)
    report["default_working"] = working(report["default"])
    report["host_first_working"] = working(report.get("host_first", {}))
    report["driver_precedence_fix_demonstrated"] = (not report["default_working"]
                                                    and report["host_first_working"])
    report["model_compatibility_established"] = False
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--torch", action="store_true", help="also test one CUDA tensor in each fresh environment")
    p.add_argument("--timeout", type=int, default=30)
    p.add_argument("--out", type=Path)
    p.add_argument("--compact", action="store_true", help="print the receipt on one line for bounded log tails")
    args = p.parse_args()
    report = diagnose(args.torch, args.timeout)
    raw = json.dumps(report, sort_keys=True, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(raw)
    print(json.dumps(report, sort_keys=True) if args.compact else raw, end="\n" if args.compact else "", flush=True)


if __name__ == "__main__":
    main()
