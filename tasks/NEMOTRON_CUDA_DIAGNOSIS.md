# Nemotron CUDA 803 diagnostic

The `nemotron-smoke-v2` attempt, source
`0a24838e5f901e5098b52098e98acf946361b77d`, failed on the L40S before generating
any answer. Its retained terminal receipt reports CUDA error 803 from
`cudaGetDeviceCount`. It has no `RUNTIME.json`, so neither the host driver version
nor the loaded driver library was recorded. The completed failure receipt is
evidence of a failed attempt, not a model accuracy result.

## Evidence and bounded hypothesis

The pinned official vLLM image is version 0.15.1, index digest
`sha256:8c9aaddfa6011b9651d06834d2fb90bdb9ab6ced4b420ec76925024eb12b22d0`.
The [versioned Dockerfile](https://github.com/vllm-project/vllm/blob/v0.15.1/docker/Dockerfile)
defaults to CUDA 12.9.1. In the final image stage it writes
`/usr/local/cuda-12.9/compat/` into `00-cuda-compat.conf` and runs `ldconfig`.
It prepends `/usr/local/nvidia/lib64` to `LD_LIBRARY_PATH` to support host mounts.
The retrieved Dockerfile SHA256 is
`3f700b6030f239ec33e9d666f65a4d79b70e12d19f18db402c400fd535cc0bd3`.

[NVIDIA's driver troubleshooting documentation](https://docs.nvidia.com/nim/large-language-models/troubleshooting/cuda-driver)
identifies selection of bundled compatibility libraries instead of the mounted
host driver as a common cause of this exact error. A host mount at a different
directory can therefore explain this attempt. This remains a hypothesis until
the loaded library paths and a successful controlled probe are recorded.
[CUDA's compatibility documentation](https://docs.nvidia.com/deploy/cuda-compatibility/latest/forward-compatibility.html)
distinguishes driver mismatch error 803 from unsupported forward compatibility
error 804. The error alone does not establish that the L40S is unsupported.

The versioned vLLM source does not implement the newer
`VLLM_ENABLE_CUDA_COMPATIBILITY` switch. Setting that switch is not a verified
repair for this image. A [vLLM 0.15.x issue](https://github.com/vllm-project/vllm/issues/33447)
also reports wrong compatibility-library priority. That report uses a different
CUDA/host combination; it corroborates the mechanism but does not establish the
cause of this specific attempt. Loading only a replacement `libcuda` while
retaining mismatched driver JIT libraries can introduce another failure, so a
whole matching host directory is the preferred candidate for a controlled test.

## Diagnostic

```sh
python harness/cuda_driver_probe.py --torch --compact --out CUDA_DRIVER_PROBE.json
```

Use the intended immutable image on the intended GPU host. A CPU-only job can
inspect image configuration but cannot test the GPU host's mounted driver.
This script has no model loading, network calls, package installs, account
access, or job creation. Every driver and torch probe runs in a separate process
with a bounded timeout. The torch test allocates one element and performs one
addition. The receipt records relevant loader environment variables, kernel
driver text, `nvidia-smi`, driver library paths, `cuInit` and device count,
the CUDA API version, and the tiny torch operation.

The second environment prepends existing directories containing non-compat,
non-stub `libcuda.so.1` candidates; symlinks into compatibility directories are
excluded. It preserves other runtime search paths. These are candidates until
the diagnostic confirms them. The script does not modify the caller's
environment or automatically start another job.

`driver_precedence_fix_demonstrated: true` requires the default environment to
fail and the host-directory-first environment to pass. When `--torch` is used,
passing also requires successful CUDA tensor execution. `LD_PRELOAD` is retained
and recorded; an existing incompatible preload can still override search-path
changes. A successful driver probe does not establish model/kernel compatibility.

If the candidate passes, a subsequent authorized smoke can use exactly its
reported `host_first.environment_change.LD_LIBRARY_PATH` before any torch/vLLM
import. Preserve the complete diagnostic JSON in the output directory; the
worker's terminal manifest includes additional JSON receipts. Keep model,
tokenizer, dataset, prompts, decoding, token limits, and image pins unchanged.
Record a new attempt identity and the operational loader change. Only a complete
validated smoke supports proceeding to a separately reserved full evaluation.

If neither environment passes, inspect the recorded kernel/userspace versions
and paths before changing an image or reserving another model run. No successful
repair, new GPU accuracy, or completed production corpus is claimed here.
