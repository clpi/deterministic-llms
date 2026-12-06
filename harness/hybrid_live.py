"""Solve a new math problem with lazy small-model reasoning and escalation.

Run inside a CUDA environment with the pinned vLLM image/dependencies described
in HYBRID-SOLVER.md. This command creates no provider job or service. It accepts
one problem and emits raw callback receipts plus a final budgeted decision.
The custom cheap adapter uses CoT only and never executes generated programs;
it is explicitly separate from the retained CoT/PAL benchmark replay.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import hybrid_solver as H
import selective_policy as S

SMALL_REPO = "Qwen/Qwen3-1.7B-Base"
SMALL_REVISION = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
SMALL_WEIGHTS_SHA256 = "6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841"
BOUND = 512
SMALL_CONTEXT_LIMIT = 32768


@dataclass(frozen=True)
class SmallObservation(S.Observation):
    raw: dict | None = None


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


class LazySmallCoT:
    """Pinned existing Qwen decoder, loaded only by an admitted callback."""
    def __init__(self, problem, identity, directory, loader=None):
        if not isinstance(problem, str) or not problem.strip() or len(problem.encode()) > 65536:
            raise ValueError("a nonempty problem of at most64KiB is required")
        if not isinstance(identity, str) or not identity:
            raise ValueError("stable problem ID required")
        self.problem, self.identity, self.directory = problem, identity, Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.loader, self.lm, self.metadata, self.observations = loader or self._load, None, None, []
        # Exact textual answer keys avoid importing any labels or symbolic oracle.
        self.seed_base = int(hashlib.sha256((identity + "\0" + problem).encode()).hexdigest()[:12], 16)

    def _load(self):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from gpu_gen import LM
        from nemotron_eval import file_hash
        if not torch.cuda.is_available():
            raise RuntimeError("the live hybrid adapter requires a CUDA device")
        path = Path(snapshot_download(SMALL_REPO, revision=SMALL_REVISION, token=False,
                                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]))
        if file_hash(path / "model.safetensors") != SMALL_WEIGHTS_SHA256:
            raise ValueError("pinned small-model weights changed")
        tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True,
                    torch_dtype=torch.float32, attn_implementation="sdpa").to("cuda").eval()
        metadata = {"repo": SMALL_REPO, "revision": SMALL_REVISION, "dtype": "float32",
                    "weight_sha256": SMALL_WEIGHTS_SHA256, "device": torch.cuda.get_device_name(0),
                    "torch": torch.__version__, "adapter": "live-cot-only-v1",
                    "max_context_tokens": min(SMALL_CONTEXT_LIMIT, model.config.max_position_embeddings),
                    "benchmark_equivalence_established": False}
        atomic_json(self.directory / "MODEL.json", metadata)
        return LM(model, tok, "cuda", metadata), metadata

    def actions(self):
        for sample in range(8):
            action_id = f"{self.identity}:small:cot:{sample}"
            def execute(sample=sample, action_id=action_id):
                if self.lm is None:
                    self.lm, self.metadata = self.loader()
                from value_math import COT_PREFIX, STOPS, boxed, cut_text
                prompt = COT_PREFIX + f"Problem:\n{self.problem}\n\nSolution:\n"
                prompt_ids = self.lm.encode(prompt)
                context_limit = self.metadata.get("max_context_tokens", SMALL_CONTEXT_LIMIT)
                if len(prompt_ids) + BOUND > context_limit:
                    raise ValueError("small prompt plus output reservation exceeds the declared context window")
                seed = self.seed_base + sample
                start = time.monotonic()
                tokens, _ = self.lm.generate([(prompt_ids, "sample", seed)], STOPS, BOUND, batch=1)[0]
                if not isinstance(tokens, list) or len(tokens) > BOUND or any(type(t) is not int or t < 0 for t in tokens):
                    raise S.ContractViolation("small backend violated its token contract")
                text = self.lm.decode(tokens)
                answer = boxed(cut_text(text))
                record = {"schema": "prlm.hybrid-live.observation.v1", "action_id": action_id,
                          "problem_sha256": hashlib.sha256(self.problem.encode()).hexdigest(),
                          "model": self.metadata, "seed": seed, "temperature": 0.7,
                          "prompt": prompt, "prompt_tokens": prompt_ids, "output_text": text,
                          "output_tokens": tokens, "consumed_cost": len(tokens), "answer": answer,
                          "generation_wall_seconds": time.monotonic() - start,
                          "benchmark_equivalence_established": False}
                record["sha256"] = H.digest(record)
                atomic_json(self.directory / f"call-{sample:02d}.json", record)
                self.observations.append(record)
                return SmallObservation(action_id, answer, answer, len(tokens),
                                        "ok" if answer is not None else "invalid", raw=record)
            yield S.Action(action_id, BOUND, execute)

    def close(self):
        """Release small-model tensors before the stronger engine allocates KV/state."""
        self.lm = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def solve(problem, identity, output, *, small_budget=1024, total_budget=None,
          mode="cascade", small_loader=None, strong_factory=None, cache_path=None,
          cache_namespace=None, previous_context=None):
    """Public custom-problem API; injectable factories permit a CPU-only control."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("use a fresh output directory to preserve prior evidence")
    output.mkdir(parents=True, exist_ok=True)
    if mode not in ("cascade", "small_only", "strong_only"):
        raise ValueError("invalid live solve mode")
    if type(small_budget) is not int or small_budget < 0:
        raise ValueError("nonnegative small-stage budget required")
    if not isinstance(problem, str) or not problem.strip() or len(problem.encode()) > 65536:
        raise ValueError("bounded nonempty problem required")
    small = LazySmallCoT(problem, identity, output / "small", loader=small_loader)
    policy_small = S.Policy("custom-cot", small_budget, max_actions=8, min_votes=3,
                            min_share="1", min_margin=1)
    budget = total_budget if total_budget is not None else ((small_budget if mode != "strong_only" else 0)
                                                           + (8192 if mode != "small_only" else 0))
    policy = H.HybridPolicy("custom-" + mode, mode, budget,
                            policy_small if mode != "strong_only" else None)
    metadata = {"schema": "prlm.hybrid-live.request.v1", "id": identity, "problem": problem,
                "problem_sha256": hashlib.sha256(problem.encode()).hexdigest(), "policy": asdict(policy),
                "scope": "custom problem, CoT-only cheap adapter, no benchmark score or transferred risk guarantee",
                "generated_program_execution": False,
                "cost_unit": "generated_tokens", "cost_excludes": ["model loading", "prefill", "confidence computation", "wall-clock overhead"],
                "small_revision": SMALL_REVISION}
    atomic_json(output / "REQUEST.json", metadata)
    strong_holder = {}
    def execute_strong():
        small.close()
        # CUDA may already have been initialized by the small stage.
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        if strong_factory is None:
            import nemotron_eval as N
            backend = N.LazyVLLMBackend(receipt_directory=output / "strong")
            action = N.make_answer_action(backend, {"id": identity, "problem": problem}, 0,
                                         identity + ":strong")
            strong_holder["backend"] = backend
        else:
            action = strong_factory({"id": identity, "problem": problem}, output / "strong")
        if not isinstance(action, S.Action) or action.worst_case_cost != 8192:
            raise ValueError("strong adapter must preserve the8192-token reservation")
        return action.execute()
    strong = S.Action(identity + ":strong", 8192, execute_strong)
    actions, cache = small.actions(), None
    if cache_path is not None:
        if (small_loader is not None or strong_factory is not None) and not cache_namespace:
            raise ValueError("injected backends require an explicit cache namespace")
        import live_context as C
        root = Path(__file__).resolve().parents[1]
        def source(name):
            return hashlib.sha256((root / name).read_bytes()).hexdigest()
        context = C.Context({"problem": problem, "identity": identity,
            "backend_namespace": cache_namespace or "pinned-production-v1",
            "shared_runtime": {name: source("harness/" + name) for name in
                               ("hybrid_live.py", "selective_policy.py", "live_context.py")},
            "small_backend": {"repo": SMALL_REPO, "revision": SMALL_REVISION,
                              "weights_sha256": SMALL_WEIGHTS_SHA256,
                              "sources": {n: source("harness/" + n) for n in
                                          ("gpu_gen.py", "value.py", "value_math.py")}},
            "strong_backend": {name: source(name) for name in
                ("harness/nemotron_eval.py", "tasks/NEMOTRON_MATH_CONTRACT.json",
                 "tasks/NEMOTRON_MATH_RUNTIME_AMENDMENT.json")}},
            {"small": C.Node(("problem", "identity", "backend_namespace", "shared_runtime", "small_backend"),
                             {"adapter": "cot-only", "bound": BOUND, "temperature": 0.7}),
             "strong": C.Node(("problem", "identity", "backend_namespace", "shared_runtime", "strong_backend"),
                              {"regime": "greedy", "bound": 8192})})
        cache = C.Runtime(cache_path, context, parent=previous_context, receipts=output / "cache")
        actions = (cache.action("small", action, {"action_id": action.action_id}) for action in actions)
        strong = cache.action("strong", strong, {"action_id": strong.action_id})
        atomic_json(output / "CONTEXT.json", context.to_dict())
    started = time.monotonic()
    try:
        decision = H.decide(actions, strong, policy)
        result = {"schema": "prlm.hybrid-live.result.v1", "request_sha256": H.digest(metadata),
                  "decision": decision, "measured_wall_seconds": time.monotonic() - started,
                  "benchmark_accuracy": None, "correctness_certified": False,
                  "small_observation_count": len(small.observations)}
        backend = strong_holder.get("backend")
        if backend is not None:
            result["strong_runtime"] = backend.metadata
            result["strong_observation_count"] = len(backend.observations)
        if cache is not None:
            result["incremental_reuse"] = cache.accounting()
            result["incremental_reuse"]["logical_cost_preserves_uncached_policy_semantics"] = True
        result["sha256"] = H.digest(result)
        atomic_json(output / "RESULT.json", result)
        return result
    finally:
        small.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--problem")
    source.add_argument("--problem-file", type=Path)
    parser.add_argument("--id", default="custom:0")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--mode", choices=("cascade", "small_only", "strong_only"), default="cascade")
    parser.add_argument("--small-budget", type=int, default=1024)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--cache", type=Path, help="persistent dependency-addressed observation database")
    parser.add_argument("--previous-context", help="known parent context digest for reversible lineage")
    args = parser.parse_args()
    problem = args.problem if args.problem is not None else args.problem_file.read_text()
    result = solve(problem, args.id, args.outdir, small_budget=args.small_budget,
                   total_budget=args.budget, mode=args.mode, cache_path=args.cache,
                   previous_context=args.previous_context)
    print(json.dumps({"answer": result["decision"]["answer"], "status": result["decision"]["status"],
                      "origin": result["decision"]["origin"], "logical_generated_tokens": result["decision"]["consumed_cost"],
                      "new_execution_tokens": result.get("incremental_reuse", {}).get("new_consumed_cost"),
                      "receipt": str(args.outdir / "RESULT.json")}, indent=2))
    return 0 if result["decision"]["status"] == "accepted" else 2


if __name__ == "__main__":
    raise SystemExit(main())
