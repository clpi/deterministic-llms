"""Reconstruct matched comparisons and recheck every recorded path margin."""

import json
import math
from hashlib import sha256

import numpy as np
import torch
from path_portfolio import ARMS, Evidence
from report_context import METHODS, NAMES, OUT
from switch_field import EXPERTS, penalty

DEST = OUT.parent / "switch"


def portfolio(rows):
    # With full Bayesian updates, products of predictive likelihoods telescope.
    # This computes the causal token score without access to token-level logits.
    evidence = Evidence()
    loss = 0.0
    cumulative = torch.zeros(len(ARMS), dtype=torch.double)
    for row in rows:
        scores = torch.tensor([row["nll"][k] for k in ARMS], dtype=torch.double) * 96
        cumulative += scores
        loss -= float(evidence.observe(-scores))
        closed = math.log(len(ARMS)) - float((-cumulative).logsumexp(0))
        if abs(loss - closed) > 1e-7 or loss > float(cumulative.min()) + math.log(len(ARMS)) + 1e-7:
            raise ValueError("incorrect portfolio loss")
    return loss / (96 * len(rows)), loss - float(cumulative.min())


def verify(rows, sources, methods):
    if [r["source"] for r in rows] != list(sources):
        raise ValueError("mismatched files")
    margins = []
    for r in rows:
        losses, hits, path = r["nll"], r["correct"], r["path_minimum"]
        if (
            set(losses) != set(methods)
            or set(hits) != set(methods)
            or not all(type(v) is int and 0 <= v <= 96 for v in hits.values())
            or len(path) != 96
            or not all(math.isfinite(x) and x >= 0 for x in [*path, *losses.values()])
        ):
            raise ValueError("invalid metrics")
        if not math.isclose(min(losses[k] for k in EXPERTS) * 96, path[0], abs_tol=1e-7):
            raise ValueError("inconsistent static minimum")
        gap = (
            min(x + penalty(96, i, len(EXPERTS)) for i, x in enumerate(path))
            - losses["switch"] * 96
        )
        if gap < -1e-6 or not math.isclose(gap, r["margin"], abs_tol=1e-7):
            raise ValueError("incorrect comparator margin")
        margins.append(gap)
    return min(margins)


def render(root=DEST):
    docs = json.loads((OUT / "models.json").read_text())
    fresh = json.loads((root / "transfer.json").read_text())
    all_files = [item for split in [*docs.values(), fresh] for item in split.items()]
    if (
        len(fresh) != 32
        or len(all_files) != 80
        or len({n.split("/")[0] for n, _ in all_files}) != 80
        or len({digest for _, digest in all_files}) != 80
    ):
        raise ValueError("overlapping samples")
    lines = [
        "# Prediction with switching experts",
        "",
        "Each checkpoint predicts 96 tokens per file following 256 warmup positions.",
        "Lower mean negative log likelihood (NLL) is better. Intervals compare",
        "each method to the previous mixture using paired file resampling",
        "(20,000 draws, seed 37, 95% percentile). The panels share parameters.",
        "See [method and scope](../../docs/BEHAVIOR.md).",
        "",
        "The portfolio is a post-hoc follow-up on transfer only. Its posterior carries",
        "across all files of a checkpoint. Its loss is reconstructed from sequence",
        "likelihoods. No portfolio top-1 count can be inferred from these records.",
        "",
    ]
    draws = np.random.default_rng(37).integers(32, size=(20000, 32))
    for transfer, sources in [(True, fresh), (False, docs["holdout"])]:
        lines.extend(["## Disjoint transfer files" if transfer else "## Original source files", ""])
        for name in NAMES:
            path = root / f"{name}.json"
            profile = json.loads(path.read_bytes())
            old = json.loads((OUT / f"{name}-context.json").read_text())
            theta = profile["params"]["interaction"]
            if (
                profile["model"] != old["model"]
                or profile["binding"] != old["binding"]
                or profile["params"] != dict(old["params"], interaction=theta)
                or tuple(profile["experts"]) != EXPERTS
                or len(theta) != 18
                or not all(map(math.isfinite, theta))
            ):
                raise ValueError("profile mismatch")
            methods = (*METHODS, "interaction", "switch")
            if transfer:
                record = json.loads((root / f"{name}-transfer.json").read_text())
                if (
                    record["profile"] != sha256(path.read_bytes()).hexdigest()
                    or record["model"] != profile["model"]
                ):
                    raise ValueError("misbound transfer")
                path = root / f"{name}-transfer.json"
                methods = ("frozen", *methods)
            else:
                record = profile
                for i, r in enumerate(record["rows"]):
                    for k, v in old["results"].items():
                        if (
                            abs(v["nll"][i] - r["nll"][k]) > 1e-5
                            or v["correct"][i] != r["correct"][k]
                        ):
                            raise ValueError("historical scores differ")
            rows = record["rows"]
            gap = verify(rows, sources.values(), methods)
            lines += [
                f"### [{name}]({path.name})",
                "",
                "| Method | NLL | Δ vs mixture [95%] | Correct / 3072 |",
                "|---|---:|---:|---:|",
            ]
            for k in methods:
                nll = np.array([r["nll"][k] for r in rows])
                d = nll - [r["nll"]["mixture"] for r in rows]
                lo, hi = np.quantile(d[draws].mean(1), [0.025, 0.975])
                delta = "—" if k == "mixture" else f"{d.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]"
                hits = sum(r["correct"][k] for r in rows)
                lines.append(f"| {k} | {nll.mean():.5f} | {delta} | {hits} |")
            lines += ["", f"Smallest slack across all path bounds was {gap:.5f} nats per file.", ""]
            if transfer:
                mean, regret = portfolio(rows)
                lines += [
                    f"Portfolio NLL was {mean:.5f}. Excess cumulative loss over the best fixed "
                    f"method was {regret:.5f} nats over 3,072 tokens.",
                    "",
                ]
                if name == "pythia-70m":
                    live = json.loads((root / f"{name}-portfolio.json").read_text())
                    reference = portfolio(rows[:1])[0]
                    values = live["components"]
                    actual = math.log(len(values)) - float(
                        (-96 * torch.tensor(list(values.values()), dtype=torch.double)).logsumexp(0)
                    )
                    difference = max(abs(values[k] - rows[0]["nll"][k]) for k in ARMS)
                    if (
                        set(values) != set(ARMS)
                        or live["model"] != record["model"]
                        or live["source"] != rows[0]["source"]
                        or live["tokens"] != 96
                        or not 0 <= live["correct"] <= 96
                        or not math.isclose(actual / 96, live["nll"], abs_tol=1e-8)
                        or not math.isclose(live["max_component_error"], difference, abs_tol=1e-8)
                        or not math.isclose(live["reconstructed"], reference, abs_tol=1e-8)
                    ):
                        raise ValueError("inconsistent portfolio replay")
                    lines += [
                        f"[Live portfolio replay]({name}-portfolio.json) on the first file "
                        f"got {live['correct']}/96 right. Mean NLL was {live['nll']:.7f} live "
                        f"and {reference:.7f} from the batched evidence.",
                        "",
                    ]
            if not transfer:
                stream = json.loads((root / f"{name}-stream.json").read_text())
                if not (
                    0 <= stream["disagreements"] <= 16
                    and all(
                        math.isfinite(stream[k]) and stream[k] >= 0
                        for k in ("max_target_error", "max_log_partition")
                    )
                ):
                    raise ValueError("invalid replay")
                lines += [
                    (
                        f"Cached replay disagreed on {stream['disagreements']}/16 top choices. "
                        f"Maximum absolute target log probability difference was {stream['max_target_error']:.5g}."
                    ),
                    "",
                ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(), end="")
