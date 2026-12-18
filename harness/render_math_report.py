"""Render retained MATH evidence as standalone SVG, HTML, JSON, and CSV.

Uses Python's standard library only. It performs no model computation, scoring,
network access, policy selection, or billing actions. All displayed observations
come from retained source files; source hashes and original downloadable bytes
are embedded in the self-contained HTML. Evaluation controls filter display only.

    python harness/render_math_report.py
    python harness/render_math_report.py --gpu-summary path/to/MATH.json

Optional GPU summaries use the value_math.summary schema and are displayed in
their own section. A summary's completion flags are reported as supplied; this
renderer does not replace the campaign provenance validator.
"""
from __future__ import annotations

import argparse
import base64
import csv
from decimal import Decimal
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT / "out/value/math-primary-cpu/CORRECTED.json"
SELECTIVE = ROOT / "out/value/math-primary-cpu-selective/REPORT.json"
BUDGET = ROOT / "out/value/hf/BUDGET.json"
CAMPAIGN = ROOT / "out/value/hf/CAMPAIGN_PLAN.json"
OUT = ROOT / "out/value/reports"
BLUE, INK, MUTED, GRID = "#255b86", "#182b3a", "#536573", "#dce3e8"
ORANGE = "#ad502e"
PALETTE = ("#087e8b", "#7256a6", "#bd6825", "#547b2a", "#ad4b72")


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def esc(value):
    return html.escape(str(value), quote=True)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def percentage(value, places=1):
    return "—" if value is None else f"{100 * value:.{places}f}%"


def decimal_text(value, places=1):
    return "—" if value is None else f"{value:,.{places}f}"


def count_from_accuracy(accuracy, population):
    """Recover a count only when the reported four-place accuracy identifies it."""
    require(number(accuracy) and 0 <= accuracy <= 1, "invalid accuracy")
    candidates = [n for n in range(max(0, math.floor(accuracy * population) - 1),
                                  min(population, math.ceil(accuracy * population) + 1) + 1)
                  if abs(round(n / population, 4) - accuracy) < 1e-12]
    return candidates[0] if len(candidates) == 1 else None


class Sources:
    def __init__(self, outdir):
        self.outdir, self.items = Path(outdir), {}

    def read(self, label, path, as_json=True):
        path = Path(path).resolve()
        data = path.read_bytes()
        require(len(data) <= 4 * 1024 * 1024, f"source is too large: {path.name}")
        relative = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
        self.items[label] = {"path": relative, "sha256": sha(data), "bytes": len(data), "data": data,
                             "href": os.path.relpath(path, self.outdir), "filename": label + path.suffix}
        if not as_json:
            return data
        def reject(constant):
            raise ValueError(f"non-finite JSON constant in {label}: {constant}")
        return json.loads(data, parse_constant=reject)

    def records(self):
        return {name: {k: record[k] for k in ("path", "sha256", "bytes")}
                for name, record in self.items.items()}


def check_observation(row, population, *, baseline=False):
    require(type(row.get("problems")) is int and row["problems"] == population > 0, "population mismatch")
    accepted = row.get("accepted")
    errors = accepted - row["correct"] if baseline else row.get("errors")
    require(type(accepted) is int and type(errors) is int and 0 <= errors <= accepted <= population,
            "invalid acceptance/error counts")
    for key, expected in (("coverage", accepted / population),
                          ("correct_overall", (accepted - errors) / population),
                          ("mean_cost", row["total_cost"] / population)):
        require(number(row.get(key)) and math.isclose(row[key], expected, rel_tol=1e-10, abs_tol=1e-10),
                f"inconsistent {key}")
    risk = row.get("conditional_risk")
    require((risk is None and accepted == 0) or
            (accepted > 0 and number(risk) and math.isclose(risk, errors / accepted, abs_tol=1e-12)),
            "conditional risk does not match accepted answers")
    require(number(row["total_cost"]) and row["total_cost"] >= 0 and row.get("cost_unit") == "generated_tokens",
            "unsupported or invalid replay cost")


def primary_methods(summary, model):
    row = summary["rows"][model]
    population = row["test_problems"]
    require(type(population) is int and population > 0, "invalid original held-out population")
    acc, frozen = row["accuracy"], summary["frozen"]
    specs = [
        ("CoT greedy", acc["cot_greedy"], "Fixed baseline", BLUE),
        ("PAL greedy", acc["pal_greedy"], "Fixed baseline", BLUE),
        ("CoT plurality · 8 samples", row["floor_rules"]["F0"], "Fixed baseline · F0", BLUE),
        ("Frozen decoder base", acc["decoder_base"], "DEV selected · " + frozen["decoder_base"], BLUE),
        ("Certified override", acc["decoder"], "Amendment-15 decoder", ORANGE),
        ("DEV-selected search · 16", acc["search_16"], "Frozen before TEST", BLUE),
        ("Strongest floor on TEST", acc["floor"], "Comparison ceiling · " + row["best_floor"], MUTED),
    ]
    return [{"method": name, "accuracy": value, "correct": count_from_accuracy(value, population),
             "problems": population, "role": role, "color": color}
            for name, value, role, color in specs]


def budget_summary(ledger):
    if ledger is None:
        return None
    require(ledger.get("schema") == "prlm.hf.budget.v1", "unsupported billing ledger")
    cap = Decimal(ledger["cap_usd"])
    require(cap.is_finite() and cap >= 0, "invalid billing authorization")
    rows, ceilings, held, measured, measured_count = [], Decimal(0), Decimal(0), Decimal(0), 0
    for name, item in sorted(ledger["reservations"].items()):
        ceiling = Decimal(item["ceiling_usd"])
        actual = None if item["actual_usd"] is None else Decimal(str(item["actual_usd"]))
        require(ceiling.is_finite() and ceiling >= 0 and
                (actual is None or (actual.is_finite() and actual >= 0)), "invalid billing amount")
        ceilings += ceiling
        if actual is None:
            held += ceiling
        else:
            measured += actual
            measured_count += 1
        rows.append({"reservation": name, "job_id": item.get("job_id"), "ceiling_usd": str(ceiling),
                     "actual_usd": None if actual is None else str(actual),
                     "timeout_seconds": item.get("timeout_seconds"), "hourly_rate_usd": item.get("hourly_rate_usd")})
    return {"cap_usd": str(cap), "total_ceiling_usd": str(ceilings), "unsettled_reservation_usd": str(held),
            "known_actual_usd": None if measured_count == 0 else str(measured), "measured_jobs": measured_count,
            "jobs": len(rows), "conservative_exposure_usd": str(measured + held),
            "unreserved_headroom_usd": str(cap - measured - held), "rows": rows}


def campaign_summary(plan, provider):
    """Read explicit provider stages; infer no charges, balances, or causes."""
    if plan is None and provider is None:
        return None
    jobs = {}

    def walk(value):
        if isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            if "id" in value and "status" in value and "command" in value:
                old = jobs.get(value["id"])
                require(old is None or old == value, "conflicting provider snapshots for one job")
                jobs[value["id"]] = value
            elif "structuredContent" in value:
                walk(value["structuredContent"])
            else:
                for key in ("outcome", "inspections", "job", "jobs"):
                    if key in value:
                        walk(value[key])
    walk(provider)

    def argument(command, key):
        if key not in command:
            return None
        index = command.index(key) + 1
        require(index < len(command), f"provider command has incomplete {key}")
        return command[index]

    plan = plan or {}
    aliases = {job_id: name for name, job_id in plan.get("jobs", {}).items()}
    order = list(aliases) + sorted(set(jobs) - set(aliases))
    cohort_sizes = {(row["bench"], row["model"]): row["n"] for row in plan.get("cohorts", [])}
    rows = []
    for job_id in order:
        job = jobs.get(job_id)
        smoke = job_id == plan.get("smoke_job")
        command = [] if job is None else job["command"]
        model, bench, limit = argument(command, "--model"), argument(command, "--bench"), argument(command, "--limit")
        if job is not None and plan.get("account") is not None:
            require(job.get("owner", {}).get("name") == plan["account"], "provider account differs from campaign plan")
        if job is not None and not smoke and job_id in aliases:
            require((bench, model) in cohort_sizes, "provider cohort differs from campaign plan")
            require(plan.get("source_sha") in command, "provider generation source differs from campaign plan")
        status = {} if job is None else job.get("status", {})
        rows.append({"job_id": job_id, "reservation": aliases.get(job_id),
                     "role": "smoke" if smoke else ("production" if job_id in aliases else "unmapped"),
                     "model": model, "bench": bench, "planned_problems": cohort_sizes.get((bench, model)),
                     "limit": limit, "stage": status.get("stage", "NOT_IN_SNAPSHOT"),
                     "provider_reason": status.get("message")})
    production = [r for r in rows if r["role"] == "production"]
    # Artifact receipt is a separate fact from job cancellation. Retain the
    # plan's explicit artifact statement instead of deriving it from a stage.
    note = plan.get("current_status", "")
    artifact_statements = [sentence.strip().rstrip(".") + "." for sentence in note.split(". ")
                           if "artifact" in sentence.lower()]
    return {"account": plan.get("account"), "source_sha": plan.get("source_sha"), "rows": rows,
            "production_jobs": len(production),
            "production_canceled": sum(r["stage"] in ("CANCELED", "CANCELLED") for r in production),
            "all_production_canceled": bool(production) and all(r["stage"] in ("CANCELED", "CANCELLED") for r in production),
            "artifact_statements_from_plan": artifact_statements,
            "cancellation_cause_inferred": False, "balance_inferred": False, "actual_charge_inferred": False}


def load_inputs(args, sources):
    primary = sources.read("cpu-primary-CORRECTED", args.primary)
    manifest = sources.read("cpu-primary-manifest", args.primary.parent / "manifest.json")
    require(sources.items["cpu-primary-CORRECTED"]["sha256"] == manifest["summary_sha256"][args.primary.name],
            "primary summary does not match its retained manifest")
    model = manifest["model"]
    methods = primary_methods(primary, model)
    report = sources.read("selective-REPORT", args.selective)
    contract = sources.read("selective-CONTRACT", args.selective.parent / "CONTRACT.json")
    selection = sources.read("selective-SELECTION", args.selective.parent / "SELECTION.json")
    audit = sources.read("selective-AUDIT", args.selective.parent / "AUDIT.json")
    checksums = sources.read("selective-SHA256SUMS", args.selective.parent / "SHA256SUMS.json")
    for name in ("REPORT", "CONTRACT", "SELECTION", "AUDIT"):
        require(sources.items["selective-" + name]["sha256"] == checksums[name + ".json"],
                f"selective {name} checksum mismatch")
    require(report["contract_sha256"] == sources.items["selective-CONTRACT"]["sha256"] and
            report["selection_sha256"] == sources.items["selective-SELECTION"]["sha256"], "selective source links differ")
    require(contract["source_archive_sha256"] == manifest["raw"]["gzip_sha256"] and
            contract["model"] == model and contract["dataset_sha256"] == manifest["dataset_sha256"] and
            contract["model_revision"] == manifest["model_inputs"]["commit"], "primary/selective cohort identity differs")
    splits = contract["split_ids"]
    require(all(len(set(ids)) == len(ids) for ids in splits.values()), "duplicate split identity")
    require(not (set(splits["training"]) & set(splits["calibration"]) or
                 set(splits["training"]) & set(splits["evaluation"]) or
                 set(splits["calibration"]) & set(splits["evaluation"])), "selective populations overlap")
    nc, ne = report["calibration_problems"], report["evaluation_problems"]
    require(len(splits["calibration"]) == nc and len(splits["evaluation"]) == ne and
            len(splits["training"]) == report["training_problems_reserved"], "split counts differ")
    require(nc + ne == primary["rows"][model]["test_problems"], "selective split differs from original held-out population")
    policies = contract["policies"]
    ids = [p["policy_id"] for p in policies]
    calibration, evaluation = report["calibration"], report["evaluation_analysis_selection_prohibited"]
    require(len(ids) == len(set(ids)) and set(ids) == set(calibration) == set(evaluation) == set(selection["rows"]),
            "policy family differs between sources")
    require(report["selected_policy_id"] == selection["selected_policy_id"] == audit["selected_policy_id"],
            "frozen selection identity differs")
    require(report["calibration"] == selection["rows"], "report calibration differs from frozen selection")
    for setting in policies:
        key = setting["policy_id"]
        c, e = calibration[key], evaluation[key]
        check_observation(c, nc)
        check_observation(e, ne)
        require(c["population_sha256"] == contract["split_sha256"]["calibration"] and
                e["population_sha256"] == contract["split_sha256"]["evaluation"], "policy population digest mismatch")
        require(c["policy_sha256"] == e["policy_sha256"], "policy changed between calibration and evaluation")
        require(number(c["conditional_risk_upper"]) and 0 <= c["conditional_risk_upper"] <= 1, "invalid calibration bound")
        require(c["feasible"] == (c["accepted"] > 0 and c["conditional_risk_upper"] <= contract["risk_limit"]),
                "calibration feasibility disagrees with its bound")
    selected = report["selected_policy_id"]
    require((selected is None and not any(c["feasible"] for c in calibration.values())) or
            (selected in calibration and calibration[selected]["feasible"]), "selection violates calibration gate")
    for row in report["fixed_evaluation_baselines"].values():
        check_observation(row, ne, baseline=True)
    ledger = None if args.no_budget or not args.budget.exists() else sources.read("hf-BUDGET", args.budget)
    plan = sources.read("hf-CAMPAIGN_PLAN", args.campaign_plan) if args.campaign_plan.exists() else None
    provider_path = args.provider_state
    if provider_path is None:
        provider_path = next((ROOT / "out/value/hf" / name for name in
                              ("PROVIDER_FINAL.json", "PROVIDER_STATE.json", "PROVIDER_INITIAL.json")
                              if (ROOT / "out/value/hf" / name).exists()), None)
    provider = sources.read("hf-PROVIDER_STATE", provider_path) if provider_path is not None else None
    gpu = []
    for i, path in enumerate(args.gpu_summary):
        summary = sources.read(f"gpu-{i + 1}-MATH", path)
        require(isinstance(summary.get("rows"), dict) and bool(summary["rows"]) and "frozen" in summary,
                "--gpu-summary expects a retained value_math MATH summary")
        for repo in summary["rows"]:
            primary_methods(summary, repo)
        gpu.append({"source": f"gpu-{i + 1}-MATH", "summary": summary})
    sources.read("render_math_report", Path(__file__), as_json=False)
    return {"schema": "prlm.math.report.v1", "model": model, "primary": primary, "primary_manifest": manifest,
            "primary_methods": methods, "selective": report, "contract": contract, "selection": selection,
            "audit": audit, "budget": budget_summary(ledger), "campaign": campaign_summary(plan, provider),
            "gpu": gpu, "source_hashes": sources.records()}


def svg_text(x, y, value, size=14, color=INK, anchor="start", weight="400", extra=""):
    return f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{esc(value)}</text>'


def svg_begin(width, height, title, description, metadata, prefix):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="{prefix}-title {prefix}-desc">',
            f'<title id="{prefix}-title">{esc(title)}</title><desc id="{prefix}-desc">{esc(description)}</desc>',
            '<metadata>' + esc(json.dumps(metadata, sort_keys=True)) + '</metadata>',
            f'<rect width="{width}" height="{height}" fill="white"/><g font-family="Arial, Helvetica, sans-serif">']


def accuracy_svg(data):
    rows = data["primary_methods"]
    n = rows[0]["problems"]
    summary = data["primary"]["rows"][data["model"]]
    width, height, x0, plotw = 1120, 570, 300, 660
    ceiling = min(1, max(.7, math.ceil(max(r["accuracy"] for r in rows) * 10) / 10))
    parts = svg_begin(width, height, f"Original held-out MATH accuracy: {n} problems",
                      "Accuracy uses all original held-out problems. The strongest floor is a test-selected comparison ceiling, not a deployed policy.",
                      {"sources": {"CORRECTED.json": data["source_hashes"]["cpu-primary-CORRECTED"]["sha256"]},
                       "model": data["model"], "population": n}, "primary")
    parts += [svg_text(36, 38, "Original held-out accuracy", 26, weight="700"),
              svg_text(36, 66, f'{data["model"]} · CPU generation · {n} original odd-index evaluation problems', 14, MUTED),
              svg_text(36, 88, "Correct answers / all held-out problems; failed extractions remain in the denominator.", 14, MUTED)]
    for tick in range(round(ceiling * 100) // 10 + 1):
        value = tick / 10
        x = x0 + plotw * value / ceiling
        parts += [f'<line x1="{x}" y1="112" x2="{x}" y2="451" stroke="{GRID}"/>',
                  svg_text(x, 478, f"{100 * value:.0f}%", 12, MUTED, "middle")]
    for i, row in enumerate(rows):
        y = 135 + i * 48
        w = plotw * row["accuracy"] / ceiling
        parts += [svg_text(x0 - 16, y + 4, row["method"], 15, anchor="end", weight="600"),
                  svg_text(x0 - 16, y + 21, row["role"], 11, MUTED, "end")]
        fill = "#edf0f2" if i == len(rows) - 1 else row["color"]
        parts += [f'<rect x="{x0}" y="{y - 12}" width="{w:.3f}" height="27" rx="2" fill="{fill}" stroke="{row["color"]}" stroke-width="1.4"/>',
                  svg_text(x0 + w + 12, y + 6, percentage(row["accuracy"]), 16, row["color"], weight="700")]
        count = "count not recoverable" if row["correct"] is None else f'{row["correct"]} / {n}'
        parts.append(svg_text(1082, y + 6, count, 13, MUTED, "end"))
    verdict = summary["M1_vs_floor"]
    parts += [svg_text(36, 518, f'Override vs strongest floor: {100 * verdict["diff"]:+.1f} percentage points · McNemar p = {verdict["p"]:.5f} · {verdict["verdict"]}', 16, ORANGE, weight="700"),
              svg_text(36, 545, "Filled bars: declared methods. Outlined floor: TEST comparison ceiling; it is not a newly selected deployment rule.", 13, MUTED),
              '</g></svg>']
    return "\n".join(parts)


def selective_svg(data):
    report, contract = data["selective"], data["contract"]
    policies = contract["policies"]
    budgets = sorted({p["budget"] for p in policies})
    colors = {budget: PALETTE[i % len(PALETTE)] for i, budget in enumerate(budgets)}
    width, height, top, ph, pw = 1200, 680, 162, 350, 450
    maxrisk = max([c["conditional_risk_upper"] for c in report["calibration"].values()] +
                  [r["conditional_risk"] or 0 for r in report["fixed_evaluation_baselines"].values()] + [.6])
    ymax = min(1, math.ceil(maxrisk * 10) / 10 + .1)
    parts = svg_begin(width, height, "Selective replay: calibration and evaluation remain separate",
                      "All policy observations are shown. Marker area scales with mean replayed generated tokens per problem. Calibration lines reach simultaneous upper error bounds; evaluation is exploratory and cannot select a policy.",
                      {"REPORT.json": data["source_hashes"]["selective-REPORT"]["sha256"],
                       "CONTRACT.json": data["source_hashes"]["selective-CONTRACT"]["sha256"]}, "selective")
    chosen = report["selected_policy_id"]
    headline = "No policy passed the calibration gate" if chosen is None else "Frozen selection from calibration: " + chosen
    parts += [svg_text(36, 39, headline, 25, weight="700"),
              svg_text(36, 66, f'{len(policies)} fixed policies · target conditional error ≤ {percentage(contract["risk_limit"], 0)} · marker area = mean generated tokens / problem', 14, MUTED)]
    for i, budget in enumerate(budgets):
        x = 42 + i * 170
        parts += [f'<circle cx="{x}" cy="96" r="6" fill="{colors[budget]}"/>',
                  svg_text(x + 13, 101, f"Cap {budget:,} tokens", 13, MUTED)]
    parts += [svg_text(655, 101, "Grey diamonds: fixed evaluation baselines", 13, MUTED)]
    for panel, (field, x0, label, population) in enumerate([
            ("calibration", 82, "Calibration", report["calibration_problems"]),
            ("evaluation_analysis_selection_prohibited", 674, "Evaluation · analysis only", report["evaluation_problems"]) ]):
        x = lambda value: x0 + value * pw
        y = lambda value: top + ph * (1 - value / ymax)
        parts += [svg_text(x0, 135, f"{label} · n = {population}", 18, weight="700")]
        for tick in range(0, 101, 20):
            xx = x(tick / 100)
            parts += [f'<line x1="{xx}" y1="{top}" x2="{xx}" y2="{top + ph}" stroke="{GRID}"/>',
                      svg_text(xx, top + ph + 24, f"{tick}%", 12, MUTED, "middle")]
        for tick in range(0, round(ymax * 100) + 1, 10):
            yy = y(tick / 100)
            parts += [f'<line x1="{x0}" y1="{yy}" x2="{x0 + pw}" y2="{yy}" stroke="{GRID}"/>',
                      svg_text(x0 - 10, yy + 4, f"{tick}%", 12, MUTED, "end")]
        ty = y(contract["risk_limit"])
        parts += [f'<line x1="{x0}" y1="{ty}" x2="{x0 + pw}" y2="{ty}" stroke="{ORANGE}" stroke-dasharray="6 5"/>',
                  svg_text(x0 + pw - 3, ty - 7, "Target" if panel == 0 else "Target reference only", 11, ORANGE, "end"),
                  svg_text(x0 + pw / 2, top + ph + 51, "Coverage · accepted / all problems", 14, MUTED, "middle"),
                  svg_text(x0 - 48, top + ph / 2, "Conditional error · errors / accepted", 13, MUTED, "middle",
                           extra=f'transform="rotate(-90 {x0 - 48} {top + ph / 2})"')]
        # Large circles first preserve visible nested circles at identical rates.
        for setting in sorted(policies, key=lambda p: -report[field][p["policy_id"]]["mean_cost"]):
            key = setting["policy_id"]
            row = report[field][key]
            if row["conditional_risk"] is None:
                continue
            xx, yy = x(row["coverage"]), y(row["conditional_risk"])
            color, radius = colors[setting["budget"]], 3.3 * math.sqrt(row["mean_cost"] / 100)
            if panel == 0:
                upper_y = y(row["conditional_risk_upper"])
                parts += [f'<path d="M {xx} {yy} V {upper_y} M {xx - 4} {upper_y} H {xx + 4}" fill="none" stroke="{color}" stroke-opacity=".62" stroke-width="1.2"/>']
            tip = f'{key}: accepted {row["accepted"]}/{population}; errors {row["errors"]}; coverage {percentage(row["coverage"])}; conditional error {percentage(row["conditional_risk"], 2)}; mean tokens {row["mean_cost"]:.3f}'
            if panel == 0:
                tip += f'; calibration upper error {percentage(row["conditional_risk_upper"], 2)}'
            parts.append(f'<circle cx="{xx:.3f}" cy="{yy:.3f}" r="{radius:.3f}" fill="{color}" fill-opacity=".16" stroke="{color}" stroke-width="1.7"><title>{esc(tip)}</title></circle>')
        if panel == 1:
            for key, row in report["fixed_evaluation_baselines"].items():
                xx, yy = x(row["coverage"]), y(row["conditional_risk"])
                radius = 3.3 * math.sqrt(row["mean_cost"] / 100) * math.sqrt(math.pi / 2)
                points = f"{xx},{yy-radius} {xx+radius},{yy} {xx},{yy+radius} {xx-radius},{yy}"
                tip = f'{key}: accepted {row["accepted"]}/{population}; correct {row["correct"]}; coverage {percentage(row["coverage"])}; conditional error {percentage(row["conditional_risk"],2)}; mean tokens {row["mean_cost"]:.3f}; not risk-calibrated'
                parts.append(f'<polygon points="{points}" fill="#687681" fill-opacity=".18" stroke="#536573" stroke-width="1.5"><title>{esc(tip)}</title></polygon>')
    parts.append(svg_text(36, 601, "Marker area: mean generated tokens / problem", 12, MUTED))
    for i, cost in enumerate((500, 1000, 2000)):
        cx, rr = 355 + i * 123, 3.3 * math.sqrt(cost / 100)
        parts += [f'<circle cx="{cx}" cy="596" r="{rr}" fill="#536573" fill-opacity=".10" stroke="#536573"/>',
                  svg_text(cx + rr + 8, 601, f"{cost:,}", 12, MUTED)]
    parts += [svg_text(36, 636, "Calibration lines show simultaneous upper bounds. Overlapping observations remain separate rows in the complete policy table.", 13, MUTED),
              svg_text(36, 660, "Evaluation does not change the frozen selection. Token costs replay already collected traces; they do not represent new billed savings.", 13, MUTED),
              '</g></svg>']
    return "\n".join(parts)


def csv_string(headers, rows):
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(headers)
    writer.writerows(rows)
    return out.getvalue()


def table(headers, rows, *, class_name=""):
    return '<div class="table-wrap"><table class="' + class_name + '"><thead><tr>' + \
           ''.join('<th scope="col">' + esc(h) + '</th>' for h in headers) + '</tr></thead><tbody>' + \
           ''.join('<tr>' + ''.join('<td>' + esc(cell) + '</td>' for cell in row) + '</tr>' for row in rows) + \
           '</tbody></table></div>'


STYLE = """
:root{color-scheme:light;--ink:#182b3a;--muted:#536573;--blue:#255b86;--line:#dce3e8}
*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:var(--ink);font:16px/1.6 system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}main{max-width:1260px;margin:auto;padding:44px 32px 80px}h1{font-size:clamp(30px,4vw,46px);line-height:1.13;letter-spacing:-.035em;margin:10px 0 18px}h2{font-size:25px;line-height:1.3;margin:0 0 15px}h3{font-size:19px;margin:24px 0 10px}p{margin:10px 0 16px}.eyebrow{text-transform:uppercase;letter-spacing:.12em;font-size:12px;font-weight:700;color:var(--blue)}.lead{max-width:900px;font-size:18px;color:var(--muted)}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:28px 0}.card,section{background:white;border:1px solid var(--line);border-radius:9px}.card{padding:20px}.number{font-size:29px;font-weight:700;line-height:1.2}.label{font-size:13px;color:var(--muted);margin-top:7px}section{padding:28px;margin:22px 0}.note{padding:17px 20px;border-left:4px solid #b96b1a;background:#fff7e9;margin:18px 0}.negative{border-color:#ad502e;background:#fff2ed}.small,figcaption{font-size:13px;color:var(--muted)}.muted{color:var(--muted)}figure{margin:22px 0 8px}figure svg{display:block;width:100%;height:auto;min-width:720px}.figure-wrap{overflow-x:auto}figcaption{margin-top:9px}a{color:#165a8a;text-decoration-thickness:1px;text-underline-offset:2px}code{font:13px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere}.table-wrap{overflow:auto;margin:14px 0}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:13px}th{background:#eef3f7;text-align:left;font-weight:600;color:#314b5d}th,td{padding:9px 11px;border-bottom:1px solid var(--line)}td.num{text-align:right}tbody tr:nth-child(even){background:#fafbfd}.policy th:nth-child(5),.policy td:nth-child(5),.policy th:nth-child(11),.policy td:nth-child(11){border-left:2px solid #ccd7df}.policy .group th{background:#e4edf4;text-align:center}.controls{display:flex;align-items:center;gap:15px;flex-wrap:wrap;padding:16px;background:#f2f6fa;border:1px solid var(--line);border-radius:6px}.controls input{accent-color:var(--blue)}button{background:white;border:1px solid #9eafbd;padding:7px 12px;border-radius:4px;color:var(--ink);font:inherit;cursor:pointer}.controls label{font-size:14px;font-weight:600}.two{display:grid;grid-template-columns:1fr 1fr;gap:26px}.pill{font-size:12px;display:inline-block;padding:2px 9px;border-radius:15px;background:#edf1f5;color:var(--muted)}details{margin:18px 0}summary{cursor:pointer;font-weight:600}.source-list{display:grid;gap:13px}.source{padding:13px 15px;background:#f6f8fa;border:1px solid var(--line);border-radius:5px}.source code{display:block;font-size:11px}.source a{font-size:13px;margin-right:14px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f8fa;padding:15px;font-size:12px}footer{font-size:13px;color:var(--muted);margin:28px 0}.status{font-weight:700;color:#8b431f}.sr-only{position:absolute;clip:rect(1px,1px,1px,1px);width:1px;height:1px;overflow:hidden}[hidden]{display:none!important}
@media(max-width:850px){main{padding:24px 14px 45px}section{padding:20px}.cards{grid-template-columns:repeat(2,1fr)}.two{grid-template-columns:1fr}}
@media print{body{background:white}main{padding:0;max-width:none}section,.card{break-inside:avoid;border-radius:0}figure svg{min-width:0}.controls{display:none}a{color:inherit}.table-wrap{overflow:visible}.policy{font-size:8px}.policy td,.policy th{padding:4px 3px}details:not([open])>*{display:block}.source-list{font-size:10px}footer{margin:12px 0}}
"""


def html_report(data, sources, figures):
    primary, model, report, contract = data["primary"], data["model"], data["selective"], data["contract"]
    row = primary["rows"][model]
    n, cal_n, eval_n = row["test_problems"], report["calibration_problems"], report["evaluation_problems"]
    selected, family = report["selected_policy_id"], contract["policies"]
    feasible = sum(r["feasible"] for r in report["calibration"].values())
    lower_upper = min(r["conditional_risk_upper"] for r in report["calibration"].values())
    title = "PRLM · MATH-500 evidence report"
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
             '<meta name="description" content="Retained CPU MATH-500 results, calibrated abstention replay, exact source hashes, and separate compute reservations.">',
             f'<title>{title}</title><style>{STYLE}</style></head><body><main>',
             '<header><div class="eyebrow">Retained experimental evidence</div><h1>PRLM · MATH-500</h1>',
             '<p class="lead">CPU primary results and an exploratory replay of selective answer policies. Every value below is generated from retained, hash-checked evidence.</p></header>',
             '<div class="cards">']
    cards = [(str(primary["problems"][model]), "Primary problems generated"), (str(n), "Original held-out problems"),
             (f'{100 * row["M1_vs_floor"]["diff"]:+.1f} pp', "Override minus strongest floor"),
             ("None" if selected is None else selected, "Frozen selective-policy selection")]
    for value, label in cards:
        parts.append(f'<div class="card"><div class="number">{esc(value)}</div><div class="label">{esc(label)}</div></div>')
    parts.append('</div>')
    campaign = data["campaign"]
    if campaign and campaign["all_production_canceled"]:
        suffix = "No fresh GPU benchmark result is attached." if not data["gpu"] else "Any attached score summaries remain separately sourced below."
        parts.append(f'<div class="note negative"><strong>Recorded GPU production: {campaign["production_canceled"]} / {campaign["production_jobs"]} jobs CANCELED.</strong> See the retained provider states and artifact record below. {suffix}</div>')
    parts += ['<section id="primary"><h2>1. Original primary evaluation</h2>',
              f'<p>The original contract uses {primary["problems"][model] - n} even-index problems for development and {n} odd-index problems for held-out evaluation. The original frozen choices and reported outcomes are preserved.</p>',
              f'<div class="note negative"><strong>Certified override: {percentage(row["accuracy"]["decoder"])} versus {percentage(row["accuracy"]["floor"])} for the strongest floor.</strong> The paired difference is {100 * row["M1_vs_floor"]["diff"]:+.1f} percentage points; exact two-sided McNemar p = {row["M1_vs_floor"]["p"]:.5f}. The retained verdict is <strong>{esc(row["M1_vs_floor"]["verdict"])}</strong>.</div>',
              '<figure><div class="figure-wrap">' + figures["math_primary_accuracy.svg"] + '</div><figcaption>Figure 1. All accuracies use the original held-out denominator. The strongest floor is a comparison ceiling chosen on TEST. It is not a new deployment choice. <a href="math_primary_accuracy.svg" download>Download standalone SVG</a>.</figcaption></figure>']
    parts.append(table(["Method", "Correct / all held-out", "Accuracy", "Role"],
                       [[r["method"], f'{r["correct"]} / {r["problems"]}' if r["correct"] is not None else "Not recoverable from rounded summary",
                         percentage(r["accuracy"]), r["role"]] for r in data["primary_methods"]]))
    parts += [f'<p class="small">Same-run controls: {primary["replay_control"][model]["identical"]} / {primary["replay_control"][model]["comparisons"]} identical recorded greedy replay paths; {primary["alignment_control"]["below_0.99"]} of {primary["alignment_control"]["greedy_paths"]} greedy paths below 0.99 confidence alignment. These observations do not establish cross-hardware determinism or prove mathematical correctness.</p>',
              '<h3>Original contract coverage</h3>']
    parts.append(table(["Model", "Observed", "Required", "Missing", "Unexpected"],
                       [[repo, r["observed"], r["expected"], len(r["missing_ids"]), len(r["unexpected_ids"])]
                        for repo, r in primary["coverage"]["groups"].items()]))
    parts += [f'<p><strong>Full-contract completion: {str(primary["complete"]).lower()}.</strong> This report retains the primary cohort separately from any secondary CPU or GPU cohort.</p></section>',
              '<section id="selection"><h2>2. Selective replay and calibration gate</h2>',
              f'<div class="note"><strong class="status">Frozen selected policy: {esc("None / null" if selected is None else selected)}.</strong> {esc(report["operational_result"])}</div>',
              f'<p>The selective replay reuses the original {n} odd-index problems: {cal_n} with index mod 4 = 1 calibrate the fixed family, and {eval_n} with index mod 4 = 3 evaluate it. The original {report["training_problems_reserved"]} even-index problems remain reserved and unused for this replay. This is <strong>reused-benchmark exploratory analysis</strong>, not fresh external confirmation.</p>',
              f'<p>There are {len(family)} declared policies. Calibration uses {esc(data["selection"]["bound"])} with family failure probability {percentage(contract["family_failure_probability"], 0)}. <strong>{feasible} / {len(family)} policies qualify</strong> for the {percentage(contract["risk_limit"], 0)} conditional-error target. The smallest recorded upper bound is {percentage(lower_upper, 2)}.</p>',
              '<p class="small">Coverage = accepted / all problems. Conditional error = wrong / accepted answers. Correct-overall = correct accepted answers / all problems. A low conditional error on a small accepted subset is not the same measure as high overall accuracy. Bounds rely on the assumptions retained in the contract; IID and training-contamination assumptions are not established.</p>',
              '<figure><div class="figure-wrap">' + figures["selective_risk_coverage.svg"] + '</div><figcaption>Figure 2. Calibration and evaluation are distinct populations. All policy points are retained; coincident rates can overlap. Marker area represents mean replayed generated-token cost, including work on abstentions. Grey evaluation diamonds show the fixed baselines at their actual coverage. <a href="selective_risk_coverage.svg" download>Download standalone SVG</a>.</figcaption></figure>',
              '<h3>All declared policies</h3><p>The table follows declaration order. Evaluation columns are analysis only and cannot select or retune a deployment policy.</p>',
              f'<div class="controls"><label for="budget-filter">Display declared token caps ≤ <output id="budget-value">{max(p["budget"] for p in family):,}</output></label><input id="budget-filter" type="range" min="0" max="{max(p["budget"] for p in family)}" step="1" value="{max(p["budget"] for p in family)}"><button id="reset-filter" type="button">Show all</button><span id="shown-count" class="small" aria-live="polite">{len(family)} / {len(family)} policies displayed</span></div>',
              f'<p class="small">Display controls only. Frozen selection remains <strong>{esc("None" if selected is None else selected)}</strong>; filtering does not recompute selection, thresholds, confidence bounds, or policy rankings.</p>',
              '<div class="table-wrap"><table class="policy" id="policy-table"><caption class="sr-only">All fixed policies, calibration metrics, and separate exploratory evaluation metrics</caption><thead>',
              f'<tr class="group"><th colspan="4">Declared policy</th><th colspan="6">Calibration · {cal_n} problems</th><th colspan="5">Evaluation analysis · {eval_n} problems</th></tr>',
              '<tr>' + ''.join('<th scope="col">' + esc(h) + '</th>' for h in
                              ["Policy ID", "Cap", "Votes", "Share", "Accept / errors", "Coverage", "Error", "Upper error", "Mean tokens", "Qualifies", "Accept / errors", "Coverage", "Error", "Correct / all", "Mean tokens"]) + '</tr></thead><tbody>']
    for p in family:
        c, e = report["calibration"][p["policy_id"]], report["evaluation_analysis_selection_prohibited"][p["policy_id"]]
        cells = [p["policy_id"], f'{p["budget"]:,}', p["min_votes"], p["min_share"],
                 f'{c["accepted"]} / {c["errors"]}', percentage(c["coverage"]), percentage(c["conditional_risk"], 2),
                 percentage(c["conditional_risk_upper"], 2), decimal_text(c["mean_cost"]), "Yes" if c["feasible"] else "No",
                 f'{e["accepted"]} / {e["errors"]}', percentage(e["coverage"]), percentage(e["conditional_risk"], 2),
                 f'{e["accepted"] - e["errors"]} / {eval_n} ({percentage(e["correct_overall"])})', decimal_text(e["mean_cost"])]
        parts.append(f'<tr data-cap="{p["budget"]}">' + ''.join('<td>' + esc(v) + '</td>' for v in cells) + '</tr>')
    parts += ['</tbody></table></div><p class="small">“Accept / errors” gives the accepted-answer count followed by the wrong-answer count. Exact numeric values are retained in <a href="selective_policies.csv" download>the CSV</a> and embedded source downloads.</p>',
              '<h3>Fixed baselines on the same selective evaluation population</h3>']
    parts.append(table(["Baseline", "Accepted / all", "Coverage", "Correct / all", "Conditional error", "Mean tokens", "Risk calibrated"],
                       [[name, f'{r["accepted"]} / {r["problems"]}', percentage(r["coverage"]),
                         f'{r["correct"]} / {r["problems"]} ({percentage(r["correct_overall"])})',
                         percentage(r["conditional_risk"], 2), decimal_text(r["mean_cost"]), "Yes" if r["risk_calibrated"] else "No"]
                        for name, r in report["fixed_evaluation_baselines"].items()]))
    parts += ['<p class="small">Greedy baseline coverage is derived from successful answer extraction. It is not assumed to be 100%. Baseline statistics here use the selective evaluation subset and must not be compared as if they used Figure 1’s full original holdout.</p></section>',
              '<section id="cost"><h2>3. Replay costs and billing reservations</h2><div class="two"><div><h3>Recorded-trace replay</h3>',
              f'<p><strong>{report["actual_new_model_generations"]} new model generations</strong> were used for the selective replay.</p><p>{esc(report["cost_scope"])}</p>',
              f'<p class="small">Each action reserves the declared maximum of {contract["worst_case_action_tokens"]} generated tokens before execution. Mean token cost includes work spent on rejected examples; it excludes prompt processing, wall time, checker execution, and dollar billing.</p></div><div><h3>Hugging Face ledger snapshot</h3>']
    billing = data["budget"]
    if billing is None:
        parts.append('<p>No billing ledger was supplied. This report makes no claim about actual charges or outstanding reservations.</p>')
    else:
        measured = "Not reported" if billing["known_actual_usd"] is None else "$" + billing["known_actual_usd"]
        parts += [f'<p>Authorized cap: <strong>${esc(billing["cap_usd"])}</strong><br>Reservation ceilings: <strong>${esc(billing["total_ceiling_usd"])}</strong><br>Documented actual charges: <strong>{esc(measured)}</strong><br>Conservative exposure: <strong>${esc(billing["conservative_exposure_usd"])}</strong><br>Unreserved headroom: <strong>${esc(billing["unreserved_headroom_usd"])}</strong></p>',
                  f'<p class="small">Actual charges are recorded for {billing["measured_jobs"]} of {billing["jobs"]} jobs. Unsettled jobs retain their full reserved ceilings. Reservation amounts are spending bounds, not measured expenditure or demonstrated savings.</p>']
    parts.append('</div></div>')
    if billing:
        parts.append(table(["Reservation", "Job ID", "Timeout, minutes", "Ceiling USD", "Recorded actual USD"],
                           [[r["reservation"], r["job_id"] or "Unbound", decimal_text(r["timeout_seconds"] / 60),
                             r["ceiling_usd"], "Not reported" if r["actual_usd"] is None else r["actual_usd"]] for r in billing["rows"]]))
    parts += ['</section><section id="gpu"><h2>4. GPU execution status and results</h2>']
    if campaign:
        if campaign["all_production_canceled"]:
            parts.append(f'<div class="note negative"><strong>All {campaign["production_jobs"]} recorded production jobs were CANCELED.</strong> This is a terminal provider state, not a pending benchmark result.</div>')
        for statement in campaign["artifact_statements_from_plan"]:
            parts.append(f'<p><strong>Artifact record from the campaign plan:</strong> {esc(statement)}</p>')
        parts.append(table(["Role", "Benchmark", "Model", "Planned problems", "Provider state", "Provider reason", "Job ID"],
                           [[r["role"], r["bench"] or "All declared", r["model"] or "All declared",
                             r["planned_problems"] if r["planned_problems"] is not None else
                             ("Smoke limit " + r["limit"] if r["limit"] is not None else "Not recorded"),
                             r["stage"], r["provider_reason"] or "Not supplied", r["job_id"]] for r in campaign["rows"]]))
        smoke = [r for r in campaign["rows"] if r["role"] == "smoke"]
        if smoke:
            parts.append('<p class="small">The separately listed smoke job checks a limited sample of the pipeline. Its completion is separate from full-cohort generation and evaluation.</p>')
        if campaign["production_canceled"]:
            missing_reasons = sum(r["role"] == "production" and r["stage"] in ("CANCELED", "CANCELLED") and
                                  r["provider_reason"] is None for r in campaign["rows"])
            parts.append(f'<p class="small">The provider supplies no reason for {missing_reasons} of the {campaign["production_canceled"]} canceled production jobs. These records do not establish cancellation cause, account balance, or actual charges. Billing reservations remain separately reported above.</p>')
    if not data["gpu"]:
        parts.append('<p><strong>No fresh production GPU benchmark result is attached to this report.</strong> No canceled run is treated as a completed cohort or assigned a benchmark score. CPU observations above remain separate.</p>')
    for item in data["gpu"]:
        gpu = item["summary"]
        parts += [f'<h3>{esc(item["source"])}</h3><p class="small">Supplied summary flags: complete = {esc(gpu.get("complete"))}; controls_pass = {esc(gpu.get("controls_pass"))}. These flags are reported from the file; the renderer does not independently validate GPU campaign provenance.</p>']
        parts.append(table(["Model", "Generated", "Evaluated", "Override", "Frozen base", "Floor", "Search 16", "Paired verdict"],
                           [[repo, gpu["problems"].get(repo), r["test_problems"], percentage(r["accuracy"]["decoder"]),
                             percentage(r["accuracy"]["decoder_base"]), percentage(r["accuracy"]["floor"]),
                             percentage(r["accuracy"]["search_16"]), r["M1_vs_floor"]["verdict"]] for repo, r in gpu["rows"].items()]))
    parts += ['</section><section id="sources"><h2>5. Provenance and reproducibility</h2>',
              f'<p>Primary generation: <a href="{esc(data["primary_manifest"]["source_run_url"])}">GitHub Actions run {data["primary_manifest"]["source_run_id"]}</a>. Model revision <code>{esc(contract["model_revision"])}</code>; dataset SHA-256 <code>{esc(contract["dataset_sha256"])}</code>.</p>',
              '<p>The renderer checks primary-summary and selective-source hashes, cross-file cohort identity, split disjointness, frozen selection, population counts, and acceptance/error/cost arithmetic. It reads existing judgments and does not regrade mathematical answers. The original full-500 scorer can be rerun with the immutable snapshot command below.</p>',
              '<pre>python harness/reproduce_math_snapshot.py\npython harness/render_math_report.py\n# Attach a retained GPU MATH summary when available:\npython harness/render_math_report.py --gpu-summary path/to/MATH.json</pre>',
              f'<p class="small">Selective audit: decisions recounted = {data["audit"]["decisions_recounted"]}; selection frozen before evaluation = {str(data["audit"]["selection_frozen_before_evaluation"]).lower()}; mathematical judgments independently recomputed by that audit = {str(data["audit"]["math_judgments_independently_recomputed"]).lower()}.</p>',
              '<details open><summary>Exact source files and SHA-256 hashes</summary><p class="small">Embedded downloads retain each source’s original bytes. The report remains readable without the repository or a network connection.</p><div class="source-list">']
    for label, source in sources.items.items():
        mime = "application/json" if source["filename"].endswith(".json") else "text/plain"
        uri = f'data:{mime};base64,' + base64.b64encode(source["data"]).decode("ascii")
        parts.append(f'<div class="source"><strong>{esc(source["path"])}</strong><code>SHA-256 {source["sha256"]}</code><a href="{esc(source["href"])}">Repository file</a><a href="{uri}" download="{esc(source["filename"])}">Download embedded source</a><span class="small">{source["bytes"]:,} bytes</span></div>')
    parts += ['</div></details><p><a href="primary_accuracy.csv" download>Primary CSV</a> · <a href="selective_policies.csv" download>Policy CSV</a> · <a href="fixed_baselines.csv" download>Baseline CSV</a> · <a href="report_data.json" download>Machine-readable report data</a> · <a href="RENDER_MANIFEST.json">Output hashes</a></p>',
              f'<p class="small">{esc(report["statistical_scope"])}</p></section>',
              '<footer>Generated from retained observations with Python’s standard library. Figures, styles, display controls, and source downloads are embedded; no external font, script, chart service, or model endpoint is used.</footer></main>',
              """<script>
const filter=document.getElementById('budget-filter'),value=document.getElementById('budget-value'),rows=[...document.querySelectorAll('#policy-table tbody tr')],shown=document.getElementById('shown-count');
function display(){let count=0;for(const row of rows){row.hidden=Number(row.dataset.cap)>Number(filter.value);if(!row.hidden)count++;}value.textContent=Number(filter.value).toLocaleString();shown.textContent=count+' / '+rows.length+' policies displayed';}
filter.addEventListener('input',display);document.getElementById('reset-filter').addEventListener('click',()=>{filter.value=filter.max;display();});
</script></body></html>"""]
    return "\n".join(parts)


def render(args):
    args.outdir.mkdir(parents=True, exist_ok=True)
    sources = Sources(args.outdir)
    data = load_inputs(args, sources)
    figures = {"math_primary_accuracy.svg": accuracy_svg(data), "selective_risk_coverage.svg": selective_svg(data)}
    files = dict(figures)
    files["prlm_math_report.html"] = html_report(data, sources, figures)
    files["report_data.json"] = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    files["primary_accuracy.csv"] = csv_string(["method", "correct", "problems", "accuracy", "role"],
                [[r[k] for k in ("method", "correct", "problems", "accuracy", "role")] for r in data["primary_methods"]])
    observations = []
    for setting in data["contract"]["policies"]:
        for split, field in (("calibration", "calibration"), ("evaluation_analysis_only", "evaluation_analysis_selection_prohibited")):
            r = data["selective"][field][setting["policy_id"]]
            observations.append([setting["policy_id"], setting["budget"], setting["min_votes"], setting["min_share"], split,
                                 r["problems"], r["accepted"], r["errors"], r["coverage"], r["conditional_risk"],
                                 r.get("conditional_risk_upper"), r.get("feasible"), r["correct_overall"], r["total_cost"], r["mean_cost"]])
    files["selective_policies.csv"] = csv_string(["policy_id", "declared_token_cap", "min_votes", "min_share", "split",
                "problems", "accepted", "errors", "coverage", "conditional_error", "calibration_upper_error", "calibration_feasible",
                "correct_overall", "total_generated_tokens", "mean_generated_tokens"], observations)
    files["fixed_baselines.csv"] = csv_string(["baseline", "problems", "accepted", "correct", "coverage", "conditional_error", "correct_overall", "mean_generated_tokens", "risk_calibrated"],
                [[name] + [r[k] for k in ("problems", "accepted", "correct", "coverage", "conditional_risk", "correct_overall", "mean_cost", "risk_calibrated")]
                 for name, r in data["selective"]["fixed_evaluation_baselines"].items()])
    files["README.md"] = """# MATH evidence report

Open `prlm_math_report.html` for the complete offline report. The HTML embeds
both SVG figures and exact downloadable source bytes. The SVG files are
standalone vector figures suitable for export. CSVs and `report_data.json`
retain machine-readable values; `RENDER_MANIFEST.json` binds sources and outputs.

Regenerate from the repository root with Python's standard library:

```sh
python harness/render_math_report.py
# Optional, only after retaining a GPU value_math MATH summary:
python harness/render_math_report.py --gpu-summary path/to/MATH.json
```

The original primary accuracy panel uses the original 250-problem holdout.
Selective replay uses separate 125-problem calibration and evaluation subsets
of that holdout. Display filters cannot select a policy. Billing reservations,
recorded actual charges, and replayed generated-token costs remain distinct.
The report adds no model runs, new mathematical judgments, or new policy choice.
When present, `CAMPAIGN_PLAN.json` and the retained provider snapshot are also
hashed and embedded. The renderer prefers `PROVIDER_FINAL.json`, then
`PROVIDER_STATE.json`, then `PROVIDER_INITIAL.json`; `--provider-state PATH`
overrides discovery. Canceled production jobs remain explicitly canceled.
Provider stage, artifact receipt, and actual billing are separate observations;
the renderer infers neither a cancellation cause nor an account balance.
"""
    output_hashes = {}
    for name, text in files.items():
        encoded = text.encode("utf-8")
        (args.outdir / name).write_bytes(encoded)
        output_hashes[name] = {"sha256": sha(encoded), "bytes": len(encoded)}
    receipt = {"schema": "prlm.math.render.manifest.v1", "source_files": sources.records(), "output_files": output_hashes,
               "policy_selection_performed": False, "model_computation_performed": False,
               "mathematical_judgments_recomputed": False, "selected_policy_id": data["selective"]["selected_policy_id"]}
    (args.outdir / "RENDER_MANIFEST.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=PRIMARY)
    parser.add_argument("--selective", type=Path, default=SELECTIVE)
    parser.add_argument("--budget", type=Path, default=BUDGET)
    parser.add_argument("--no-budget", action="store_true")
    parser.add_argument("--campaign-plan", type=Path, default=CAMPAIGN)
    parser.add_argument("--provider-state", type=Path, help="retained HF inspect response or list; otherwise discover a local final snapshot")
    parser.add_argument("--gpu-summary", type=Path, action="append", default=[])
    parser.add_argument("--outdir", type=Path, default=OUT)
    args = parser.parse_args(argv)
    receipt = render(args)
    print(json.dumps({"output": str(args.outdir), "files": len(receipt["output_files"]) + 1,
                      "selected_policy_id": receipt["selected_policy_id"], "source_files": len(receipt["source_files"])}, sort_keys=True))


if __name__ == "__main__":
    main()
