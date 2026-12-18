"""A persistent decision workbook: initialize, propose once, revise, inspect.

The two bundled templates use independent exact checkers. --fixture explicitly
uses an authored program; --model uses the existing GPU LM adapter. The SDK
supports other contracts through separately registered trusted checkers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import uuid

import executable_work as W
import executable_work_examples as X
import incremental_runtime as R
from incremental_journal import Journal


def _event(label):
    return "workbook/" + label + "/" + uuid.uuid4().hex


def _configuration(journal):
    return journal.checkout("live").demand("workbook/template").value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path, help="persistent SQLite workbook")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("--template", choices=sorted(X.REFERENCES), required=True)
    init.add_argument("--token-budget", type=int, default=4096)
    answer = commands.add_parser("answer")
    backend = answer.add_mutually_exclusive_group()
    backend.add_argument("--fixture", action="store_true", help="use an authored deterministic program; no model call")
    backend.add_argument("--model", help="Hugging Face model for existing gpu_gen.LM.hub, requires GPU")
    answer.add_argument("--max-new", type=int, default=1024)
    answer.add_argument("--context-window", type=int, default=16384)
    update = commands.add_parser("update")
    update.add_argument("--values", required=True, help="JSON object of logical input names and exact values")
    remove = commands.add_parser("remove")
    remove.add_argument("names", nargs="+")
    permission = commands.add_parser("permission")
    choice = permission.add_mutually_exclusive_group(required=True)
    choice.add_argument("--allow", action="store_true")
    choice.add_argument("--deny", action="store_true")
    commands.add_parser("show")
    commands.add_parser("inspect", help="full executable answer and provenance record")
    commands.add_parser("publish")
    commands.add_parser("audit")
    args = parser.parse_args(argv)

    if args.command == "init":
        if args.db.exists():
            parser.error("workbook already exists; use show or update")
        if args.token_budget < 0:
            parser.error("nonnegative token budget required")
        registry = X.registry()
        journal = Journal(args.db, registry)
        contract = X.task_contract(args.template)
        facts = {contract["inputs"][key]: value for key, value in X.initial_values(args.template).items()}
        facts.update({"workbook/template": args.template, "permission/" + args.template: True})
        journal.create("live", _event("create"), R.Runtime(facts, {}, registry, scope="workbook"))
        work = W.Work(journal, "live")
        work.bridge.actuator.configure(_event("resources"), {
            "generated_tokens": args.token_budget, X.COST_UNIT: 1000})
        work.configure(_event("contract"), args.template, contract)
    else:
        if not args.db.is_file():
            parser.error("workbook does not exist; run init first")
        journal = Journal(args.db, X.registry())
        work = W.Work(journal, "live")

    task = _configuration(journal)
    contract = journal.checkout("live").demand(work.key("contract", task)).value
    if args.command in ("update", "remove", "permission"):
        updates, remove = {}, []
        if args.command == "update":
            try:
                values = json.loads(args.values)
                R.canonical(values)
            except (ValueError, TypeError) as exc:
                parser.error("invalid exact JSON values: " + str(exc))
            if type(values) is not dict or not set(values) <= set(contract["inputs"]):
                parser.error("values must name only declared task inputs")
            updates = {contract["inputs"][name]: value for name, value in values.items()}
        elif args.command == "remove":
            if not set(args.names) <= set(contract["inputs"]):
                parser.error("remove names must be declared task inputs")
            remove = [contract["inputs"][name] for name in args.names]
        else:
            updates = {"permission/" + task: args.allow}
        journal.commit("live", _event(args.command), expected_head=journal.head("live").event_id,
                       updates=updates, remove=remove)
    elif args.command == "answer":
        provider = None
        # Avoid loading a model for work whose current executable is sufficient.
        if work.current(task).value["status"] == "needs_model":
            if args.fixture:
                program = X.procurement_program() if task == "procurement" else X.scheduling_program()
                provider = X.FixtureProgramProvider(task, program)
            elif args.model:
                from executable_work_provider import LMProvider
                from gpu_gen import LM
                provider = LMProvider(LM.hub(args.model, "bfloat16"), max_new=args.max_new,
                                      context_window=args.context_window)
        work.answer(task, provider)
    elif args.command == "publish":
        work.publish(_event("publish"), task)
    elif args.command == "audit":
        result = journal.audit_storage()
        result["replay_equal"] = journal.replay("live").export() == journal.checkout("live").export()
        print(json.dumps(result, sort_keys=True, indent=2))
        return 0

    receipt = work.current(task)
    value = receipt.value
    shown = value if args.command == "inspect" else {key: value[key] for key in ("status", "answer", "reasons")}
    print(json.dumps({"task": task, "revision": receipt.revision, "result": shown,
                      "resources": work.bridge.actuator.status()["resources"],
                      "provider_pending": work.pending(task) is not None}, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
