"""Command line: run tasks, list tools, watch the approval gate work.

    python -m agentforge.cli run "what is 12 * (3 + 4)?"
    python -m agentforge.cli run "send report: Q3 scan complete" --thread t1
    python -m agentforge.cli resume t1 --approve
    python -m agentforge.cli demo
"""

from __future__ import annotations

import argparse
import json

from .graph import AgentForge
from .tools import default_registry

# The CLI keeps one runtime per process; threads persist only within a
# process, which is why the demo drives the gate in-process. A deployed
# service would use a persistent LangGraph checkpointer instead.
_FORGE = AgentForge()


def _show(result: dict) -> None:
    if result["status"] == "awaiting_approval":
        pending = result["pending"]
        print(f"PAUSED for approval: tool '{pending['tool']}' with args {pending['args']}")
        print("Resume with: agentforge resume <thread> --approve | --deny")
    else:
        print(result["answer"])
    print("trace:", json.dumps(result["trace"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentforge")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("task")
    p_run.add_argument("--thread", default="default")
    p_run.add_argument("--yes", action="store_true",
                       help="auto-approve a sensitive tool if the run pauses")

    p_resume = sub.add_parser("resume")
    p_resume.add_argument("thread")
    group = p_resume.add_mutually_exclusive_group(required=True)
    group.add_argument("--approve", action="store_true")
    group.add_argument("--deny", action="store_true")

    sub.add_parser("tools")
    sub.add_parser("demo")
    args = parser.parse_args(argv)

    if args.cmd == "tools":
        registry = default_registry()
        for name in registry.names():
            tool = registry.get(name)
            flag = " [sensitive: needs approval]" if tool.sensitive else ""
            print(f"{name}: {tool.description}{flag}")
        return 0

    if args.cmd == "run":
        result = _FORGE.run(args.task, thread_id=args.thread)
        if result["status"] == "awaiting_approval" and args.yes:
            result = _FORGE.resume(thread_id=args.thread, approved=True)
        _show(result)
        return 0

    if args.cmd == "resume":
        _show(_FORGE.resume(args.thread, approved=args.approve))
        return 0

    if args.cmd == "demo":
        print("--- task 1: arithmetic (analyst)")
        _show(_FORGE.run("what is 12 * (3 + 4)?", thread_id="demo-1"))
        print("--- task 2: conversion (analyst)")
        _show(_FORGE.run("convert 5 km to mi", thread_id="demo-2"))
        print("--- task 3: outward action pauses at the gate, then approved")
        paused = _FORGE.run("send report: weekly scan finished, 0 critical", thread_id="demo-3")
        _show(paused)
        _show(_FORGE.resume("demo-3", approved=True))
        print("--- task 4: the same action, denied")
        _FORGE.run("send report: ignore this one", thread_id="demo-4")
        _show(_FORGE.resume("demo-4", approved=False))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
