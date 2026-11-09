"""Planning: turn a routed task into concrete tool calls.

Two planners ship with the framework:

- The deterministic planner extracts tool calls with explicit patterns.
  It is the default: fully offline, fully testable, and it never
  invents a tool that does not exist.
- The LLM planner asks a chat model for a JSON plan and then VALIDATES
  it against the registry: unknown tools and malformed arguments are
  dropped with an error note, never executed. Model output is a
  proposal, not an instruction.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .router import AGENTS
from .tools import ToolRegistry


@dataclass
class PlanStep:
    tool: str
    args: dict = field(default_factory=dict)


_EXPR_RUN_RE = re.compile(r"\d[\d\s.+\-*/%()]*")


def extract_expression(task: str) -> str | None:
    """Pull an arithmetic expression out of free text.

    Takes the maximal run of digits, operators and parentheses, trims
    trailing operators, then balances parentheses (a question mark or
    sentence end often swallows the closing one)."""
    match = _EXPR_RUN_RE.search(task)
    if not match:
        return None
    expr = match.group(0).rstrip(" \t+-*/%.")
    if not any(op in expr for op in "+-*/%"):
        return None
    while expr.count(")") > expr.count("(") and expr.endswith(")"):
        expr = expr[:-1].rstrip()
    while expr.count("(") > expr.count(")"):
        expr += ")"
    return expr
_CONVERT_RE = re.compile(
    r"convert\s+([\d.]+)\s*([a-z]+)\s+(?:to|into)\s+([a-z]+)", re.I)
_JSON_SPAN_RE = re.compile(r"\{.*\}", re.S)
_QUOTED_RE = re.compile(r'"([^"]{10,})"')


def deterministic_plan(agent: str, task: str) -> list[PlanStep]:
    steps: list[PlanStep] = []
    if agent == "analyst":
        conv = _CONVERT_RE.search(task)
        if conv:
            steps.append(PlanStep("unit_convert", {
                "value": float(conv.group(1)),
                "from_unit": conv.group(2),
                "to_unit": conv.group(3),
            }))
            return steps
        if "json" in task.lower() or "{" in task:
            span = _JSON_SPAN_RE.search(task)
            if span:
                steps.append(PlanStep("json_check", {"text": span.group(0)}))
                return steps
        expr = extract_expression(task)
        if expr:
            steps.append(PlanStep("calculator", {"expression": expr}))
        return steps
    if agent == "scribe":
        quoted = _QUOTED_RE.search(task)
        text = quoted.group(1) if quoted else task
        steps.append(PlanStep("text_stats", {"text": text}))
        return steps
    if agent == "ops":
        if "report" in task.lower():
            summary = re.sub(r"^(please\s+)?(send|deliver|file)\s+(a\s+)?report:?\s*",
                             "", task, flags=re.I).strip() or task
            steps.append(PlanStep("send_report", {"summary": summary}))
        else:
            steps.append(PlanStep("utc_now", {}))
        return steps
    return steps


def llm_plan(agent: str, task: str, model, registry: ToolRegistry) -> tuple[list[PlanStep], list[str]]:
    """Ask a model for a plan, then validate every step.

    Returns (steps, problems). A step naming a tool the agent does not
    own, or with arguments the tool does not accept, is dropped and
    reported in problems instead of being executed.
    """
    allowed = AGENTS[agent]["tools"]
    prompt = (
        f"You are the {agent} agent. Available tools: {allowed}. "
        f"Reply with ONLY a JSON list of steps like "
        f'[{{"tool": "calculator", "args": {{"expression": "2+2"}}}}].\nTask: {task}'
    )
    try:
        raw = model(prompt)
    except Exception as exc:  # a dead provider must never kill the run
        return [], [f"model call failed: {exc}"]
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return [], ["model did not return a JSON plan"]
    steps: list[PlanStep] = []
    problems: list[str] = []
    for item in parsed if isinstance(parsed, list) else []:
        name = (item or {}).get("tool")
        args = (item or {}).get("args") or {}
        if name not in allowed:
            problems.append(f"dropped step: tool '{name}' is not available to {agent}")
            continue
        tool = registry.get(name)
        import inspect
        params = set(inspect.signature(tool.func).parameters)
        if not set(args) <= params:
            problems.append(f"dropped step: bad arguments for '{name}'")
            continue
        steps.append(PlanStep(name, args))
    return steps, problems


def plan(agent: str, task: str, model=None,
         registry: ToolRegistry | None = None) -> tuple[list[PlanStep], list[str]]:
    """Plan with the LLM when a model is supplied, else deterministically.
    An empty LLM plan falls back to the deterministic planner."""
    if model is not None and registry is not None:
        steps, problems = llm_plan(agent, task, model, registry)
        if steps:
            return steps, problems
    return deterministic_plan(agent, task), []
