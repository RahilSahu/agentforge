"""Supervisor routing: which specialist agent gets the task.

The default router is deterministic rules, so routing is testable and
behaves identically offline. When a chat model is supplied, it may
choose instead; its choice is validated against the known agents and
any failure falls back to the rules. A framework that routes by vibes
in production is a framework you cannot debug.
"""

from __future__ import annotations

import re

AGENTS: dict[str, dict] = {
    "analyst": {
        "tools": ["calculator", "unit_convert", "json_check"],
        "blurb": "numbers, conversions and data validation",
    },
    "scribe": {
        "tools": ["text_stats"],
        "blurb": "text measurement and analysis",
    },
    "ops": {
        "tools": ["utc_now", "send_report"],
        "blurb": "time lookups and outward actions",
    },
}

_CALC_RE = re.compile(r"\d\s*[-+*/%]\s*\d")
_CONVERT_RE = re.compile(r"\bconvert\b", re.I)
_TEXT_RE = re.compile(r"\b(word count|count (the )?words|how many words|analyse (this )?text|analyze (this )?text)\b", re.I)
_TIME_RE = re.compile(r"\b(time|date|today|now)\b", re.I)
_REPORT_RE = re.compile(r"\b(send|deliver|file)\b.*\breport\b|\breport\b.*\b(send|deliver|file)\b", re.I)
_JSON_RE = re.compile(r"\b(valid|validate|check)\b.*\bjson\b|\{.*\}", re.I | re.S)


def classify(task: str) -> str:
    """Rule-based routing. Order matters: specific intents first."""
    if _REPORT_RE.search(task):
        return "ops"
    if _CONVERT_RE.search(task) or _CALC_RE.search(task):
        return "analyst"
    if _TEXT_RE.search(task):
        return "scribe"
    if _JSON_RE.search(task):
        return "analyst"
    if _TIME_RE.search(task):
        return "ops"
    return "analyst"


def route(task: str, model=None) -> tuple[str, str]:
    """Return (agent, how) where how is 'llm' or 'rules'.

    With a model, ask it to pick from the agent list. Validate the
    answer; on any doubt, use the deterministic router.
    """
    if model is not None:
        try:
            names = ", ".join(f"{name} ({spec['blurb']})" for name, spec in AGENTS.items())
            reply = model(f"Pick exactly one agent for this task. Agents: {names}. "
                          f"Reply with only the agent name.\nTask: {task}")
            choice = str(reply).strip().lower()
            if choice in AGENTS:
                return choice, "llm"
        except Exception:
            pass
    return classify(task), "rules"
