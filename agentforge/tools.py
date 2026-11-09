"""Tool registry and built-in tools.

A tool is a plain function plus metadata. Tools marked ``sensitive``
represent outward or irreversible actions; the graph pauses for human
approval before running them (see graph.py). Every built-in tool is
safe to run offline and none of them touches the network or the disk.
"""

from __future__ import annotations

import ast
import json
import operator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., str]
    sensitive: bool = False

    def call(self, **kwargs) -> str:
        return str(self.func(**kwargs))


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def for_agent(self, names: list[str]) -> list[Tool]:
        return [self._tools[n] for n in names if n in self._tools]


# ---------------------------------------------------------------------------
# Safe arithmetic: an AST walker, never eval(). Only numeric literals and
# arithmetic operators are allowed; names, calls and attributes are refused.
# ---------------------------------------------------------------------------

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
        return _UNOPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"disallowed expression element: {type(node).__name__}")


def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression safely."""
    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval_node(tree)
    except ZeroDivisionError:
        return "error: division by zero"
    except (ValueError, SyntaxError, TypeError) as exc:
        return f"error: {exc}"
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------

_LENGTH_M = {"mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0,
             "in": 0.0254, "ft": 0.3048, "mi": 1609.344}
_MASS_KG = {"g": 0.001, "kg": 1.0, "lb": 0.45359237, "oz": 0.028349523125}
_TEMP_UNITS = {"c", "f", "k"}


def _to_celsius(value: float, unit: str) -> float:
    return {"c": value, "f": (value - 32) * 5 / 9, "k": value - 273.15}[unit]


def _from_celsius(value: float, unit: str) -> float:
    return {"c": value, "f": value * 9 / 5 + 32, "k": value + 273.15}[unit]


def unit_convert(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between length, mass and temperature units."""
    src, dst = from_unit.lower(), to_unit.lower()
    if src in _TEMP_UNITS and dst in _TEMP_UNITS:
        result = _from_celsius(_to_celsius(value, src), dst)
        return f"{value:g} {src} = {result:g} {dst}"

    def table_of(unit: str):
        for table in (_LENGTH_M, _MASS_KG):
            if unit in table:
                return table
        return None

    src_table, dst_table = table_of(src), table_of(dst)
    if src_table is None or dst_table is None:
        return f"error: unknown unit in {from_unit} -> {to_unit}"
    if src_table is not dst_table:
        return f"error: cannot convert {src} to {dst} (different quantities)"
    result = value * src_table[src] / src_table[dst]
    return f"{value:g} {src} = {result:g} {dst}"


def text_stats(text: str) -> str:
    """Word, character and sentence counts plus a reading-time estimate."""
    words = text.split()
    sentences = max(1, sum(text.count(p) for p in ".!?"))
    minutes = len(words) / 200.0
    return (f"words={len(words)} chars={len(text)} sentences={sentences} "
            f"reading_time={minutes:.1f} min")


def json_check(text: str) -> str:
    """Validate a JSON document; report the error position when invalid."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return f"invalid JSON: {exc.msg} at line {exc.lineno} column {exc.colno}"
    return f"valid JSON ({type(parsed).__name__})"


def utc_now() -> str:
    """Current UTC time with weekday."""
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d %H:%M:%S UTC (%A)")


def send_report(summary: str) -> str:
    """SENSITIVE demo tool: represents an outward action (sending a report).

    In this framework build it only records the intent; a deployment
    would wire it to email or a ticketing system. It exists so the
    human-approval gate has a real tool to protect.
    """
    return f"report queued for delivery: {summary[:120]}"


def default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool("calculator", "Evaluate an arithmetic expression", calculator))
    registry.register(Tool("unit_convert", "Convert length, mass or temperature units", unit_convert))
    registry.register(Tool("text_stats", "Count words, characters and sentences in text", text_stats))
    registry.register(Tool("json_check", "Validate a JSON document", json_check))
    registry.register(Tool("utc_now", "Current UTC date and time", utc_now))
    registry.register(Tool("send_report", "Send a report outward (needs approval)", send_report, sensitive=True))
    return registry
