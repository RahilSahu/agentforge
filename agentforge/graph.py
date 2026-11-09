"""The orchestration graph: screen, route, plan, approve, execute, answer.

Built on LangGraph with a checkpointer, so a run can pause at the
human-approval gate and resume later on the same thread, exactly the
pattern production agent systems need when an action is outward or
irreversible. Every step appends to a trace: agent, tool, arguments,
outcome and latency. If it is not in the trace, it did not happen.
"""

from __future__ import annotations

import time
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

from . import guardrails, planner as planner_mod, router as router_mod
from .tools import ToolRegistry, default_registry


class AgentState(TypedDict, total=False):
    task: str
    blocked: str
    agent: str
    routed_by: str
    steps: list
    results: list
    trace: list
    problems: list
    answer: str


class AgentForge:
    """A small multi-agent runtime: supervisor routing, specialist
    agents, validated tool calls, a human-approval gate for sensitive
    tools, guardrails on both ends, and a full execution trace."""

    def __init__(self, registry: ToolRegistry | None = None, model=None):
        self.registry = registry or default_registry()
        self.model = model  # optional callable: prompt -> text
        self.graph = self._build()

    # -- graph construction -------------------------------------------------

    def _build(self):
        builder = StateGraph(AgentState)
        builder.add_node("screen", self._screen)
        builder.add_node("route", self._route)
        builder.add_node("execute", self._execute)
        builder.add_node("compose", self._compose)
        builder.set_entry_point("screen")
        builder.add_conditional_edges(
            "screen", lambda s: "compose" if s.get("blocked") else "route",
            {"compose": "compose", "route": "route"})
        builder.add_edge("route", "execute")
        builder.add_edge("execute", "compose")
        builder.add_edge("compose", END)
        return builder.compile(checkpointer=MemorySaver())

    # -- nodes ---------------------------------------------------------------

    def _screen(self, state: AgentState) -> dict:
        reason = guardrails.screen_input(state["task"])
        trace = [{"event": "screen", "result": "blocked" if reason else "pass"}]
        return {"blocked": reason or "", "trace": trace}

    def _route(self, state: AgentState) -> dict:
        agent, how = router_mod.route(state["task"], model=self.model)
        steps, problems = planner_mod.plan(agent, state["task"], model=self.model,
                                           registry=self.registry)
        trace = list(state.get("trace", []))
        trace.append({"event": "route", "agent": agent, "by": how,
                      "steps": [s.tool for s in steps]})
        return {"agent": agent, "routed_by": how, "steps": steps,
                "problems": problems, "trace": trace}

    def _execute(self, state: AgentState) -> dict:
        results: list[str] = []
        trace = list(state.get("trace", []))
        for step in state.get("steps", []):
            tool = self.registry.get(step.tool)
            if tool.sensitive:
                decision = interrupt({
                    "action": "approve_tool",
                    "tool": step.tool,
                    "args": step.args,
                    "reason": "this tool performs an outward action",
                })
                trace.append({"event": "approval", "tool": step.tool,
                              "approved": bool(decision)})
                if not decision:
                    results.append(f"{step.tool}: skipped (approval denied)")
                    continue
            started = time.perf_counter()
            try:
                output = tool.call(**step.args)
                ok = not output.startswith("error")
            except Exception as exc:  # a tool must never crash the run
                output, ok = f"error: {exc}", False
            ms = round((time.perf_counter() - started) * 1000, 2)
            trace.append({"event": "tool", "agent": state.get("agent"),
                          "tool": step.tool, "args": step.args,
                          "ok": ok, "ms": ms})
            results.append(f"{step.tool}: {output}")
        return {"results": results, "trace": trace}

    def _compose(self, state: AgentState) -> dict:
        if state.get("blocked"):
            answer = f"Refused. {state['blocked']}"
        elif state.get("results"):
            lines = [f"agent: {state.get('agent')} (routed by {state.get('routed_by')})"]
            lines += state["results"]
            for problem in state.get("problems", []):
                lines.append(f"note: {problem}")
            answer = "\n".join(lines)
        else:
            answer = (f"agent: {state.get('agent')} found no tool call for this task. "
                      "Try a calculation, a conversion, a JSON check, a word count, "
                      "a time lookup, or a report request.")
        return {"answer": guardrails.redact(answer)}

    # -- public API ------------------------------------------------------------

    def run(self, task: str, thread_id: str = "default") -> dict:
        """Run a task. When a sensitive tool is reached, the run pauses
        and returns status 'awaiting_approval' with the pending action;
        resume it with .resume(thread_id, approved)."""
        config = {"configurable": {"thread_id": thread_id}}
        result = self.graph.invoke({"task": task}, config)
        return self._present(result)

    def resume(self, thread_id: str, approved: bool) -> dict:
        config = {"configurable": {"thread_id": thread_id}}
        result = self.graph.invoke(Command(resume=approved), config)
        return self._present(result)

    def _present(self, result: dict) -> dict:
        interrupts = result.get("__interrupt__") or []
        if interrupts:
            return {"status": "awaiting_approval",
                    "pending": interrupts[0].value,
                    "trace": result.get("trace", [])}
        return {"status": "done", "answer": result.get("answer", ""),
                "agent": result.get("agent"), "trace": result.get("trace", [])}
