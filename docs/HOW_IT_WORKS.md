# How AgentForge works, from the ground up

Written for a reader who is new to agent frameworks. Every term is defined when it first appears.

## What is an agent, here?

An **agent** is a program that takes a goal in words, decides which **tools** (ordinary functions) to call, calls them, and composes an answer from the results. The deciding part can be rules or a language model. AgentForge supports both, and treats the model's decisions as proposals that the framework checks.

## The graph

LangGraph models the runtime as a **graph**: boxes (**nodes**) that each do one job, connected by **edges** that say what runs next. A **state** object (here, `AgentState`) flows through the graph; each node reads it and returns updates. AgentForge's graph is:

1. **screen**: checks the task against prompt-injection patterns. A match short-circuits straight to the answer node with a refusal.
2. **route**: the **supervisor** step. It picks one specialist agent (analyst, scribe, ops) and asks the planner for tool calls.
3. **execute**: runs the planned tool calls in order, timing each one and appending to the **trace**.
4. **compose**: builds the final answer and redacts personal data from it.

A **conditional edge** leaves `screen`: blocked tasks skip routing entirely. Everything else is a fixed edge, because this pipeline's order never changes. Graphs earn their keep when the order *can* change, and the approval pause below is exactly such a case.

## Checkpointing and threads

A **checkpointer** saves the state after every node, keyed by a **thread id**. That is what makes pause-and-resume possible: the run is not a function call you must keep alive, it is saved state you can return to. AgentForge uses LangGraph's in-memory checkpointer; a deployment would swap in a database-backed one so pauses survive restarts.

## Interrupts: the approval gate

An **interrupt** pauses the graph mid-node and hands control back to the caller with a payload. AgentForge interrupts inside `execute` when a tool is marked sensitive, returning the tool name and its exact arguments. `AgentForge.resume(thread_id, approved)` continues the same thread with the decision.

On resume, the interrupted node restarts from its beginning (a LangGraph semantic worth knowing), so earlier steps in that node re-run. The README's advice follows from this: pre-gate tools should be idempotent, or the sensitive step goes last.

## Routing: rules first, model second

The supervisor's default router is keyword and pattern rules, chosen deliberately: deterministic routing is debuggable and testable. When a chat model is configured, it may pick the agent instead, but its answer is validated against the known agent list, and any error or nonsense falls back to the rules. `route()` returns how the decision was made, and the trace records it.

## Planning: proposals, validated

The deterministic planner extracts tool calls with explicit patterns (an arithmetic expression, a "convert X to Y" shape, a JSON span). The LLM planner asks the model for a JSON list of steps and then validates each one: the tool must belong to the agent, and the arguments must match the tool's real parameters. Anything else is dropped with a recorded problem. This is the single most important production habit in the repo: **never execute raw model output**.

## Tools and the safe calculator

A tool is a function plus metadata (name, description, sensitivity). The calculator parses expressions into an **abstract syntax tree** (the parsed structure of the expression) and walks it allowing only numbers and arithmetic operators. Names, function calls and attribute access are refused, which is why the tests can feed it `__import__('os')` attempts and watch them fail. Never build a calculator on `eval`.

## The trace

Every run returns a trace: screen result, routing decision and its source, each tool call with arguments, outcome and milliseconds, and each approval decision. In production systems the trace is your audit log, your debugging tool, and your evaluation data, all three.

## What a real deployment adds

- A persistent checkpointer (Postgres or Redis) so approvals survive restarts
- Real tools behind the same registry (search, ticketing, email), each with least-privilege credentials
- A policy service answering interrupts for low-risk approvals automatically
- Evaluation runs over recorded traces to catch routing regressions

The framework's shape does not change; only the tools and infrastructure grow.
