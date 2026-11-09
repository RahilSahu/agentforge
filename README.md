# AgentForge

![tests](https://github.com/RahilSahu/agentforge/actions/workflows/tests.yml/badge.svg)

**A production-pattern multi-agent framework on LangGraph: supervisor routing, specialist agents, validated tool calls, a human-approval gate for sensitive actions, guardrails on both ends, and a complete execution trace for every run.**

Most agent demos are one prompt and a prayer. Real deployments need the boring parts this repo implements and tests: routing you can debug, tool calls a model proposes but the framework validates, a pause-and-resume gate before anything outward happens, and a trace that answers "what did the agent actually do?".

## How it works

```
task -> screen (injection guardrail)
     -> route (supervisor: analyst | scribe | ops)
     -> plan (deterministic, or LLM-proposed and validated)
     -> execute tools (sensitive tools pause for human approval)
     -> compose answer (PII redacted), with a full trace
```

- **Analyst**: safe AST calculator (never `eval`), unit conversion, JSON validation
- **Scribe**: text statistics
- **Ops**: UTC time, and `send_report`, a sensitive tool that demonstrates the gate

## Quickstart

```bash
pip install -r requirements.txt
python -m agentforge.cli demo
python -m agentforge.cli run "what is 12 * (3 + 4)?"
python -m agentforge.cli run "convert 5 km to mi"
python -m agentforge.cli run "send report: weekly scan finished" --thread t1
python -m agentforge.cli resume t1 --approve
```

Keyless by default: routing and planning are deterministic rules, so everything runs and tests offline. Pass any chat callable as `model=` to `AgentForge` and routing/planning upgrade to LLM-driven, with the framework validating every proposed tool call before execution and falling back to the rules whenever the model errors, rambles, or invents a tool.

## The approval gate

Tools marked `sensitive=True` never run on a model's say-so. The graph pauses via LangGraph interrupts and returns `awaiting_approval` with the exact tool and arguments. A human (or a policy service) resumes the same thread with an approval or a denial; a denied tool does not execute, and the trace records the decision.

One production note the framework is honest about: when a run resumes, its execute node restarts, so tools placed *before* the gate in the same plan run again. Keep pre-gate tools idempotent, or put the sensitive step last.

## Design principles

- **Model output is a proposal, not an instruction.** Plans are validated against the registry and the agent's allowed tools; unknown tools and bad arguments are dropped with a note, never executed.
- **Fail soft, never crash.** A dead provider, malformed JSON, or a failing tool degrades the run to rules and error notes, visible in the trace.
- **If it is not in the trace, it did not happen.** Every event (screen, route, tool, approval) is recorded with arguments, outcome and latency.
- **Guardrails on both ends.** Injection-shaped input is refused before routing; personal data is redacted from final answers.

## Tests

23 tests, all offline: calculator safety (code injection attempts are refused), unit conversion edge cases, routing, plan validation, end-to-end graph runs, the full approval-gate flow (pause, approve, deny, thread isolation), and LLM wiring with stub and broken models.

```bash
python -m pytest tests -q
```

## Documentation

- `docs/HOW_IT_WORKS.md`: a ground-up walkthrough of every concept (graphs, state, checkpointers, interrupts, tool validation) for readers new to agent frameworks.

## License

MIT
