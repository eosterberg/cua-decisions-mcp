---
name: benchmark-complex
description: >-
  Runs the 4-task complex multi-step macOS CUA benchmark suite
  (tests/BENCHMARK_COMPLEX.md) covering unknown web forms, cross-app workflows,
  settings inspection, and guardrail recovery, with or without the control group.
  Use when the user asks to run the complex/multi-step benchmarks. Don't use for
  the basic 5-task suite (use benchmark-simple) or pytest unit tests.
---

# Complex Multi-Step Benchmark Runner (`tests/BENCHMARK_COMPLEX.md`)

Run the 4 realistic multi-step workflows designed to test `cua-decisions-mcp` on
unfamiliar UIs without task-specific macros.

## 1. Determine Run Mode & Scope

- **Mode:** `both` (default), `decisions-only` ("utan control"), or `control-only` ("bara control").
- **Scope:** All 4 tasks (`C1`–`C4`) by default, or specific task IDs if the user named them (e.g. "kör bara C1").
- **Isolation:**
  - If the user asks for hard MCP isolation ("stäng av MCP:n" / "CLI"), run:
    `bash scripts/run_benchmark_cli.sh complex <both|decisions|control>`
  - Otherwise, run sequentially via fresh subagents in the current Antigravity session.

## 2. Execution Protocol (In-Session Subagents)

1. Read `tests/BENCHMARK_COMPLEX.md` and resolve the absolute path to `tests/fixtures/oauth_form.html` in this workspace for Task C1.
2. Run **every task strictly sequentially** (C1 → C2 → C3 → C4) so Chrome, TextEdit, and System Settings focus never collides.
3. Pass each prompt **verbatim** without leaking implementation hints (`ui.pageOutline`, `find_and_act`, `capture_before`, etc.) — the point is to verify whether the MCP tool descriptions guide the model cleanly on low effort.
4. For Variant B (Control), prepend only:
   `Använd INTE cua-decisions-mcp — använd bara cua-driver och vanliga verktyg.`
5. After Variant A, run `uv run cua-decisions-usage --recent 20` and inspect the tail of `~/.local/share/cua-decisions-mcp/debug.log` if any step escalated or failed.

## 3. Report Format

Present:
1. Per-task table: PASS/FAIL, wall-clock seconds, tool calls, escalations, main LLM tokens, Decisions API tokens/cost.
2. **Failure & friction log:** Explicitly note any schema errors, ghost-window hits, or places where `cua-decisions-mcp` added overhead instead of helping.
