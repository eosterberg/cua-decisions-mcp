---
name: benchmark-simple
description: >-
  Runs the 5-task simple macOS CUA benchmark suite (tests/BENCHMARK_SUITE.md)
  in Antigravity, with or without the cua-driver-only control group. Use when
  the user asks to run the simple/basic benchmarks or A/B tests. Don't use for
  complex multi-step benchmarks (use benchmark-complex) or pytest unit tests.
---

# Simple Benchmark Runner (`tests/BENCHMARK_SUITE.md`)

Run the 5 natural-language benchmark tasks comparing `cua-decisions-mcp` against
`cua-driver` only (control).

## 1. Determine Run Mode

Parse the user's request into one of three modes:
- **decisions-only** (e.g. "utan control", "bara decisions"): run Variant A only.
- **control-only** (e.g. "bara control"): run Variant B only.
- **both** (default, or "med control"): run Variant A, then Variant B.

Also check if the user asked for **hard MCP isolation** ("stäng av MCP:n", "hård kontroll", "CLI-läge"):
- **Hard isolation (recommended for publishable A/B numbers):** Run `bash scripts/run_benchmark_cli.sh simple <both|decisions|control>`. This uses `agy mcp disable cua-decisions-mcp` + fresh `agy -p` sessions so control pays zero MCP schema token overhead, and always re-enables the server on exit.
- **Fast in-session mode (default for quick iteration):** Delegate each task to a fresh subagent (`invoke_subagent` with inherited model/effort) using the exact prompts in `tests/BENCHMARK_SUITE.md`.

## 2. Execution Protocol (In-Session Subagents)

1. Read `tests/BENCHMARK_SUITE.md` to get the exact task prompts.
2. **Never run GUI tasks in parallel** — macOS window focus collides. Run Tasks 1–4 strictly sequentially (wait for each subagent to finish before launching the next). Task 5 (Guardrail) has no GUI and may run after Task 4.
3. For Variant A, do **not** add extra technical hints (no bundle IDs, no `ui.*` hints, no `resolution` hints) — pass the human-style prompt verbatim so we test real tool ergonomics.
4. For Variant B (Control), include only the single constraint line:
   `Använd INTE cua-decisions-mcp — använd bara cua-driver och vanliga verktyg.`
5. After Variant A completes, run `uv run cua-decisions-usage --recent 10` to capture exact `gemini-decision-2` tokens, cost, and latency.

## 3. Report Format

Return a compact Markdown comparison table with:
- Task name & PASS/FAIL
- Wall-clock time (s)
- Tool calls & screenshots loaded into the main LLM
- Main LLM tokens (input / output) + `gemini-decision-2` tokens/cost
- Any failures or unexpected retries (check `~/.local/share/cua-decisions-mcp/debug.log` if a call timed out or stalled).
