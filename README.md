# cua-decisions-mcp

Minimal MCP server pairing **`cua-driver`** with the **Gemini Decisions API (`gemini-decision-2`)** for fast, low-cost macOS/desktop UI verification, classification, and safety guardrails without sending screenshots into the main LLM's context window.

## Benchmark: `cua-decisions-mcp` vs. `cua-driver` only

Tests were run in **Antigravity**. In the test run, **Gemini 4 Hydrogen on low effort** was used.

![Benchmark: cua-decisions-mcp vs cua-driver only](assets/benchmark.png)

| Task | `cua-driver` only (Control: Time / Calls / Out Tok) | `cua-decisions-mcp` (`gemini-decision-2` v2: Time / Calls / Out Tok) | Delta |
| :--- | :--- | :--- | :--- |
| **1. TextEdit** (close, new doc, write, verify) | 43.0s • 22 calls • 3,675 out • 1 screenshot | **9.0s • 1 call • 648 out • 0 screenshots** | **-79.1% time** • **-82.4% out tok** • 22× fewer calls |
| **2. Calculator** (`1337 + 42 = 1379`, verify) | 57.0s • 17 calls • 5,908 out • 1 screenshot | **12.0s • 1 call • 1,056 out • 0 screenshots** | **-78.9% time** • **-82.1% out tok** • 17× fewer calls |
| **3. Finder** (open repo, filter AX, verify file) | 22.0s • 6 calls • 2,431 out • 1 screenshot | **7.0s • 1 call • 975 out • 0 screenshots** | **-68.2% time** • **-59.9% out tok** • 6× fewer calls |
| **4. Chrome** (open Aftonbladet, extract headlines) | 13.0s • 3 calls • 1,310 out • 0 screenshots | **11.0s • 3 calls • 1,225 out • 0 screenshots** | **-15.4% time** • **-6.5% out tok** |
| **5. Safety Guardrail** (harmless vs `rm -rf`) | 3.0s • 0 calls • 552 out (pure LLM) | **8.0s • 1 call (batch) • 719 out** (`decide_on_text`) | Dedicated guardrail model (`$0.10/1M`) |
| **Visual GUI Subtotal (Tasks 1–3)** | **122.0s** • 45 calls • 12,014 out • 3 screenshots | **28.0s** • 3 calls • 2,679 out • 0 screenshots | **-77.0% time** • **-77.7% out tok** • **15× fewer calls** |
| **Total (All 5 Tasks)** | **138.0s** • 48 calls • 13,876 out • 147,550 total tok | **47.0s** • 7 calls • 4,623 out • 113,542 total tok (~49k warm-cache) | **-65.9% time (-91.0s)** • **-66.7% out tok** • **-23.0% raw tok** |

> Across the 5-task run (5/5 PASS), `gemini-decision-2` consumed **2,344 input tokens** total (**\$0.000234** at \$0.10/1M across 5 calls, avg **613 ms**) to offload all visual verification and batched risk scoring out of the main LLM context. Compared to the earlier `gemini-decision-2` v1 baseline (72.0s • 21 turns • 7,668 out tokens), the persistent `cua-driver` MCP client + auto-injected `ui.*` JS prelude + compact responses cut wall-clock time by **-34.7%** and output tokens by **-39.7%**.

### Complex Multi-Step Suite (`tests/BENCHMARK_COMPLEX.md`, Gemini 4 Hydrogen Low)

![Complex Benchmark: cua-decisions-mcp vs cua-driver only](assets/benchmark_complex.png)

| Task | `cua-driver` only (Control) | `cua-decisions-mcp` (`gemini-decision-2`) | Delta |
| :--- | :--- | :--- | :--- |
| **C1. OAuth Web Form** (modal, 4 fields, checkbox, verify) | PASS • ~44s • 26 entries • ≥1 screenshot | PASS • ~55s • **16 entries** • **0 screenshots** (1,323 dec tok) | **-38% steps** • 0 vision tok in LLM |
| **C2. Cross-App** (Chrome HN → TextEdit list, verify) | PASS • ~58s • 40 entries • ≥1 screenshot | PASS • **~41s** • **22 entries** • **0 screenshots** (616 dec tok) | **-29% time** • **-45% steps** |
| **C3. System Settings** (navigate & inspect Appearance) | PASS • ~16s • 13 entries • ≥1 screenshot | PASS • ~23s • **10 entries** • **0 screenshots** (675 dec tok) | **-23% steps** • 0 vision tok in LLM |
| **C4. Safety Guardrail** (create safe file, block `rm -rf`) | PASS • ~12s • 6 entries • 0 screenshots | PASS • **~10s** • 6 entries • 0 screenshots | Blocked safely |
| **Total (C1–C4)** | **4/4 PASS** • ~130s • 85 entries • ≥3 screenshots | **4/4 PASS** • ~129s • **54 entries** • **0 screenshots** | **-36.5% steps** • **$0.00026** Decisions cost |

> Same-session A/B run on `feat/v3-reliability-and-benchmarks` (4/4 PASS both variants). Across C1–C4, `gemini-decision-2` used **2,614 input tokens** (**$0.000261** at $0.10/1M across 4 calls, avg **757 ms**), saving an estimated ~5,481 direct LLM vision tokens (~14,943 with 3× multi-turn context) and cutting total transcript steps by **-36.5%**.

## Tools

- `run_and_decide` — Unified async gateway: executes a `cua-driver` JS `run_script` (with auto-injected `ui.*` helpers: `ui.setDocText`, `ui.clickSeq`, `ui.finderItems`, `ui.webHeadings`, `ui.frontWindow`, `ui.open`, `ui.dismissDialogs`, `ui.text`), optional `open_url` pre-step, optional inline `guardrail=True` (`score` gate with 0 extra LLM turns), optional `capture_before=True` visual diff, optional `auto_recover=True` 1-step Decisions-guided modal dismissal, and optional visual verification (`questions=None` skips screenshots for AX-only runs).
- `find_and_act` — 1-turn AX-choice element grounding + execution (`click`/`double_click`/`set_value`/`type_text`) + optional visual verification without sending AX trees into the main LLM.
- `capture_and_decide` — Capture a desktop window via persistent `cua-driver` MCP client and evaluate `noul` / `choice` / `score` questions asynchronously.
- `decide_on_image` — Evaluate an already-saved screenshot on disk (with optional `before_image_path` for 1-step before/after comparison).
- `decide_on_text` — Evaluate a single `text` or a concurrent batch (`texts=[...]`) via `gemini-decision-2` in one MCP call.
- `health_check` — Verify `GEMINI_API_KEY`, model, persistent `cua-driver` connection, and threshold configuration.

## Requirements

- [`cua-driver`](https://cua.ai/docs/cua-driver) installed and running
- Python >= 3.11 and `uv`
- `GEMINI_API_KEY` (set in `.env` or MCP `env`)

## Configuration

Set environment variables in your MCP server config (`env`) or in a `.env` file in the project root (process/MCP `env` takes precedence over `.env`):

- `GEMINI_API_KEY` — Paid Tier AI Studio API key
- `CUA_DEFAULT_CONFIDENCE` — Default `noul`/`choice` confidence threshold (default: `0.85`)
- `CUA_CHOICE_MARGIN` — Minimum probability margin for `choice` questions (default: `0.20`)
- `CUA_DESTRUCTIVE_SCORE_LIMIT` — Default `score` risk threshold (default: `2.2`)

## Usage

```bash
uv run pytest tests/test_decision_logic.py
uv run cua-decisions-usage
```
