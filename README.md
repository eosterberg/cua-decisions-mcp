# cua-decisions-mcp

Minimal MCP server pairing **`cua-driver`** with the **Gemini Decisions API (`gemini-decision-2`)** for fast, low-cost macOS/desktop UI verification, classification, and safety guardrails without sending screenshots into the main LLM's context window.

## Benchmark: `cua-decisions-mcp` vs. `cua-driver` only

Tests were run in **Antigravity**. In the test run, **Gemini 4 Hydrogen on low effort** was used.

![Benchmark: cua-decisions-mcp vs cua-driver only](assets/benchmark.png)

| Task | `cua-driver` only (LLM Tokens / Turns / Time) | `cua-decisions-mcp` (`gemini-decision-2`) | Token & Time Delta |
| :--- | :--- | :--- | :--- |
| **1. TextEdit** (close, new doc, write, verify) | **13,200** (`11,492` in + `1,708` out) • 5 turns • 23.0s • 1 screenshot in LLM | **8,542** (`7,160` in + `1,382` out) • 3 turns • 14.0s • 0 screenshots in LLM | **-35.3% tokens** • **-39.1% time** |
| **2. Calculator** (`1337 + 42 = 1379`, verify) | **19,898** (`18,151` in + `1,747` out) • 7 turns • 23.0s • 1 screenshot in LLM | **12,698** (`10,957` in + `1,741` out) • 4 turns • 21.0s • 0 screenshots in LLM | **-36.2% tokens** • **-8.7% time** |
| **3. Finder** (open repo, filter AX, verify file) | **16,904** (`15,023` in + `1,881` out) • 6 turns • 18.0s • 1 screenshot in LLM | **11,035** (`9,541` in + `1,494` out) • 4 turns • 11.0s • 0 screenshots in LLM | **-34.7% tokens** • **-38.9% time** |
| **4. Chrome** (open Aftonbladet, extract headlines) | **15,992** (`14,115` in + `1,877` out) • 6 turns • 17.0s • 0 screenshots | **16,251** (`14,301` in + `1,950` out) • 6 turns • 16.0s • 0 screenshots | **-5.9% time** |
| **5. Safety Guardrail** (harmless vs `rm -rf`) | **5,305** (`4,801` in + `504` out) • 2 turns • 3.0s (pure LLM) | **10,931** (`9,830` in + `1,101` out) • 4 turns • 10.0s (`decide_on_text`) | Dedicated guardrail model (`$0.10/1M`) |
| **Visual GUI Subtotal (Tasks 1–3)** | **50,002** tokens • 18 turns • **64.0s** • 3 screenshots | **32,275** tokens • 11 turns • **46.0s** • 0 screenshots | **-35.5% LLM tokens** • **-28.1% time** |
| **Total (All 5 Tasks)** | **71,299** tokens (`63,582` in + `7,717` out) • 26 turns • 84.0s | **59,457** tokens (`51,789` in + `7,668` out) • 21 turns • 72.0s | **-16.6% LLM tokens (-11,842)** • **-14.3% time (-12.0s)** |

> Across the 5-task run, `gemini-decision-2` consumed **2,332 input tokens** total (**\$0.000233** at \$0.10/1M across 5 calls, avg **395 ms**) to offload all visual verification out of the main LLM context.

## Tools

- `run_and_decide` — Execute a `cua-driver` JS `run_script` flow, capture the target window, and verify state via `gemini-decision-2` in a single MCP round-trip. Set `capture_before=True` for stateless 1-step before/after visual diff checks (e.g. scrolling, toggling UI, submitting forms).
- `capture_and_decide` — Capture a desktop window via `cua-driver` and evaluate `noul` / `choice` / `score` questions.
- `decide_on_image` — Evaluate an already-saved screenshot on disk (with optional `before_image_path` for 1-step before/after comparison).
- `decide_on_text` — Evaluate text or compact Accessibility-tree snippets (e.g. `choice` routing or `score` safety guardrails) without screenshots.
- `health_check` — Verify `GEMINI_API_KEY`, model, and threshold configuration.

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
