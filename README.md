# cua-decisions-mcp

Minimal MCP server pairing **`cua-driver`** with the **Gemini Decisions API (`gemini-decision-1`)** for fast, low-cost macOS UI verification, classification, and safety guardrails without sending screenshots into the main LLM's context window.

## Tools

- `run_and_decide` — Execute a `cua-driver` JS `run_script` flow, capture the target window, and verify state via `gemini-decision-1` in a single MCP round-trip.
- `capture_and_decide` — Capture a macOS window via `cua-driver` and evaluate `noul` / `choice` / `score` questions.
- `decide_on_image` — Evaluate an already-saved screenshot on disk.
- `decide_on_text` — Evaluate text or compact Accessibility-tree snippets (e.g. `choice` routing or `score` safety guardrails) without screenshots.
- `health_check` — Verify `GEMINI_API_KEY`, model, and threshold configuration.

## Requirements

- macOS with [`cua-driver`](https://github.com/cua-driver) installed and running
- Python >= 3.11 and `uv`
- `GEMINI_API_KEY` (set in `.env` or MCP `env`)

## Usage

```bash
uv run pytest tests/test_decision_logic.py
uv run cua-decisions-usage
```
