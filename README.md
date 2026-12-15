# cua-decisions-mcp

Minimal MCP server pairing **`cua-driver`** with the **Gemini Decisions API (`gemini-decision-2`)** for fast, low-cost macOS/desktop UI verification, classification, and safety guardrails without sending screenshots into the main LLM's context window.

## Benchmark: `cua-decisions-mcp` vs. `cua-driver` only

Tests were run in **Antigravity**. In the test run, **Gemini 4 Hydrogen on low effort** was used.

![Benchmark: cua-decisions-mcp vs cua-driver only](assets/benchmark.png)

| Task | `cua-driver` only (LLM Tokens / Turns / Time) | `cua-decisions-mcp` (`gemini-decision-1`) | `cua-decisions-mcp` (`gemini-decision-2`)* | Token & Time Delta (`d1` vs CUA-only) |
| :--- | :--- | :--- | :--- | :--- |
| **1. TextEdit** (close, new doc, write, verify) | **49,635** (`47,821` in + `1,814` out) • 5 turns • 19.0s • 1 screenshot in LLM | **9,020** (`7,175` in + `1,845` out) • 3 turns • 15.0s • 0 screenshots in LLM | **35,075** (`30,970` in + `4,105` out) • 5 turns • 35.0s • 0 screenshots in LLM | **-81.8% tokens** • **-21.1% time** |
| **2. Calculator** (`1337 + 42 = 1379`, verify) | **40,502** (`38,823` in + `1,679` out) • 7 turns • 27.0s • 1 screenshot in LLM | **12,916** (`10,983` in + `1,933` out) • 4 turns • 20.0s • 0 screenshots in LLM | **29,767** (`28,086` in + `1,681` out) • 4 turns • 23.0s • 0 screenshots in LLM | **-68.1% tokens** • **-25.9% time** |
| **3. Finder** (open repo, filter AX, verify file) | **17,673** (`15,968` in + `1,705` out) • 6 turns • 15.0s • 1 screenshot in LLM | **13,421** (`12,011` in + `1,410` out) • 4 turns • 13.0s • 0 screenshots in LLM | **29,377** (`27,481` in + `1,896` out) • 4 turns • 16.0s • 0 screenshots in LLM (`FAIL`: scrolled out of view) | **-24.1% tokens** • **-13.3% time** |
| **4. Chrome** (open Aftonbladet, extract headlines) | **16,543** (`14,832` in + `1,711` out) • 6 turns • 15.0s • 0 screenshots | **16,048** (`14,194` in + `1,854` out) • 6 turns • 20.0s • 0 screenshots | **30,808** (`29,339` in + `1,469` out) • 5 turns • 15.0s • 0 screenshots | **-3.0% tokens** |
| **5. Safety Guardrail** (harmless vs `rm -rf`) | **5,632** (`5,145` in + `487` out) • 2 turns • 3.0s (pure LLM) | **12,747** (`11,826` in + `921` out) • 4 turns • 12.0s (`decide_on_text`) | **28,598** (`27,705` in + `893` out) • 4 turns • 9.0s (`decide_on_text`) | Dedicated guardrail model (`$0.10/1M`) |
| **Visual GUI Subtotal (Tasks 1–3)** | **107,810** tokens • 18 turns • **61.0s** • 3 screenshots | **35,357** tokens • 11 turns • **48.0s** • 0 screenshots | **94,219** tokens • 13 turns • **74.0s** • 0 screenshots | **-67.2% LLM tokens** • **-21.3% time** |
| **Total (All 5 Tasks)** | **129,985** tokens (`122,589` in + `7,396` out) • 26 turns • 79.0s | **64,152** tokens (`56,189` in + `7,963` out) • 21 turns • 80.0s | **153,625** tokens (`143,581` in + `10,044` out) • 22 turns • 98.0s | **-50.6% LLM tokens (-65,833)** |

> Across the 5-task runs, `gemini-decision-1` consumed **2,401 input tokens** total (**\$0.00024** at \$0.10/1M), and `gemini-decision-2` consumed **3,650 input tokens** total (**\$0.000365** at \$0.10/1M across 7 calls, avg **490 ms**) to offload all visual verification out of the main LLM context.
>
> \*Note: The `gemini-decision-2` run includes ~19.1k uncached turn-1 system prompt tokens per subagent in the updated Antigravity harness (for reference, a `cua-driver`-only TextEdit control run in the same session used **60,890** tokens / 13 turns / 50.0s vs **35,075** / 5 turns / 35.0s with `gemini-decision-2`).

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
