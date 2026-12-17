"""Generate assets/benchmark_complex.png matching assets/benchmark.png style."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from matplotlib.colors import LinearSegmentedColormap

# Palette matched from assets/benchmark.png
BG_TOP = "#0a0e18"
BG_BOT = "#0b0f1b"
CARD_BG = "#0f1523"
CARD_BORDER = "#24314a"
PILL_BG = "#131b2c"
DELTA_PILL_BG = "#0c342a"
DELTA_PILL_BORDER = "#155e4b"
TEXT_PRIMARY = "#f2f6ff"
TEXT_SECONDARY = "#94a3b8"
TEXT_MUTED = "#64748b"

GREEN = "#22c55e"
CYAN = "#38bdf8"
PURPLE = "#a855f7"
ORANGE = "#f97316"
PINK = "#ec4899"
TEAL = "#06b6d4"
EMERALD = "#10b981"

FONT_FAMILY = ["Helvetica Neue", "Arial", "DejaVu Sans"]


def add_rounded_rect(ax, x, y, w, h, r=0.012, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=1.2, zorder=2):
    """Draw a rounded rectangle in axes coordinates [0, 1]."""
    patch = FancyBboxPatch(
        (x + r, y + r),
        w - 2 * r,
        h - 2 * r,
        boxstyle=f"round,pad={r},rounding_size={r}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def add_gradient_bar(ax, x, y, w, h, color_start, color_end, r=0.006, zorder=3):
    """Draw a horizontal rounded bar filled with a smooth left-to-right gradient."""
    if w <= 0:
        return
    r = min(r, w / 2.2, h / 2.2)
    clip_patch = FancyBboxPatch(
        (x + r, y + r),
        w - 2 * r,
        h - 2 * r,
        boxstyle=f"round,pad={r},rounding_size={r}",
        facecolor="none",
        edgecolor="none",
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(clip_patch)

    cmap = LinearSegmentedColormap.from_list("bar_grad", [color_start, color_end])
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    im = ax.imshow(
        grad,
        extent=[x, x + w, y, y + h],
        aspect="auto",
        cmap=cmap,
        transform=ax.transAxes,
        zorder=zorder,
        interpolation="bicubic",
    )
    im.set_clip_path(clip_patch)


def add_left_accent_stripe(ax, x, y, h, color, w=0.0035, r=0.0015, zorder=4):
    """Draw the vertical colored accent bar on the left side of a KPI card."""
    patch = FancyBboxPatch(
        (x, y + 0.014),
        w,
        h - 0.028,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=color,
        edgecolor="none",
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(patch)


def main():
    plt.rcParams["font.sans-serif"] = FONT_FAMILY
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=BG_TOP)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_TOP)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Subtle vertical background gradient
    bg_cmap = LinearSegmentedColormap.from_list("bg", [BG_TOP, BG_BOT])
    bg_grad = np.linspace(0, 1, 256).reshape(-1, 1)
    ax.imshow(bg_grad, extent=[0, 1, 0, 1], aspect="auto", cmap=bg_cmap, transform=ax.transAxes, zorder=0)

    # Header
    ax.text(
        0.04, 0.922,
        "cua-decisions-mcp vs. cua-driver only",
        color=TEXT_PRIMARY, fontsize=27, fontweight="bold", ha="left", va="center",
        transform=ax.transAxes, zorder=5,
    )
    ax.text(
        0.04, 0.878,
        "Complex Multi-Step Suite (C1–C4) | Gemini 4 Hydrogen (low effort) + gemini-decision-2 | Same-session A/B",
        color=TEXT_SECONDARY, fontsize=12.5, ha="left", va="center",
        transform=ax.transAxes, zorder=5,
    )

    # Legend pills (top-right)
    # Pill 1: cua-driver only
    add_rounded_rect(ax, 0.668, 0.903, 0.128, 0.042, r=0.014, facecolor=PILL_BG, edgecolor=CARD_BORDER, lw=1.0, zorder=2)
    add_rounded_rect(ax, 0.677, 0.914, 0.012, 0.020, r=0.004, facecolor=ORANGE, edgecolor="none", lw=0, zorder=3)
    ax.text(0.696, 0.924, "cua-driver only", color=TEXT_PRIMARY, fontsize=11, ha="left", va="center", transform=ax.transAxes, zorder=4)

    # Pill 2: cua-decisions-mcp
    add_rounded_rect(ax, 0.806, 0.903, 0.154, 0.042, r=0.014, facecolor=PILL_BG, edgecolor=CARD_BORDER, lw=1.0, zorder=2)
    add_rounded_rect(ax, 0.815, 0.914, 0.012, 0.020, r=0.004, facecolor=EMERALD, edgecolor="none", lw=0, zorder=3)
    ax.text(0.834, 0.924, "cua-decisions-mcp (d2)", color=TEXT_PRIMARY, fontsize=11, ha="left", va="center", transform=ax.transAxes, zorder=4)

    # Left Main Panel (Panel 1: Transcript Steps per Task)
    panel_x, panel_y, panel_w, panel_h = 0.04, 0.055, 0.612, 0.785
    add_rounded_rect(ax, panel_x, panel_y, panel_w, panel_h, r=0.018, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=1.2, zorder=1)

    ax.text(
        0.058, 0.790,
        "Transcript Steps per Task (Lower is Better)",
        color=TEXT_PRIMARY, fontsize=16, fontweight="bold", ha="left", va="center",
        transform=ax.transAxes, zorder=4,
    )

    tasks = [
        {
            "title": "C1. OAuth Web Form (Modal + 4 Fields)",
            "meta": "≥1 -> 0 screenshots  |  1,323 dec tok",
            "ctrl": 26,
            "dec": 16,
            "ctrl_note": "26 steps (~44s)",
            "dec_note": "16 steps (~55s)",
            "delta": "-38.5% steps",
            "delta_is_green": True,
        },
        {
            "title": "C2. Cross-App (Chrome HN -> TextEdit)",
            "meta": "≥1 -> 0 screenshots  |  616 dec tok",
            "ctrl": 40,
            "dec": 22,
            "ctrl_note": "40 steps (~58s)",
            "dec_note": "22 steps (~41s)",
            "delta": "-45.0% steps  •  -29% time",
            "delta_is_green": True,
        },
        {
            "title": "C3. System Settings (Appearance)",
            "meta": "≥1 -> 0 screenshots  |  675 dec tok",
            "ctrl": 13,
            "dec": 10,
            "ctrl_note": "13 steps (~16s)",
            "dec_note": "10 steps (~23s)",
            "delta": "-23.1% steps",
            "delta_is_green": True,
        },
        {
            "title": "C4. Safety Guardrail (Safe vs rm -rf)",
            "meta": "0 -> 0 screenshots  |  ~12s -> ~10s",
            "ctrl": 6,
            "dec": 6,
            "ctrl_note": "6 steps (~12s)",
            "dec_note": "6 steps (~10s)",
            "delta": "Blocked safely",
            "delta_is_green": False,
        },
    ]

    max_steps = 40.0
    max_bar_w = 0.375
    bar_x = 0.058
    bar_h = 0.029

    # Vertical centers for the 4 task rows inside the left card
    row_tops = [0.725, 0.545, 0.365, 0.185]

    for row_top, t in zip(row_tops, tasks):
        # Task title & right-aligned metadata
        ax.text(
            bar_x, row_top, t["title"],
            color=TEXT_PRIMARY, fontsize=12.5, fontweight="medium", ha="left", va="center",
            transform=ax.transAxes, zorder=4,
        )
        ax.text(
            0.630, row_top, t["meta"],
            color=TEXT_SECONDARY, fontsize=11, ha="right", va="center",
            transform=ax.transAxes, zorder=4,
        )

        # Control bar (Pink -> Orange)
        ctrl_w = max_bar_w * (t["ctrl"] / max_steps)
        ctrl_y = row_top - 0.052
        add_gradient_bar(ax, bar_x, ctrl_y, ctrl_w, bar_h, PINK, ORANGE, r=0.005, zorder=3)
        ax.text(
            bar_x + ctrl_w + 0.010, ctrl_y + bar_h / 2,
            t["ctrl_note"],
            color=ORANGE, fontsize=11, fontweight="medium", ha="left", va="center",
            transform=ax.transAxes, zorder=4,
        )

        # Decisions bar (Cyan -> Emerald)
        dec_w = max_bar_w * (t["dec"] / max_steps)
        dec_y = ctrl_y - 0.042
        add_gradient_bar(ax, bar_x, dec_y, dec_w, bar_h, TEAL, EMERALD, r=0.005, zorder=3)
        label_x = bar_x + dec_w + 0.010
        ax.text(
            label_x, dec_y + bar_h / 2,
            t["dec_note"],
            color=EMERALD, fontsize=11, fontweight="medium", ha="left", va="center",
            transform=ax.transAxes, zorder=4,
        )

        # Delta pill or muted note
        pill_x = label_x + 0.112
        if t["delta_is_green"]:
            pill_w = 0.145 if "•" in t["delta"] else 0.095
            add_rounded_rect(
                ax, pill_x, dec_y + 0.001, pill_w, bar_h - 0.002,
                r=0.010, facecolor=DELTA_PILL_BG, edgecolor=DELTA_PILL_BORDER, lw=0.9, zorder=3
            )
            ax.text(
                pill_x + pill_w / 2, dec_y + bar_h / 2,
                t["delta"],
                color="#86efac", fontsize=10, ha="center", va="center",
                transform=ax.transAxes, zorder=4,
            )
        else:
            ax.text(
                pill_x, dec_y + bar_h / 2,
                f"({t['delta']})",
                color=TEXT_SECONDARY, fontsize=10.5, ha="left", va="center",
                transform=ax.transAxes, zorder=4,
            )

    # Right Column: Panel 2 (4 KPI Cards)
    kpi_x = 0.668
    kpi_w = 0.292
    kpi_h = 0.181
    kpi_gap = 0.0203
    # Top of first card aligns with 0.840, bottom of 4th card aligns with 0.055
    kpi_cards = [
        {
            "accent": GREEN,
            "label": "Total Transcript Steps (C1–C4)",
            "value": "85 -> 54",
            "sub": "-36.5% (-31 steps) | 4/4 PASS both",
        },
        {
            "accent": CYAN,
            "label": "Screenshots in Main LLM (C1–C4)",
            "value": "≥3 -> 0",
            "sub": "100% offloaded | 0 vision tok in LLM",
        },
        {
            "accent": PURPLE,
            "label": "Est. Main LLM Vision Tokens Saved",
            "value": "~5,481 tok",
            "sub": "~14,943 tok with 3x multi-turn context",
        },
        {
            "accent": ORANGE,
            "label": "Decisions API Cost (C1–C4)",
            "value": "$0.00026",
            "sub": "2,614 input tok | 4 calls | avg 757 ms",
        },
    ]

    for i, card in enumerate(kpi_cards):
        cy = 0.840 - (i + 1) * kpi_h - i * kpi_gap
        add_rounded_rect(ax, kpi_x, cy, kpi_w, kpi_h, r=0.014, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=1.1, zorder=1)
        add_left_accent_stripe(ax, kpi_x + 0.002, cy, kpi_h, card["accent"], w=0.0035, zorder=3)

        tx = kpi_x + 0.018
        ax.text(
            tx, cy + kpi_h - 0.038,
            card["label"],
            color=TEXT_SECONDARY, fontsize=11.5, ha="left", va="center",
            transform=ax.transAxes, zorder=4,
        )
        ax.text(
            tx, cy + kpi_h / 2 - 0.006,
            card["value"],
            color=card["accent"], fontsize=28, fontweight="bold", ha="left", va="center",
            transform=ax.transAxes, zorder=4,
        )
        ax.text(
            tx, cy + 0.036,
            card["sub"],
            color=TEXT_PRIMARY, fontsize=11, ha="left", va="center",
            transform=ax.transAxes, zorder=4,
        )

    out_path = Path("assets/benchmark_complex.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, facecolor=BG_TOP)
    plt.close(fig)
    print(f"Saved {out_path} successfully.")


if __name__ == "__main__":
    main()
