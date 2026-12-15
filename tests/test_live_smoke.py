"""Live smoke test for the minimal Gemini Decisions API MCP wrapper.

Run with:
    uv run pytest -m live -s
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from cua_decisions_mcp.server import decide_on_image, decide_on_text, health_check

pytestmark = pytest.mark.live


def test_live_decide_on_image_and_text(tmp_path: Path) -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        pytest.skip("GEMINI_API_KEY is not set")

    hc = health_check()
    assert hc.api_key_present is True

    # Generate a simple image with clear visual text
    img_path = tmp_path / "hello.png"
    img = Image.new("RGB", (600, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(40, 60), (200, 140)], fill=(220, 40, 40))
    draw.text((240, 90), "HELLO DECISIONS", fill=(0, 0, 0))
    img.save(img_path)

    res = decide_on_image(
        image_path=str(img_path),
        questions={
            "has_red_box": {"question": "Is there a solid red rectangle on the left side of the image?"},
            "is_black_screen": {"question": "Is the entire image completely black?"},
        },
        expected_noul={"has_red_box": True, "is_black_screen": False},
        resolution="low",
    )
    assert res.passed is True
    assert res.input_tokens > 0

    text_res = decide_on_text(
        text='- [8] AXButton "Delete"\n- [9] AXButton "Cancel"\n- [10] AXButton "Save"',
        questions={"has_delete": {"question": "Does the UI tree list a Delete button?"}},
        expected_noul={"has_delete": True},
    )
    assert text_res.passed is True
    assert text_res.input_tokens > 0
