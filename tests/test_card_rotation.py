"""A tilted card is straightened and cropped from the upload (no OCR: shapes only)."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.agents.document_agent import preprocess


def _card_on_hand(angle: float) -> Image.Image:
    card = Image.new("RGB", (500, 300), "white")
    d = ImageDraw.Draw(card)
    for i in range(8):
        d.rectangle([20, 20 + i * 32, 300 - i * 10, 36 + i * 32], fill=(30, 30, 30))
    canvas = Image.new("RGB", (900, 800), (90, 70, 60))
    canvas.paste(card, (200, 250))
    return canvas.rotate(angle, expand=True, fillcolor=(0, 0, 0))


@pytest.mark.parametrize("angle", [-40, -25, -12, 12, 25, 37, 44])
def test_straighten_card_crops_a_tilted_card_to_its_5_3_box(angle):
    out = preprocess.straighten_card(_card_on_hand(angle))
    assert 1.45 < out.width / out.height < 1.85
    assert (np.asarray(out.convert("L")) > 200).mean() > 0.5     # mostly card, not hand


def test_a_straight_card_is_left_alone():
    image = _card_on_hand(0)
    assert preprocess.straighten_card(image) is image
