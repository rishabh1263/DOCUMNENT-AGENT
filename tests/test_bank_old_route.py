

def test_tilt_correct_straightens_a_tilted_card_and_leaves_a_straight_one():
    from PIL import Image, ImageDraw

    from app.agents.document_agent import preprocess

    def card(angle):
        card = Image.new("RGB", (500, 300), (200, 220, 245))
        canvas = Image.new("RGB", (900, 900), (20, 20, 20))
        canvas.paste(card.rotate(angle, expand=True, fillcolor=(20, 20, 20)), (150, 250))
        return canvas

    straight = card(0)
    assert preprocess.tilt_correct(straight) is straight
    tilted = card(35)
    out = preprocess.tilt_correct(tilted)
    assert out is not tilted
    # the card's pixels now fill a 5:3 box, not a diamond
    import numpy as np
    arr = (np.abs(np.asarray(out).astype(int) - (200, 220, 245)).sum(axis=2) < 40)  # the card's own colour
    ys, xs = np.where(arr)
    assert 1.4 < (xs.max() - xs.min()) / (ys.max() - ys.min()) < 1.9
