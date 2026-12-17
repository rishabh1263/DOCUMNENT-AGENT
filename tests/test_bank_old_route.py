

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


def test_full_frame_white_background_is_not_glare():
    import numpy as np
    from app.agents.document_agent import quality as q
    limits = {"glare_fraction": 0.035, "glare_severe": 0.10}
    page = np.full((600, 900), 255, np.uint8); page[100:500, 100:800] = 120   # white margin ring only
    assert q._glare(page, limits)[1] is None
    patch = np.full((600, 900), 120, np.uint8); patch[100:300, 100:400] = 255  # a real reflection
    assert q._glare(patch, limits)[1] is not None
