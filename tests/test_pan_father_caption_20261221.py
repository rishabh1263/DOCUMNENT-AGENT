"""PAN father caption misread beyond the fixed fragments (2026-12-21, real card: "FT#/FatrsName")."""
from types import SimpleNamespace as N

from app.agents.document_agent.fields import pan as P


def _t(text, y, conf=0.96, x=60):
    return N(text=text, confidence=conf, cy=y, y0=y - 10, y1=y + 10, x0=x, x1=x + 300, cx=x + 150, height=20, width=300)


def test_a_garbled_father_caption_still_finds_the_father():
    assert P._fuzzy_father_caption([_t("FT#/FatrsName", 569, 0.60)]) == "FTFATRSNAME"


def test_a_mother_caption_is_never_the_father():
    assert P._fuzzy_father_caption([_t("MOTHERSNAME", 569)]) is None
    assert P._fuzzy_father_caption([_t("IRIName", 467)]) is None
