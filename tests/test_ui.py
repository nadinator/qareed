"""Arabic in terminals that print every line from left to right, such as VS Code's and Windows Terminal."""
import unicodedata

import pytest

from qareed import ui

ASK = "اكتب قصيدة عن حب الوطن على البحر الطويل"


@pytest.fixture(autouse=True)
def convert(monkeypatch):
    monkeypatch.setattr(ui, "BIDI", "convert")


def read(shown):
    """What a reader sees, from right to left, with the joined letter shapes turned back into letters."""
    return unicodedata.normalize("NFKC", shown[::-1])


def test_the_request_in_the_log_reads_from_right_to_left():
    first, second = ui.log_lines(f"20:16:22  poem requested: model gemini (visitor's key)\n          {ASK}", 120).split("\n")
    assert first == "20:16:22  poem requested: model gemini (visitor's key)"
    assert second.startswith(" " * 10) and read(second.strip()) == ASK


def test_an_english_line_keeps_its_order_around_an_arabic_word():
    assert ui.ar("Meter al-Tawil (الطويل) is set (now)").startswith("Meter al-Tawil (")
    shown = ui.ar("Meter al-Tawil (الطويل) is set (now)")
    assert shown.endswith(") is set (now)") and read(shown[16:shown.index(")")]) == "الطويل"


def test_brackets_face_the_right_way():
    assert ui.ar("ب (ج) د").count("(") == 1 and ui.ar("ب (ج) د").index("(") < ui.ar("ب (ج) د").index(")")
    assert "(GPT)" in ui.ar("قصيدة عن AI (GPT) في بيت")


def test_a_long_request_wraps_from_its_beginning():
    rows = ui.log_lines("          " + " ".join([ASK] * 4), 60).split("\n")
    assert len(rows) > 2 and all(ui.cell_len(r) < 60 for r in rows)
    assert read(rows[0].strip()).startswith("اكتب قصيدة")
    assert " ".join(read(r.strip()) for r in rows) == " ".join([ASK] * 4)


def test_terminals_that_reorder_by_themselves_get_the_text_unchanged(monkeypatch):
    monkeypatch.setattr(ui, "BIDI", "native")
    assert ui.log_lines(ASK) == ASK and ui.ar(ASK) == ASK
