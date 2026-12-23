"""Tests for finding evidence on supplier pages."""

import pytest

from nexachain.reporting import Page, collect_evidence, find_german_address, format_evidence

URL = "https://ecosteel.de"


def _texts(name: str, text: str) -> list[str]:
    return [line.text for line in collect_evidence([Page(URL, text)])[name]]


@pytest.mark.parametrize("spelling", ["CO2", "CO₂", "CO 2", "CO~2~", "CO~~2~~"])
def test_finds_carbon_lines_in_any_spelling(spelling: str) -> None:
    text = f"Produkte\n**80 %** weniger {spelling} als im [Hochofen](https://x.de/a.pdf). Mehr."
    assert _texts("carbon_footprint", text) == ["80 % weniger CO2 als im Hochofen."]


@pytest.mark.parametrize("text", ["Isolierung 2000", "ISO", "Emissionen in der Lieferkette"])
def test_ignores_lines_that_only_look_related(text: str) -> None:
    assert _texts("iso_certifications", text) == []
    assert _texts("human_rights_policy", text) == []


def test_puts_full_sentences_before_menu_entries_and_removes_repeats() -> None:
    sentence = "Unser Werk in Stuttgart ist nach DIN EN ISO 14001:2015 zertifiziert."
    text = f"- [ISO 9001](https://x.de)\n- ISO 9001\n{sentence}"
    assert _texts("iso_certifications", text) == [sentence, "ISO 9001"]


def test_long_lines_keep_the_part_that_matches() -> None:
    line = _texts("iso_certifications", "wort " * 200 + "ISO 50001")[0]
    assert line.endswith("ISO 50001")
    assert len(line) <= 300


def test_lists_criteria_without_evidence() -> None:
    listing = format_evidence(collect_evidence([Page(URL, "ISO 14001 seit 2010")]))
    assert "ISO certifications:\n1. ISO 14001 seit 2010" in listing
    assert "Human rights policy:\n(no lines found)" in listing


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Neue Hüttenstr. 1\n49124 Georgsmarienhütte", "49124 Georgsmarienhütte"),
        ("Werkstr. 1, D-70173 Stuttgart", "70173 Stuttgart"),
        ("voestalpine-Straße 1, 4020 Linz", None),
        ("Telefon +49 711 12345 Zentrale", None),
    ],
)
def test_finds_german_address(text: str, expected: str | None) -> None:
    assert find_german_address([Page(URL, text)]) == expected
