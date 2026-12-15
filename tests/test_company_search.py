"""The deterministic half of company_search: normalizing, word matching, the confirm rule. No API call."""
import pytest

from agent.company_search import confirmed_name, core, normalize, word_matches

NAMES = ["APPLIED DIGITAL CORP.", "FEDEX CORP", "FEDEX FREIGHT HOLDING COMPANY, INC.", "NIKE, INC.",
         "CISCO SYSTEMS, INC.", "1 800 FLOWERS COM INC", "PROCTER & GAMBLE CO"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [("1-800-Flowers.com", "1 800 FLOWERS COM"), ("  P&G ", "P&G"), ("Estée Lauder", "EST E LAUDER")],
)
def test_normalize(text, expected):
    assert normalize(text) == expected  # the accent is dropped and splits the word: that case is left to embeddings


def test_core_drops_legal_suffixes():
    assert core("NIKE, INC.") == "NIKE"
    assert core("Procter & Gamble Co") == "PROCTER & GAMBLE"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Apple", []),  # whole words only: APPLIED is not APPLE
        ("fedex", ["FEDEX CORP", "FEDEX FREIGHT HOLDING COMPANY, INC."]),
        ("1-800-Flowers.com", ["1 800 FLOWERS COM INC"]),
        ("Procter & Gamble", ["PROCTER & GAMBLE CO"]),
        ("P&G", []),  # an abbreviation shares no words with the full name
        ("", []),
    ],
)
def test_word_matches(query, expected):
    assert word_matches(query, NAMES) == expected


@pytest.mark.parametrize(
    ("query", "matches", "expected"),
    [
        ("Nike", ["NIKE, INC."], "NIKE, INC."),  # one match, same name once suffixes are dropped
        ("Cisco", ["CISCO SYSTEMS, INC."], None),  # one match, but "CISCO" is not "CISCO SYSTEMS": candidate only
        ("FedEx", ["FEDEX CORP", "FEDEX FREIGHT HOLDING COMPANY, INC."], None),  # two matches: never confirmed
        ("Apple", [], None),
    ],
)
def test_confirmed_name(query, matches, expected):
    assert confirmed_name(query, matches) == expected
