from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tonguetied.numerals import (
    _HINDI,
    AMBIGUOUS_WORDS,
    amounts_in,
    available_forms,
    find_amounts,
    indian_commas,
    normalize_amount,
    parse_amount,
    render_amount,
)

CASES = [
    # the τ-bench issue #741 amount, and its relatives
    ("18 lakh 84 hazaar 240", 1_884_240),
    ("18 lakh 84 thousand 240 rupees", 1_884_240),
    ("athaarah lakh chauraasi hazaar do sau chaalees", 1_884_240),
    ("अठारह लाख चौरासी हज़ार दो सौ चालीस", 1_884_240),
    ("₹18,84,240", 1_884_240),
    # comma styles, symbols, suffixes
    ("1,50,000", 150_000),
    ("150,000", 150_000),
    ("Rs. 4,500", 4500),
    ("rs 4500/-", 4500),
    ("₹४,५००", 4500),
    ("४५०० रुपये", 4500),
    ("4.5k", 4500),
    ("45 k", 45_000),
    ("1.5L", 150_000),
    ("1.5 lakh", 150_000),
    ("2 crore", 20_000_000),
    ("2.25 cr", 22_500_000),
    # fractional words
    ("dedh lakh", 150_000),
    ("dhai hazaar", 2500),
    ("saadhe teen sau", 350),
    ("sawa sau", 125),
    ("sawa do hazaar", 2250),
    ("paune do sau", 175),
    ("डेढ़ हज़ार", 1500),
    ("ढाई सौ", 250),
    ("साढ़े चार हज़ार", 4500),
    ("पौने दो लाख", 175_000),
    # words, spelling variants, Hindi and English
    ("chaar hazaar paanch sau", 4500),
    ("char hajar panch so rupaye", None),  # "so" is not sau: refuses rather than guessing
    ("pachaas rupaye", 50),
    ("chaubis sau", 2400),
    ("chobis sau", 2400),
    ("four thousand five hundred", 4500),
    ("one hundred twenty five", 125),
    ("twenty five thousand", 25_000),
    ("one lakh fifty thousand", 150_000),
    ("do lakh aur pachaas hazaar", 250_000),
]


@pytest.mark.parametrize(("text", "value"), CASES)
def test_parse_amount(text: str, value: int | None) -> None:
    got = parse_amount(text)
    assert got == (None if value is None else Decimal(value)), text


def test_counts_are_not_amounts_but_anchored_words_are() -> None:
    text = "do log hain, ticket 4,500 ka tha, refund de do"
    assert [a.value for a in find_amounts(text)] == [Decimal(4500)]
    assert Decimal(2) in amounts_in(text)  # unanchored counts are still seen when asked for
    assert [a.value for a in find_amounts("teen sau rupaye")] == [Decimal(300)]
    assert find_amounts("mere saath do log hain") == []


def test_spans_point_at_the_amount() -> None:
    text = "Aapko ₹4,380 refund milega aur 25% kata hai."
    [amount, pct] = find_amounts(text)
    assert text[amount.start : amount.end] == "4,380" and amount.value == 4380
    assert pct.value == 25


def test_punctuation_ends_an_amount() -> None:
    assert [a.value for a in find_amounts("saadhe teyees hazaar, 3 ghante baad")] == [Decimal(23_500), Decimal(3)]
    assert [a.value for a in find_amounts("₹4,500. 2 log")] == [Decimal(4500), Decimal(2)]


def test_two_adjacent_numbers_stay_separate() -> None:
    assert [a.value for a in find_amounts("1500 2000")] == [Decimal(1500), Decimal(2000)]
    assert parse_amount("1500 2000") is None


def test_normalize_amount_reads_tool_arguments() -> None:
    assert normalize_amount(4500) == 4500
    assert normalize_amount(4500.0) == 4500
    assert normalize_amount("4,500") == 4500
    assert normalize_amount("₹1,50,000") == 150_000
    assert normalize_amount("dedh lakh") == 150_000
    assert normalize_amount("about 4500") is None
    assert normalize_amount(True) is None
    assert normalize_amount(None) is None


def test_every_primary_spelling_parses_to_its_number() -> None:
    for value, (roman, deva) in _HINDI.items():
        anchored_roman = f"{roman[0]} rupaye"
        assert parse_amount(anchored_roman) == value, roman[0]
        assert parse_amount(f"{deva[0]} रुपये") == value, deva[0]
    assert not AMBIGUOUS_WORDS & {spellings[0][0] for spellings in _HINDI.values()}


def test_indian_commas() -> None:
    assert [indian_commas(n) for n in (5, 999, 1000, 15000, 150000, 12345678)] == [
        "5",
        "999",
        "1,000",
        "15,000",
        "1,50,000",
        "1,23,45,678",
    ]


@given(st.integers(min_value=0, max_value=99 * 10_000_000))
def test_every_render_form_round_trips(n: int) -> None:
    for form in available_forms(n):
        text = render_amount(n, form)
        assert parse_amount(text) == n, (form, text)


@given(st.integers(min_value=1, max_value=400).map(lambda q: q * 25))
def test_fraction_forms_round_trip_on_quarter_values(n: int) -> None:
    for form in ("hi_latn_fraction", "hi_deva_fraction"):
        if form in available_forms(n):
            assert parse_amount(render_amount(n, form)) == n
