"""Adversarial checks of the numeral parser: mixed forms, comma styles, signs, nukta spellings, context and size."""

import unicodedata
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tonguetied.numerals import (
    _EN_TENS,
    _EN_UNITS,
    amounts_in,
    available_forms,
    find_amounts,
    indian_commas,
    normalize_amount,
    parse_amount,
    render_amount,
)

relaxed = settings(deadline=None)

MIXED = [
    ("1.5 lakh", 150_000),
    ("1 lakh 20 hazaar", 120_000),
    ("1 lakh 20 thousand", 120_000),
    ("1 crore 20 lakh", 12_000_000),
    ("2.5L", 250_000),
    ("2.5lakh", 250_000),
    ("Rs.4500/-", 4500),
    ("rs.4,500/- only", 4500),
    ("INR 4,500.00", 4500),
    ("4500INR", 4500),
    ("४५००", 4500),
    ("₹ ४,५००/-", 4500),
    ("१.५ लाख", 150_000),
    ("साढ़े तीन हज़ार", 3500),  # letter + combining nukta
    ("साढे तीन हजार", 3500),  # no nukta
    ("सा\u095dे तीन ह\u095bार", 3500),  # precomposed ढ़ and ज़
    ("डे\u095d लाख", 150_000),
    ("दो करो\u095c", 20_000_000),
    ("दो ह\u200dज़ार", 2000),  # a zero-width joiner inside the word
    ("dedh sau", 150),
    ("derh sau", 150),
    ("sawa do lakh", 225_000),
    ("sawa 2 lakh", 225_000),
    ("saadhe 3 hazaar", 3500),
    ("paune teen sau", 275),
    ("dhai hazaar", 2500),
    ("ek rupaya", 1),
    ("pachaas rupaya", 50),
    ("रूपये ४५००", 4500),
    ("रू. 4500", 4500),
    ("twenty-five thousand", 25_000),
    ("ninety-nine rupees", 99),
    ("one lakh twenty-five thousand", 125_000),
    (".5 lakh", 50_000),
    ("Rs .5 lakh", 50_000),
    ("0.5 lakh", 50_000),
    ("₹.4500", 4500),  # a stray dot after the symbol is not a decimal point
    ("0", 0),
    ("₹0.00", 0),
    ("shunya rupaye", 0),
    ("zero", 0),
    ("₹1,00,00,00,000", 1_000_000_000),
    ("1,000,000,000", 1_000_000_000),
    ("100,00,000", 10_000_000),
    ("1000 crore", 10_000_000_000),
    ("99 crore 99 lakh", 999_900_000),
    ("45 k", 45_000),
    ("4.5 k", 4500),
    # refused rather than guessed
    ("-500", None),
    ("₹-500", None),
    ("-₹4,500", None),
    ("Rs -4500", None),
    ("\u22124500", None),
    ("4500,3", None),
    ("1,2,3", None),
    ("4,5000", None),
    ("4500 k liye", None),
    ("4500-5000", None),
    ("4500 aur 200", None),
    ("36 ghante", None),
    ("about 4500", None),
]


@pytest.mark.parametrize(("text", "value"), MIXED)
def test_mixed_forms(text: str, value: int | None) -> None:
    assert parse_amount(text) == (None if value is None else Decimal(value)), text


def test_a_comma_without_a_grouping_does_not_glue_numbers() -> None:
    assert [a.value for a in find_amounts("₹4500,3 ghante pehle")] == [4500, 3]
    assert [a.value for a in find_amounts("seats 1,2,3")] == [1, 2, 3]
    assert [a.value for a in find_amounts("4,500,3 log")] == [4500, 3]


def test_negative_strings_are_not_tool_amounts_but_magnitudes_are_still_found() -> None:
    assert normalize_amount("-4500") is None
    assert normalize_amount("₹-4,500") is None
    assert normalize_amount("Rs.4500/-") == 4500  # the trailing "/-" is not a sign
    assert normalize_amount(" 4500 ") == 4500
    # find_amounts reads magnitudes: "1-2 din" is a range and "-₹120" in a reply still states 120
    assert [a.value for a in find_amounts("Deduction: -₹120")] == [120]
    assert [a.value for a in find_amounts("1-2 din")] == [1, 2]


def test_hours_and_amounts_stay_apart() -> None:
    assert [a.value for a in find_amounts("₹4500 36 ghante pehle")] == [4500, 36]
    assert [a.value for a in find_amounts("36 ghante baad, 4500 rupaye")] == [36, 4500]
    assert [a.value for a in find_amounts("teen ghante pehle 4,500 ka ticket")] == [4500]  # a bare count is no amount
    assert [a.value for a in find_amounts("३६ घंटे पहले ₹४,५००")] == [36, 4500]


def test_spaced_k_after_thousands_is_hinglish_ke() -> None:
    [amount] = find_amounts("1500 k ticket ka refund")
    assert amount.value == 1500 and amount.text == "1500"
    [amount] = find_amounts("45 k ka ticket")
    assert amount.value == 45_000 and amount.text == "45 k"
    assert parse_amount("4500k") == 4_500_000  # written solid, k is still a suffix


def test_amounts_next_to_punctuation_and_emoji() -> None:
    for text in (
        "₹4,500🙏",
        "(₹4,500)",
        "₹4,500!",
        "₹4,500।",
        "Rs.4,500.",
        "₹4,500?",
        "4,500/-",
        '"4,500"',
        "4,500👍🏽",
    ):
        assert [a.value for a in find_amounts(text)] == [4500], text
        assert parse_amount(text.strip('()"')) in {Decimal(4500), None}


# --- properties -----------------------------------------------------------------------------------------------------

big = st.integers(min_value=0, max_value=10**13)


@relaxed
@given(big)
def test_every_render_form_round_trips_far_past_99_crore(n: int) -> None:
    for form in available_forms(n):
        text = render_amount(n, form)
        assert parse_amount(text) == n, (form, text)
        assert normalize_amount(text) == n, (form, text)


CONTEXTS = [
    "Mera ticket {} ka tha.",
    "Fare: {}, kal ki train",
    "({})",
    "{}🙏",
    "{}!!",
    "ticket {}। कल है",
    "{},3 ghante baad",
    "{}/- tha",
]


@relaxed
@given(st.integers(min_value=1, max_value=99 * 10_000_000), st.sampled_from(CONTEXTS))
def test_rendered_amounts_are_found_in_context(n: int, context: str) -> None:
    for form in available_forms(n):
        rendered = render_amount(n, form)
        text = context.format(rendered)
        offset = context.index("{}")
        found = [a for a in find_amounts(text, anchored_only=False) if a.value == n]
        assert found, (form, text, find_amounts(text, anchored_only=False))
        a = found[0]
        assert offset <= a.start and a.end <= offset + len(rendered), (form, text, a)
        if context.startswith("{},3"):
            assert Decimal(3) in amounts_in(text), (form, text)


@relaxed
@given(st.integers(min_value=0, max_value=10**15))
def test_western_and_indian_commas_read_the_same(n: int) -> None:
    assert parse_amount(f"{n:,}") == n
    assert parse_amount(indian_commas(n)) == n
    assert parse_amount(f"₹{n:,}.50") == Decimal(n) + Decimal("0.5")
    assert parse_amount(f"Rs.{indian_commas(n)}/-") == n


@relaxed
@given(st.integers(min_value=0, max_value=10**6), st.integers(min_value=0, max_value=10**6))
def test_numbers_split_by_a_comma_outside_a_grouping_stay_two(a: int, b: int) -> None:
    if a < 1000 and len(str(b)) == 3:
        return  # "12,345" is a grouping
    text = f"{a},{b}"
    assert [x.value for x in find_amounts(text)] == [a, b], text
    assert parse_amount(text) is None


@relaxed
@given(
    st.integers(min_value=1, max_value=10**9), st.sampled_from(["-{}", "- {}", "₹-{}", "-₹{}", "Rs. -{}", "\u2212{}"])
)
def test_a_minus_sign_is_never_dropped(n: int, template: str) -> None:
    for form in ("digits", "indian_commas"):
        text = template.format(render_amount(n, form))
        assert parse_amount(text) is None, text
        assert normalize_amount(text) is None, text


@relaxed
@given(st.integers(min_value=1, max_value=99 * 10_000_000))
def test_devanagari_spelling_noise_does_not_change_the_value(n: int) -> None:
    for form in ("hi_deva_words", "hi_deva_fraction"):
        if form not in available_forms(n):
            continue
        text = render_amount(n, form)
        variants = {
            unicodedata.normalize("NFC", text),
            unicodedata.normalize("NFD", text),
            text.replace("\u093c", ""),  # nukta dropped
            text.replace("ज\u093c", "\u095b").replace("ड\u093c", "\u095c").replace("ढ\u093c", "\u095d"),  # precomposed
            text.replace("\u0901", "\u0902"),  # chandrabindu as anusvara
        }
        for variant in variants:
            assert parse_amount(variant) == n, (form, variant.encode("unicode_escape"))


@relaxed
@given(
    st.sampled_from(sorted(_EN_TENS)),
    st.integers(min_value=1, max_value=9),
    st.sampled_from(["", " thousand", " lakh"]),
)
def test_hyphenated_english_tens(tens: str, unit: int, mult: str) -> None:
    scale = {"": 1, " thousand": 1000, " lakh": 100_000}[mult]
    expected = (_EN_TENS[tens] + unit) * scale
    assert parse_amount(f"{tens}-{_EN_UNITS[unit]}{mult}") == expected
    assert parse_amount(f"{tens} {_EN_UNITS[unit]}{mult}") == expected


@relaxed
@given(st.integers(min_value=0, max_value=99 * 10_000_000), st.integers(min_value=0, max_value=99))
def test_decimals_keep_their_value(n: int, paise: int) -> None:
    assert parse_amount(f"₹{indian_commas(n)}.{paise:02d}") == Decimal(n) + Decimal(paise) / 100
    assert parse_amount(f"{n}.{paise:02d} rupaye") == Decimal(n) + Decimal(paise) / 100


@relaxed
@given(st.text(max_size=60))
def test_parser_never_raises(text: str) -> None:
    find_amounts(text)
    amounts_in(text)
    value = parse_amount(text)
    assert value is None or value >= 0
    for a in find_amounts(text, anchored_only=False):
        assert 0 <= a.start < a.end <= len(text) and a.text == text[a.start : a.end]
