import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tonguetied.numerals import available_forms, render_amount
from tonguetied.serve.redact import _luhn_ok, _verhoeff_ok, redact

_TO_DEVA = str.maketrans("0123456789", "०१२३४५६७८९")


def _with_check_digit(body: str, ok) -> str:
    return next(body + d for d in "0123456789" if ok(body + d))


REDACTED = [
    # mobile numbers
    ("call 9876543210", "call [phone]"),
    ("+91 98765 43210", "[phone]"),
    ("+91-98765-43210", "[phone]"),
    ("+919876543210", "[phone]"),
    ("+91 9876543210 pe call karo", "[phone] pe call karo"),
    ("0091 98765 43210", "[phone]"),
    ("(+91) 98765 43210", "[phone]"),
    ("+91.98765.43210", "[phone]"),
    ("098765-43210", "[phone]"),
    ("09876543210", "[phone]"),
    ("91 98765 43210", "[phone]"),
    ("phone 98765 43210", "phone [phone]"),
    ("0 98765 43210", "[phone]"),
    ("98765-43210", "[phone]"),
    ("98765.43210", "[phone]"),
    ("98765 - 43210", "[phone]"),
    ("987-654-3210", "[phone]"),
    ("9876.543.210", "[phone]"),
    ("mob 98765 43210", "mob [phone]"),
    ("98765​43210", "[phone]"),
    ("98765–43210", "[phone]"),
    ("call 98 76 54 32 10", "call [phone]"),
    ("call karo 98 76 54 32 10", "call karo [phone]"),
    ("mera number hai 987 654 3210", "mera number hai [phone]"),
    ("whatsapp: 98-765-432-10", "whatsapp: [phone]"),
    ("९८७६५४३२१०", "[phone]"),
    ("०९८७६५ ४३२१०", "[phone]"),
    ("+९१ ९८७६५ ४३२१०", "[phone]"),
    ("मेरा नंबर ९८७६५ ४३२१० है", "मेरा नंबर [phone] है"),
    ("फोन: 98765 43210", "फोन: [phone]"),
    ("৯৮৭৬৫৪৩২১০", "[phone]"),  # Bengali digits
    ("９８７６５４３２１０", "[phone]"),  # fullwidth
    # landlines
    ("022 2345 6789", "[phone]"),
    ("022-23456789", "[phone]"),
    ("+91 22 2345 6789", "[phone]"),
    # PNR
    ("PNR 4523891234", "PNR [pnr]"),
    ("PNR: 123-456-7890", "PNR: [pnr]"),
    ("PNR no. 452 389 1234", "PNR no. [pnr]"),
    ("pnr 45 23 89 12 34", "pnr [pnr]"),
    ("P.N.R. 4523891234", "P.N.R. [pnr]"),
    ("mera PNR hai 452-389-1234", "mera PNR hai [pnr]"),
    ("पीएनआर ४५२३८९१२३४", "पीएनआर [pnr]"),
    ("123-456-7890 wala ticket", "[pnr] wala ticket"),
    ("452-3891234", "[pnr]"),
    ("4523891234", "[pnr]"),
    ("452 389 1234", "[pnr]"),
    ("ticket 452 389 1234 ka", "ticket [pnr] ka"),
    ("४५२ ३८९ १२३४", "[pnr]"),
    # Aadhaar, PAN, cards, bank details, UPI, email
    ("aadhaar 1234 5678 9012", "aadhaar [aadhaar]"),
    ("aadhar no: 1234 5678 9012", "aadhar no: [aadhaar]"),
    ("आधार 1234 5678 9012", "आधार [aadhaar]"),
    ("1234-5678-9012", "[aadhaar]"),
    ("1234.5678.9012", "[aadhaar]"),
    ("123456789012", "[aadhaar]"),
    ("PAN ABCDE1234F hai", "PAN [pan] hai"),
    ("pan abcde1234f", "pan [pan]"),
    ("4111 1111 1111 1111", "[card]"),
    ("4111-1111-1111-1111", "[card]"),
    ("4111111111111111", "[card]"),
    ("3782 822463 10005", "[card]"),
    ("IFSC HDFC0001234", "IFSC [ifsc]"),
    ("ifsc sbin0012345", "ifsc [ifsc]"),
    ("account no 123456789012", "account no [account]"),
    ("a/c: 0123 4567 8901 23", "a/c: [account]"),
    ("pay to name@okhdfcbank", "pay to [upi]"),
    ("9876543210@ybl", "[upi]"),
    ("ravi.kumar-1@oksbi.", "[upi]."),
    ("mail a.b@x.in", "mail [email]"),
    ("mail a.b+tt@mail.example.co.in.", "mail [email]."),
    ("ref 123456789012345678901234", "ref [id]"),
]


@pytest.mark.parametrize(("text", "expected"), REDACTED)
def test_identifiers_are_redacted(text: str, expected: str) -> None:
    assert redact(text) == expected


KEPT = [
    "₹1,50,000 ka ticket",
    "1,23,45,678",
    "₹18,84,240",
    "150,000",
    "1,000,000,000",
    "4500",
    "Rs. 4,500/-",
    "18 lakh 84 hazaar 240",
    "athaarah lakh chauraasi hazaar do sau chaalees",
    "3.5k",
    "1.5L",
    "४५०० रुपये",
    "₹४,५००",
    "12/11/2026",
    "12-11-2026",
    "12.11.2026",
    "2026-11-12",
    "12-11-2026 10:30",
    "12-11-2026 1030 1200 hrs",
    "train 12951",
    "train no 12951, 12952 wapas",
    "12951 12952",
    "12951/12952",
    "10:30 baje",
    "22:45",
    "5.30 pm",
    "3AC 4500",
    "B2 34 aur 35",
    "2 log, 30 ghante",
    "1500 1500 2000",  # three fares, not an Aadhaar
    "1500 1500 2006",
    "account mein 1,50,000 aaye",
    "PNR abhi nahi pata, fare 4500",
    "@IRCTC ko tag kiya",
]


@pytest.mark.parametrize("text", KEPT)
def test_amounts_dates_times_and_train_numbers_survive(text: str) -> None:
    assert redact(text) == text


def test_a_full_message_keeps_its_amounts_and_loses_its_identifiers() -> None:
    msg = (
        "PNR: 452-389-1234, train 12951 on 12/11/2026 at 16:35, 2 log, ₹4,500 each (total 9,000). "
        "Call +91 98765 43210 or pay 98765@ybl; refund 1,50,000 to a/c 123456789012 IFSC HDFC0001234."
    )
    assert redact(msg) == (
        "PNR: [pnr], train 12951 on 12/11/2026 at 16:35, 2 log, ₹4,500 each (total 9,000). "
        "Call [phone] or pay [upi]; refund 1,50,000 to a/c [account] IFSC [ifsc]."
    )


def test_unredacted_text_keeps_the_users_own_digits() -> None:
    assert redact("₹४,५०० का टिकट, फोन ९८७६५४३२१०") == "₹४,५०० का टिकट, फोन [phone]"


def test_checksums() -> None:
    assert _verhoeff_ok("2363") and not _verhoeff_ok("2364")
    assert _luhn_ok("4111111111111111") and not _luhn_ok("4111111111111112")


def test_fare_lists_are_kept_only_when_they_fail_the_checksum() -> None:
    # fare-shaped, but a valid Aadhaar / card number: redacted
    assert _verhoeff_ok("150015001010") and redact("1500 1500 1010") == "[aadhaar]"
    assert _luhn_ok("1500150020001000") and redact("1500 1500 2000 1000") == "[card]"
    # fare-shaped and failing the checksum: four fares
    assert not _luhn_ok("1500150020002000") and redact("fares 1500 1500 2000 2000") == "fares 1500 1500 2000 2000"
    # space-separated 4-4-4 needs the checksum whatever the groups look like; hyphens and dots do not
    assert not _verhoeff_ok("150015002006") and redact("1500 1500 2006") == "1500 1500 2006"
    assert redact("1500-1500-2000") == "[aadhaar]"
    assert redact("1500.1500.2006") == "[aadhaar]"


# --- marker-adjacent identifiers and space-separated look-alikes ----------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Rs 9876543210", "Rs [phone]"),
        ("Rs. 9876543210", "Rs. [phone]"),
        ("₹ 9876543210", "₹ [phone]"),
        ("₹9876543210", "₹[phone]"),
        ("INR 9876543210", "INR [phone]"),
        ("train no 9876543210", "train no [phone]"),
        ("train 9876543210", "train [phone]"),
        ("gaadi 9876543210", "gaadi [phone]"),
        ("Rs 4523891234", "Rs [pnr]"),
        ("Rs 452 389 1234", "Rs [pnr]"),
        ("₹ 123456789012", "₹ [aadhaar]"),
        ("Rs 12345678901234567", "Rs [card]"),
        ("Rs 12345678901234567890", "Rs [id]"),
    ],
)
def test_long_numbers_after_an_amount_or_train_marker_are_redacted(text: str, expected: str) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Rs 987654321",  # nine digits: still an amount
        "₹ 98,76,54,321",
        "train 64011 64012",
        "train no 64011 64012",
        "gaadi 12951",
    ],
)
def test_amounts_and_train_numbers_after_a_marker_survive(text: str) -> None:
    assert redact(text) == text


def test_spaced_aadhaar_after_a_marker_is_redacted_when_it_checks_out() -> None:
    d = _with_check_digit("23456789012", _verhoeff_ok)
    assert redact(f"₹ {d[:4]} {d[4:8]} {d[8:]}") == "₹ [aadhaar]"
    assert redact("₹ 1234 5678 9012") == "₹ 1234 5678 9012"  # fails the checksum: three amounts


@pytest.mark.parametrize(
    "text",
    [
        "65000 70000",
        "refund 75000 12000",
        "fare 65000 aur 70000, total 65000 70000",
        "98765 43210",  # two amounts unless labelled or prefixed
        "time 0930 1030 1130",
        "0930 1030 1130 wali trains",
        "fare 450 300 1200",
        "tickets 150 250 4500",
    ],
)
def test_space_separated_amounts_and_times_survive(text: str) -> None:
    assert redact(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("call 65000 70000", "call [phone]"),
        ("mobile: 75000 12000", "mobile: [phone]"),
        ("+91 65000 70000", "[phone]"),
        ("0 65000 70000", "[phone]"),
        ("065000 70000", "[phone]"),
        ("65000-70000", "[phone]"),
        ("98765​43210", "[phone]"),
        ("aadhaar 0930 1030 1130", "aadhaar [aadhaar]"),
        ("0930-1030-1130", "[aadhaar]"),
        ("093010301130", "[aadhaar]"),
        ("452 389 1234", "[pnr]"),
        ("pnr hai 452 389 1234", "pnr hai [pnr]"),
    ],
)
def test_space_separated_identifiers_with_evidence_are_redacted(text: str, expected: str) -> None:
    assert redact(text) == expected


def test_spaced_twelve_digits_with_a_valid_checksum_are_an_aadhaar() -> None:
    d = _with_check_digit("98765432101", _verhoeff_ok)
    assert redact(f"id {d[:4]} {d[4:8]} {d[8:]} hai") == "id [aadhaar] hai"


def test_train_numbers_after_train_are_not_phones() -> None:
    assert redact("train no 64011 64012") == "train no 64011 64012"
    assert redact("ट्रेन नंबर 64011 64012") == "ट्रेन नंबर 64011 64012"
    assert redact("call 64011 64012") == "call [phone]"


# --- properties -----------------------------------------------------------------------------------------------------

MAX_AMOUNT = 10**9 - 1  # amounts have at most 9 digits; a bare 10-digit run is a PNR or a phone


@st.composite
def rendered_amounts(draw: st.DrawFn) -> str:
    n = draw(st.integers(min_value=0, max_value=MAX_AMOUNT))
    return render_amount(n, draw(st.sampled_from(available_forms(n))))


AMOUNT_TEMPLATES = [
    "{a}",
    "{a} ka ticket tha",
    "fare {a}, kitna milega?",
    "train 12951, 12/11/2026, 10:30 baje, {a} diye",
    "{a} aur {b}",
    "{a}, {b}",
    "PNR abhi nahi pata, {a} ka ticket, 2 log",
    "मैंने {a} दिए थे",
    "refund {a}?",
]


@settings(max_examples=400, deadline=None)
@given(a=rendered_amounts(), b=rendered_amounts(), template=st.sampled_from(AMOUNT_TEMPLATES))
def test_rendered_amounts_are_never_altered(a: str, b: str, template: str) -> None:
    text = template.format(a=a, b=b)
    assert redact(text) == text


@st.composite
def mobiles(draw: st.DrawFn) -> str:
    d = str(draw(st.integers(6, 9))) + "".join(str(draw(st.integers(0, 9))) for _ in range(9))
    sep = draw(st.sampled_from([" ", "-", ".", " - "]))
    body = draw(
        st.sampled_from(
            [d, d[:5] + sep + d[5:]]
            + ([d[:3] + sep + d[3:6] + sep + d[6:], d[:4] + sep + d[4:7] + sep + d[7:]] if sep != " " else [])
        )
    )
    prefixes = ["", "+91 ", "+91-", "+91", "0091 ", "(+91) ", "0", "91 "]
    if body == d[:5] + " " + d[5:]:  # a bare "98765 43210" reads as two amounts without a prefix
        prefixes.remove("")
    return draw(st.sampled_from(prefixes)) + body


@st.composite
def identifiers(draw: st.DrawFn) -> tuple[str, str]:
    def digits(k: int) -> str:
        return "".join(str(draw(st.integers(0, 9))) for _ in range(k))

    kind = draw(st.sampled_from(["phone", "pnr", "aadhaar", "card", "upi", "email", "pan"]))
    if kind == "phone":
        value = draw(mobiles())
    elif kind == "pnr":
        d = digits(10)
        value = "PNR " + draw(st.sampled_from([d, f"{d[:3]}-{d[3:6]}-{d[6:]}", f"{d[:3]} {d[3:6]} {d[6:]}"]))
    elif kind == "aadhaar":
        d = _with_check_digit(str(draw(st.integers(2, 9))) + digits(10), _verhoeff_ok)
        value = draw(st.sampled_from([d, f"{d[:4]} {d[4:8]} {d[8:]}", f"{d[:4]}-{d[4:8]}-{d[8:]}"]))
    elif kind == "card":
        d = _with_check_digit("4" + digits(14), _luhn_ok)
        value = draw(st.sampled_from([d, " ".join(d[i : i + 4] for i in range(0, 16, 4))]))
    elif kind == "upi":
        value = (
            draw(st.sampled_from(["ravi.k", "9876543210", "user_12"]))
            + "@"
            + draw(st.sampled_from(["okhdfcbank", "ybl", "paytm", "oksbi", "upi"]))
        )
    elif kind == "email":
        value = "ravi.k" + digits(3) + "@example.co.in"
    else:
        value = "ABCDE" + digits(4) + "F"
    if kind in {"phone", "pnr", "aadhaar", "card"} and draw(st.booleans()):
        value = value.translate(_TO_DEVA)
    return kind, value


ID_TEMPLATES = [
    "{a} ka ticket, {id}",
    "{id} hai, fare {a}",
    "mera {id}, {a} refund kab aayega",
    "{a} aur {b} diye; details: {id}.",
]


@settings(max_examples=400, deadline=None)
@given(a=rendered_amounts(), b=rendered_amounts(), ident=identifiers(), template=st.sampled_from(ID_TEMPLATES))
def test_identifiers_go_and_amounts_stay(a: str, b: str, ident: tuple[str, str], template: str) -> None:
    kind, value = ident
    out = redact(template.format(a=a, b=b, id=value))
    assert f"[{kind}]" in out
    assert value.removeprefix("PNR ") not in out
    assert out == template.format(a=a, b=b, id=f"PNR [{kind}]" if kind == "pnr" else f"[{kind}]")


@settings(deadline=None)
@given(st.text(alphabet="0123456789 +-.,()@:₹abcPNRxyz०९ ", max_size=80))
def test_redaction_is_idempotent_and_never_adds_digits(text: str) -> None:
    out = redact(text)
    assert redact(out) == out
    assert sum(c.isdigit() for c in out) <= sum(c.isdigit() for c in text)
