"""Adversarial checks of the language detector: short messages, code-mixing, stray words, numbers only."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tonguetied.data.generate import generate
from tonguetied.language import HINGLISH_MARKERS, LANGS, conversation_lang, detect, reply_matches

relaxed = settings(deadline=None)
USER_TEXTS = sorted({e.user_text for e in generate()})


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        # short messages
        ("ok", "en"),
        ("thank you", "en"),
        ("haan", "hi-Latn"),
        ("haan ji", "hi-Latn"),
        ("theek hai", "hi-Latn"),
        ("nahi", "hi-Latn"),
        ("हाँ", "hi-Deva"),
        ("ठीक है", "hi-Deva"),
        ("ok सर", "hi-Deva"),
        # Hindi in Devanagari around English loanwords in Latin letters
        ("मेरा ticket cancel करो", "hi-Deva"),
        ("ticket cancel करो", "hi-Deva"),
        ("मेरा 3AC ticket ₹4,500 का है", "hi-Deva"),
        ("I need रिफंड", "hi-Deva"),
        # Hinglish with a Devanagari word: the Latin Hindi leads
        ("ticket कैंसिल karna hai", "hi-Latn"),
        ("mera टिकट cancel karna hai", "hi-Latn"),
        # English with one Hindi word, or one Devanagari name
        ("I want to cancel my ticket for kal", "en"),
        ("Please tell me the refund ji", "en"),
        ("My train from दिल्ली is tomorrow, how much refund will I get?", "en"),
        ("Can I cancel my ticket na?", "en"),
        # numbers and symbols only: no evidence of Hindi
        ("4500", "en"),
        ("₹4,500", "en"),
        ("३६", "en"),
        ("🙏", "en"),
        ("", "en"),
        ("PNR 1234567890", "en"),
    ],
)
def test_detect_edge_cases(text: str, lang: str) -> None:
    assert detect(text) == lang


def test_thanks_bhai_is_a_latin_script_label() -> None:
    # "bhai" is used in Indian English too; either Latin label is defensible, Devanagari is not
    assert detect("thanks bhai") in {"en", "hi-Latn"}


def test_a_reply_with_no_letters_matches_no_one() -> None:
    for lang in LANGS:
        assert not reply_matches(lang, "₹4,380")
        assert not reply_matches(lang, "")


@relaxed
@given(st.text(max_size=80))
def test_detect_and_reply_matches_are_total(text: str) -> None:
    assert detect(text) in LANGS
    for lang in LANGS:
        assert reply_matches(lang, text) in {True, False}


@relaxed
@given(st.sampled_from(USER_TEXTS), st.sampled_from([" 4500", " ₹4,380!", " 🙏", " १२३", " (36)", "...", " 3"]))
def test_digits_symbols_and_emoji_do_not_change_the_language(text: str, noise: str) -> None:
    assert detect(text + noise) == detect(text)
    assert detect(noise + " " + text) == detect(text)


@relaxed
@given(st.sampled_from(USER_TEXTS))
def test_letter_case_does_not_change_the_language(text: str) -> None:
    assert detect(text.upper()) == detect(text) == detect(text.lower())


latin_markers = st.lists(st.sampled_from(sorted(HINGLISH_MARKERS)), min_size=2, max_size=8)
english_words = st.lists(
    st.sampled_from(["the", "ticket", "refund", "train", "cancel", "how", "much", "will", "get", "my", "please"]),
    min_size=1,
    max_size=12,
)


@relaxed
@given(latin_markers, english_words)
def test_two_hinglish_markers_make_latin_text_hinglish(markers: list[str], english: list[str]) -> None:
    assert detect(" ".join(english + markers)) == "hi-Latn"


@relaxed
@given(english_words)
def test_plain_english_is_english_and_not_a_hindi_reply(words: list[str]) -> None:
    text = " ".join(words)
    assert detect(text) == "en"
    assert reply_matches("en", text)
    assert not reply_matches("hi-Latn", text)
    assert not reply_matches("hi-Deva", text)


@relaxed
@given(st.lists(st.sampled_from(["आपको", "रिफंड", "मिलेगा", "टिकट", "कटेगा", "घंटे", "पहले"]), min_size=1, max_size=10))
def test_devanagari_text_is_hi_deva_and_only_matches_hi_deva(words: list[str]) -> None:
    text = " ".join(words)
    assert detect(text) == "hi-Deva"
    assert reply_matches("hi-Deva", text)
    assert not reply_matches("hi-Latn", text)
    assert not reply_matches("en", text)


# --- the language over a conversation ---------------------------------------------------------------------------------

HINGLISH_TURN = "Mera 3AC ka ticket confirm hai, kitna milega?"
DEVA_TURN = "मेरा टिकट कन्फर्म है, कितना मिलेगा?"
EN_TURN = "My ticket is confirmed, how much will I get?"


def _u(text: str) -> dict[str, str]:
    return {"role": "user", "content": text}


@pytest.mark.parametrize("bare", ["3AC", "4500", "₹4,500", "2", "sleeper", "ok", "SL", "  ", "2 AC"])
@pytest.mark.parametrize(("opener", "lang"), [(HINGLISH_TURN, "hi-Latn"), (DEVA_TURN, "hi-Deva"), (EN_TURN, "en")])
def test_a_bare_answer_keeps_the_earlier_language(opener: str, lang: str, bare: str) -> None:
    messages = [_u(opener), {"role": "assistant", "content": "Fare?"}, _u(bare)]
    assert conversation_lang(messages) == lang


def test_conversation_lang_reads_the_latest_message_with_a_signal() -> None:
    assert conversation_lang([_u(HINGLISH_TURN), _u(EN_TURN)]) == "en"
    assert conversation_lang([_u(EN_TURN), _u(HINGLISH_TURN), _u("3AC")]) == "hi-Latn"
    assert conversation_lang([_u(HINGLISH_TURN), _u("हाँ")]) == "hi-Deva"  # one Devanagari word is a signal
    assert conversation_lang([_u(DEVA_TURN), _u("haan ji")]) == "hi-Latn"


def test_conversation_lang_ignores_other_roles_and_non_text_content() -> None:
    messages = [
        {"role": "system", "content": "Aap ek railway refund assistant hain, hamesha Hinglish mein bolo."},
        _u(EN_TURN),
        {"role": "assistant", "content": "Aapka ticket kaunsi class ka hai?"},
        {"role": "tool", "content": '{"note": "kitna milega"}'},
        {"role": "user", "content": None},
        {"role": "user", "content": [{"type": "text", "text": HINGLISH_TURN}]},
        _u("4500"),
    ]
    assert conversation_lang(messages) == "en"


def test_conversation_lang_with_no_signal_is_english() -> None:
    assert conversation_lang([]) == "en"
    assert conversation_lang([_u("4500"), _u("3AC")]) == "en"
    assert conversation_lang([{"role": "system", "content": HINGLISH_TURN}]) == "en"


@relaxed
@given(st.sampled_from(USER_TEXTS), st.sampled_from(["3AC", "4500", "₹4,500", "2", "sleeper", "SL", "ok"]))
def test_a_bare_answer_never_changes_the_language_of_a_dataset_turn(text: str, bare: str) -> None:
    before = conversation_lang([_u(text)])
    assert conversation_lang([_u(text), _u(bare)]) == before
