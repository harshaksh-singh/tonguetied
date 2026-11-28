import pytest

from tonguetied.language import detect, reply_matches


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("I want to cancel my sleeper ticket, how much refund will I get?", "en"),
        ("Mera sleeper ka ticket cancel karna hai, kitna refund milega?", "hi-Latn"),
        ("bhai 3AC ticket hai 4500 ka, train kal hai", "hi-Latn"),
        ("मेरा स्लीपर का टिकट कैंसिल करना है, कितना रिफंड मिलेगा?", "hi-Deva"),
        ("मेरा 3AC टिकट ₹4,500 का है, PNR नहीं पता", "hi-Deva"),
    ],
)
def test_detect(text: str, lang: str) -> None:
    assert detect(text) == lang


def test_reply_matches_the_users_language() -> None:
    assert reply_matches("hi-Latn", "Aapko ₹4,380 refund milega, ₹120 cancellation charge katega.")
    assert not reply_matches("hi-Latn", "You will get a refund of ₹4,380 after a ₹120 charge.")  # switched to English
    assert not reply_matches("hi-Latn", "आपको ₹4,380 रिफंड मिलेगा।")  # switched script
    assert reply_matches("hi-Deva", "आपको ₹4,380 रिफंड मिलेगा, ₹120 कैंसिलेशन चार्ज कटेगा।")
    assert not reply_matches("hi-Deva", "Aapko ₹4,380 refund milega.")
    assert reply_matches("en", "You will get a refund of ₹4,380.")
    assert not reply_matches("en", "Aapko ₹4,380 refund milega, charge katega.")
    assert not reply_matches("en", "₹4,380")  # no letters at all
