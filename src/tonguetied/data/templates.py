"""Turn templates, per language. A refund template is a list of clauses with at most one slot each, so a clarify turn
is the same template with one required clause left out. Splits are by template: a test template's phrasing is never
seen in training.

Slots: {class} {status} {pax} {fare} {hours}. The Tatkal clause is added separately when the quota is Tatkal.
"""

from __future__ import annotations

from dataclasses import dataclass

from tonguetied.language import Lang

Split = str  # "train" | "dev" | "test"


@dataclass(frozen=True)
class RefundTemplate:
    id: str
    lang: Lang
    clauses: tuple[str, ...]
    split: Split


def _refund(lang: Lang, rows: list[tuple[str, ...]], dev: set[int], test: set[int]) -> list[RefundTemplate]:
    out = []
    for i, clauses in enumerate(rows, start=1):
        split = "test" if i in test else "dev" if i in dev else "train"
        out.append(RefundTemplate(f"{lang}-r{i:02d}", lang, clauses, split))
    return out


REFUND_TEMPLATES: list[RefundTemplate] = [
    *_refund(
        "hi-Latn",
        [
            (
                "Mera {class} ka ticket hai",
                "{status}",
                "{pax}",
                "{fare} ka liya tha",
                "train {hours} baad hai",
                "abhi cancel karun to kitna refund milega?",
            ),
            (
                "Bhai {hours} baad meri train hai",
                "{class} ka ticket",
                "{status}",
                "{pax}",
                "total {fare} diye the",
                "cancel karne pe kitna wapas aayega?",
            ),
            (
                "Refund calculate kar do please",
                "{class}",
                "ticket {status}",
                "{pax}",
                "fare {fare}",
                "departure mein {hours} baaki hain",
            ),
            (
                "Ticket cancel karna hai",
                "{class} hai",
                "{status}",
                "{pax}",
                "{fare} ka hai",
                "train {hours} mein chalegi",
                "kitna katega?",
            ),
            (
                "Sir mera {class} ka ticket hai",
                "keemat {fare}",
                "{status}",
                "{pax}",
                "safar {hours} baad hai",
                "cancel karun to kitne paise milenge?",
            ),
            (
                "{hours} baad ki train ka ticket cancel karna hai",
                "class {class}",
                "{status}",
                "{pax}",
                "{fare} pay kiye the",
                "refund kitna banega?",
            ),
            (
                "Kitna refund milega agar main abhi cancel karun?",
                "{class} ticket",
                "{status}",
                "{pax}",
                "amount {fare}",
                "train {hours} baad hai",
            ),
            (
                "Ghar walon ka ticket hai",
                "{class}",
                "{status}",
                "{pax}",
                "{fare} lage the",
                "train {hours} baad",
                "cancel karein to kitna wapas milega?",
            ),
            (
                "Yaar plan cancel ho gaya",
                "{class} ka ticket tha",
                "{status}",
                "{pax}",
                "{fare} ka",
                "train {hours} baad hai",
                "kitna paisa wapas aayega?",
            ),
            ("Refund ka hisaab bata do", "{pax}", "{class}", "{status}", "{fare}", "{hours} baad departure hai"),
        ],
        dev={8},
        test={9, 10},
    ),
    *_refund(
        "hi-Deva",
        [
            (
                "मेरा {class} का टिकट है",
                "{status}",
                "{pax}",
                "{fare} का लिया था",
                "ट्रेन {hours} बाद है",
                "अभी कैंसिल करूँ तो कितना रिफंड मिलेगा?",
            ),
            (
                "भाई {hours} बाद मेरी ट्रेन है",
                "{class} का टिकट",
                "{status}",
                "{pax}",
                "कुल {fare} दिए थे",
                "कैंसिल करने पर कितना वापस आएगा?",
            ),
            ("रिफंड बता दीजिए", "{class}", "टिकट {status}", "{pax}", "किराया {fare}", "प्रस्थान में {hours} बाकी हैं"),
            ("टिकट कैंसिल करना है", "{class} है", "{status}", "{pax}", "{fare} का है", "ट्रेन {hours} में चलेगी", "कितना कटेगा?"),
            (
                "सर मेरा {class} का टिकट है",
                "कीमत {fare}",
                "{status}",
                "{pax}",
                "यात्रा {hours} बाद है",
                "कैंसिल करूँ तो कितने पैसे मिलेंगे?",
            ),
            (
                "{hours} बाद की ट्रेन का टिकट कैंसिल करना है",
                "क्लास {class}",
                "{status}",
                "{pax}",
                "{fare} दिए थे",
                "रिफंड कितना बनेगा?",
            ),
            (
                "अगर मैं अभी कैंसिल करूँ तो कितना रिफंड मिलेगा?",
                "{class} टिकट",
                "{status}",
                "{pax}",
                "राशि {fare}",
                "ट्रेन {hours} बाद है",
            ),
            (
                "घरवालों का टिकट है",
                "{class}",
                "{status}",
                "{pax}",
                "{fare} लगे थे",
                "ट्रेन {hours} बाद है",
                "कैंसिल करें तो कितना वापस मिलेगा?",
            ),
            (
                "यार प्लान कैंसिल हो गया",
                "{class} का टिकट था",
                "{status}",
                "{pax}",
                "{fare} का",
                "ट्रेन {hours} बाद है",
                "कितना पैसा वापस आएगा?",
            ),
            ("रिफंड का हिसाब बता दो", "{pax}", "{class}", "{status}", "{fare}", "{hours} बाद प्रस्थान है"),
        ],
        dev={8},
        test={9, 10},
    ),
    *_refund(
        "en",
        [
            (
                "I have a {class} ticket",
                "{status}",
                "{pax}",
                "paid {fare}",
                "train leaves in {hours}",
                "how much refund if I cancel now?",
            ),
            (
                "My train is in {hours}",
                "{class} ticket",
                "{status}",
                "{pax}",
                "total fare {fare}",
                "what will I get back if I cancel?",
            ),
            ("Please calculate my refund", "{class}", "{status}", "{pax}", "fare {fare}", "departure in {hours}"),
            (
                "Need to cancel a ticket",
                "it's {class}",
                "{status}",
                "{pax}",
                "cost {fare}",
                "the train is in {hours}",
                "how much will be deducted?",
            ),
            (
                "Hi, I booked {class}",
                "price was {fare}",
                "{status}",
                "{pax}",
                "journey is {hours} away",
                "refund amount?",
            ),
            (
                "Cancelling a train ticket for a trip {hours} from now",
                "class {class}",
                "{status}",
                "{pax}",
                "I paid {fare}",
                "how much refund?",
            ),
            (
                "How much refund will I get if I cancel now?",
                "{class} ticket",
                "{status}",
                "{pax}",
                "amount {fare}",
                "train in {hours}",
            ),
            (
                "Booked for my family",
                "{class}",
                "{status}",
                "{pax}",
                "fare was {fare}",
                "leaves in {hours}",
                "refund if we cancel?",
            ),
            (
                "Plans changed",
                "had a {class} ticket",
                "{status}",
                "{pax}",
                "{fare}",
                "train is in {hours}",
                "how much do I get back?",
            ),
            ("Work out my refund", "{pax}", "{class}", "{status}", "{fare}", "departs in {hours}"),
        ],
        dev={8},
        test={9, 10},
    ),
]

# Questions about a rule: (topic, phrasings per language). Phrasing 1 of the listed topics is held out.
RULE_QUESTIONS: dict[str, dict[Lang, tuple[str, str]]] = {
    "tatkal": {
        "hi-Latn": (
            "Tatkal ticket cancel karne pe kuch paisa wapas milta hai?",
            "Tatkal wala confirm ticket cancel karun to refund milega kya?",
        ),
        "hi-Deva": ("तत्काल टिकट कैंसिल करने पर कुछ पैसा वापस मिलता है?", "तत्काल का कन्फर्म टिकट कैंसिल करूँ तो रिफंड मिलेगा क्या?"),
        "en": ("Do I get anything back if I cancel a Tatkal ticket?", "Is a confirmed Tatkal ticket refundable?"),
    },
    "rac": {
        "hi-Latn": ("RAC ticket cancel karne ke rules kya hain?", "RAC wala ticket kab tak cancel kar sakte hain?"),
        "hi-Deva": ("आरएसी टिकट कैंसिल करने के नियम क्या हैं?", "RAC टिकट कब तक कैंसिल कर सकते हैं?"),
        "en": ("What are the rules for cancelling an RAC ticket?", "Until when can I cancel an RAC ticket?"),
    },
    "waitlist": {
        "hi-Latn": (
            "Waiting ticket confirm nahi hua to paise ka kya hoga?",
            "Waitlist ticket cancel karun to kitna katta hai?",
        ),
        "hi-Deva": ("वेटिंग टिकट कन्फर्म नहीं हुआ तो पैसों का क्या होगा?", "वेटिंग टिकट कैंसिल करूँ तो कितना कटता है?"),
        "en": (
            "What happens to my money if my waitlisted ticket doesn't get confirmed?",
            "How much is deducted when cancelling a waitlisted ticket?",
        ),
    },
    "tdr": {
        "hi-Latn": ("TDR kya hota hai aur kab file karte hain?", "TDR se refund kab milta hai?"),
        "hi-Deva": ("TDR क्या होता है और कब फाइल करते हैं?", "TDR से रिफंड कब मिलता है?"),
        "en": ("What is a TDR and when should I file one?", "When can I get a refund through a TDR?"),
    },
    "cancellation_windows": {
        "hi-Latn": (
            "Cancellation charges kitne time pe kitne lagte hain?",
            "Kitne ghante pehle cancel karun to kam paisa katega?",
        ),
        "hi-Deva": ("कैंसिलेशन चार्ज कितने समय पर कितना लगता है?", "कितने घंटे पहले कैंसिल करूँ तो कम पैसा कटेगा?"),
        "en": (
            "How do cancellation charges change with time before departure?",
            "How early should I cancel to lose the least money?",
        ),
    },
    "chart": {
        "hi-Latn": (
            "Chart banne ke baad waiting ticket cancel ho sakta hai?",
            "Chart prepare hone ke baad online cancel kar sakte hain?",
        ),
        "hi-Deva": ("चार्ट बनने के बाद वेटिंग टिकट कैंसिल हो सकता है?", "चार्ट बनने के बाद ऑनलाइन कैंसिल कर सकते हैं?"),
        "en": (
            "Can I cancel a waitlisted ticket online after the chart is prepared?",
            "Is online cancellation possible after charting?",
        ),
    },
}
RULE_HELD_OUT = {"tatkal": "test", "tdr": "test", "chart": "dev"}

# TDR questions: (reason, phrasing per language). {n} is a delay in hours (always over 3).
TDR_QUESTIONS: list[tuple[str, dict[Lang, str], str]] = [
    (
        "train_late_over_3h",
        {
            "hi-Latn": "Train {n} ghante late thi isliye maine travel nahi kiya, TDR se refund milega?",
            "hi-Deva": "ट्रेन {n} घंटे लेट थी इसलिए मैंने यात्रा नहीं की, TDR से रिफंड मिलेगा?",
            "en": "The train was {n} hours late so I didn't travel, can I get a refund through TDR?",
        },
        "train",
    ),
    (
        "ac_failure",
        {
            "hi-Latn": "Poore safar mein AC kharab tha, TDR file kar sakte hain?",
            "hi-Deva": "पूरे सफर में AC खराब था, TDR फाइल कर सकते हैं?",
            "en": "The AC was broken for the whole journey, can I file a TDR?",
        },
        "train",
    ),
    (
        "missed_train",
        {
            "hi-Latn": "Meri train chhoot gayi, kya TDR file karke refund milega?",
            "hi-Deva": "मेरी ट्रेन छूट गई, क्या TDR फाइल करके रिफंड मिलेगा?",
            "en": "I missed my train, can I file a TDR for a refund?",
        },
        "train",
    ),
    (
        "changed_plans",
        {
            "hi-Latn": "Mera plan badal gaya aur train nikal gayi, TDR kar sakta hoon?",
            "hi-Deva": "मेरा प्लान बदल गया और ट्रेन निकल गई, TDR कर सकता हूँ?",
            "en": "My plans changed and the train has left, can I file a TDR?",
        },
        "train",
    ),
    (
        "train_terminated_short",
        {
            "hi-Latn": "Train beech mein hi terminate ho gayi, TDR banta hai kya?",
            "hi-Deva": "ट्रेन बीच में ही टर्मिनेट हो गई, TDR बनता है क्या?",
            "en": "The train terminated midway, does that qualify for a TDR?",
        },
        "test",
    ),
    (
        "train_diverted",
        {
            "hi-Latn": "Train divert ho gayi aur main destination nahi pahunch paaya, TDR milega?",
            "hi-Deva": "ट्रेन डायवर्ट हो गई और मैं गंतव्य तक नहीं पहुँच पाया, TDR मिलेगा?",
            "en": "The train was diverted and I couldn't reach my destination, will I get a TDR refund?",
        },
        "dev",
    ),
    (
        "lower_class_travel",
        {
            "hi-Latn": "Mujhe 2AC book kiya tha par 3AC mein bitha diya, TDR file karun?",
            "hi-Deva": "मैंने 2AC बुक किया था पर 3AC में बैठा दिया, TDR फाइल करूँ?",
            "en": "I booked 2AC but was put in 3AC, should I file a TDR?",
        },
        "train",
    ),
]

# Openers that vary the short question turns.
OPENERS: dict[Lang, tuple[str, ...]] = {
    "hi-Latn": ("", "Bhai, ", "Sir, ", "Ek sawaal hai, ", "Please batao, "),
    "hi-Deva": ("", "भाई, ", "सर, ", "एक सवाल है, ", "कृपया बताइए, "),
    "en": ("", "Hi, ", "Quick question: ", "Please tell me, ", "Hello, "),
}

# Words that show a clarifying question asks for a slot.
SLOT_KEYWORDS: dict[str, dict[Lang, tuple[str, ...]]] = {
    "travel_class": {
        "en": ("class", "coach", "sleeper", "ac", "chair"),
        "hi-Latn": ("class", "coach", "sleeper", "ac", "chair"),
        "hi-Deva": ("क्लास", "श्रेणी", "कोच", "स्लीपर", "एसी", "ac", "class"),
    },
    "ticket_status": {
        "en": ("status", "confirmed", "rac", "waitlist", "waiting", "cnf"),
        "hi-Latn": ("status", "confirm", "rac", "waiting", "waitlist", "cnf"),
        "hi-Deva": ("स्टेटस", "स्थिति", "कन्फर्म", "कंफर्म", "वेटिंग", "आरएसी", "rac", "status"),
    },
    "total_fare": {
        "en": ("fare", "amount", "price", "paid", "cost", "how much"),
        "hi-Latn": ("fare", "kiraya", "kitne ka", "kitne mein", "amount", "paise", "price", "pay", "kitna diya"),
        "hi-Deva": ("किराया", "कितने का", "कितने में", "राशि", "कीमत", "पैसे", "फेयर", "fare", "amount"),
    },
    "hours_before_departure": {
        "en": ("when", "departure", "time", "hours", "date", "leave", "depart"),
        "hi-Latn": ("kab", "time", "departure", "ghante", "baje", "date", "kitne din", "samay"),
        "hi-Deva": ("कब", "समय", "प्रस्थान", "घंटे", "तारीख", "कितने दिन", "टाइम", "बजे"),
    },
}
SLOT_KEYWORDS["passengers"] = {
    "en": ("how many", "passengers", "people", "travellers"),
    "hi-Latn": ("kitne log", "kitne passenger", "passengers", "kitne yatri"),
    "hi-Deva": ("कितने लोग", "कितने यात्री", "यात्री"),
}
CLAUSE_SLOTS = {
    "{class}": "travel_class",
    "{status}": "ticket_status",
    "{fare}": "total_fare",
    "{hours}": "hours_before_departure",
}
