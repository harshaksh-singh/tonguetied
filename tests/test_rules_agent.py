"""The rules baseline: slot filling from the last user message, and the reply language over the conversation."""

from __future__ import annotations

from typing import Any

import pytest

from tonguetied.language import Lang
from tonguetied.policies import CLARIFY_TEXT
from tonguetied.rules_agent import respond
from tonguetied.serve.agent import Model, Router, run_turn

# each opening turn has class, status and time but no fare, so the agent asks for the fare first
OPENERS: dict[Lang, str] = {
    "hi-Latn": "Mera 3AC ka ticket confirm hai, train 30 ghante baad hai, kitna milega?",
    "hi-Deva": "मेरा 3AC का टिकट कन्फर्म है, ट्रेन 30 घंटे बाद है, कितना मिलेगा?",
    "en": "My 3AC ticket is confirmed and the train leaves in 30 hours. How much will I get back?",
}
BARE = ("3AC", "4500", "₹4,500", "2", "sleeper", "ok")


def _user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def _assistant(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


@pytest.mark.parametrize("lang", list(OPENERS))
def test_opening_turn_asks_for_the_fare_in_the_users_language(lang: Lang) -> None:
    turn = respond([_user(OPENERS[lang])])
    assert not turn.tool_calls
    assert turn.content == CLARIFY_TEXT["total_fare"][lang]


@pytest.mark.parametrize("bare", BARE)
@pytest.mark.parametrize("lang", list(OPENERS))
def test_a_bare_clarify_answer_keeps_the_language_of_the_conversation(lang: Lang, bare: str) -> None:
    # the agent reads slots from the last message only, so a bare answer leaves something missing and it asks again:
    # the question must be in the language of the opening turn, not English
    messages = [_user(OPENERS[lang]), _assistant(CLARIFY_TEXT["total_fare"][lang]), _user(bare)]
    turn = respond(messages)
    assert not turn.tool_calls
    assert turn.content in {texts[lang] for texts in CLARIFY_TEXT.values()}, (lang, bare, turn.content)


def test_the_latest_message_with_a_language_signal_wins() -> None:
    messages = [
        _user(OPENERS["hi-Latn"]),
        _assistant(CLARIFY_TEXT["total_fare"]["hi-Latn"]),
        _user("Sorry, can you answer in English please?"),
        _assistant("Sure."),
        _user("4500"),
    ]
    assert respond(messages).content == CLARIFY_TEXT["travel_class"]["en"]


def test_a_bare_first_message_is_answered_in_english() -> None:
    assert respond([_user("4500")]).content == CLARIFY_TEXT["travel_class"]["en"]


@pytest.mark.parametrize("bare", BARE)
@pytest.mark.parametrize("lang", list(OPENERS))
def test_served_rules_agent_raises_no_language_mismatch_on_a_bare_answer(lang: Lang, bare: str) -> None:
    history = [_user(OPENERS[lang]), _assistant(CLARIFY_TEXT["total_fare"][lang])]
    reply = run_turn(Router(Model("rules", respond)), history, bare)
    assert reply.lang == lang
    assert not reply.flags["language_mismatch"], (lang, bare, reply.text)
