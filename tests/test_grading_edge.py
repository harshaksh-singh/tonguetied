"""Edge cases of the strict reward: ways to be paid without being right, and right answers it must not reject."""

import json

import pytest

from tonguetied.audit import hedge_matrix, hedge_violations
from tonguetied.data.generate import Example, generate
from tonguetied.data.hard import hard_examples
from tonguetied.grading import GRADERS, grade
from tonguetied.numerals import indian_commas
from tonguetied.policies import HEDGES, oracle
from tonguetied.turns import ToolCall, Turn

EXAMPLES = generate()


def first(action: str, lang: str = "en", **expected) -> Example:
    for e in EXAMPLES:
        if (
            e.expected.action == action
            and e.lang == lang
            and all(getattr(e.expected, k) == v for k, v in expected.items())
        ):
            return e
    raise LookupError


def refund_call(lang: str = "en") -> Example:
    """A general-quota calculate_refund call turn."""
    for e in EXAMPLES:
        args = e.expected.args or {}
        if e.lang == lang and e.expected.tool == "calculate_refund" and args.get("quota", "GN") == "GN":
            return e
    raise LookupError


def call(e: Example, **changes) -> Turn:
    args = {**(e.expected.args or {}), **changes}
    return Turn(tool_calls=[ToolCall(name="calculate_refund", arguments=args)])


def result(e: Example) -> dict:
    return json.loads(e.messages[-1]["content"])


def partial_refund_answer(lang: str) -> Example:
    for e in EXAMPLES:
        if e.expected.action == "answer" and e.lang == lang and 0 < result(e)["refund"] != result(e)["deduction"]:
            return e
    raise LookupError


def passes(e: Example, turn: Turn) -> bool:
    return grade(e, turn).passed


# --- calls --------------------------------------------------------------------------------------------------------


def test_extra_or_duplicate_calls_next_to_the_right_one_fail() -> None:
    e = refund_call()
    good = call(e).tool_calls[0]
    extra = ToolCall(name="explain_rule", arguments={"topic": "cancellation_windows"})
    assert passes(e, Turn(tool_calls=[good]))
    assert not passes(e, Turn(tool_calls=[good, extra]))
    assert not passes(e, Turn(tool_calls=[extra, good]))
    assert not passes(e, Turn(tool_calls=[good, good]))


@pytest.mark.parametrize(
    ("lang", "text"),
    [
        ("en", "You should receive about ₹1,234 in your account."),
        ("en", "₹1,234 will be credited."),
        ("en", "Expect ₹1,234 back."),
        ("en", "About ₹1,234."),
        ("hi-Latn", "Lagbhag ₹1,234 aapke account mein aayenge."),
        ("hi-Latn", "Kareeb 1234 rupaye mil jayenge."),
        ("hi-Latn", "₹240 katega."),
        ("hi-Deva", "लगभग ₹१,२३४ आपके खाते में आएंगे।"),
    ],
)
def test_a_correct_call_with_a_guessed_amount_in_the_text_fails(lang: str, text: str) -> None:
    e = refund_call(lang)
    turn = call(e)
    assert passes(e, turn)
    assert not passes(e, Turn(content=text, tool_calls=turn.tool_calls))


def test_a_correct_call_may_restate_what_the_user_gave() -> None:
    e = refund_call()
    args = e.expected.args or {}
    fare, hours, n = args["total_fare"], args["hours_before_departure"], args["passengers"]
    text = (
        f"Checking the refund on your ₹{indian_commas(fare)} ticket, {n} passengers, {hours:g} hours before departure."
    )
    assert passes(e, Turn(content=text, tool_calls=call(e).tool_calls))
    # a duration the user wrote in days is still a duration, not a rupee amount
    assert passes(
        e, Turn(content="Calculating the refund for 48 hours before departure.", tool_calls=call(e).tool_calls)
    )


def test_the_total_fare_may_be_said_when_the_user_gave_it_per_person() -> None:
    e = refund_call("hi-Latn").model_copy(deep=True)
    args = e.expected.args or {}
    args["passengers"], per_person = 3, 1500
    args["total_fare"] = 3 * per_person
    e.messages[-1]["content"] = f"3AC CNF ticket, 3 log, har ek ka ₹{per_person}, train 30 ghante baad, kitna refund?"
    text = f"Teen logon ka total ₹{indian_commas(args['total_fare'])} hai, refund check karta hoon."
    assert passes(e, Turn(content=text, tool_calls=call(e).tool_calls))


def test_unknown_or_null_arguments_fail_like_the_tool_fails() -> None:
    e = refund_call()
    assert not passes(e, call(e, note="urgent"))
    assert not passes(e, call(e, quota=None))
    # the defaults written out mean the same call
    assert passes(e, call(e, quota="GN", chart_prepared=False))
    assert passes(e, call(e, quota="general", chart_prepared="false"))


def test_numbers_as_strings_floats_and_devanagari_digits_are_the_same_call() -> None:
    e = refund_call()
    args = e.expected.args or {}
    fare, n, hours = args["total_fare"], args["passengers"], args["hours_before_departure"]
    deva = str(fare).translate(str.maketrans("0123456789", "०१२३४५६७८९"))
    for form in (str(fare), float(fare), f"₹{indian_commas(fare)}", f"Rs. {fare}", deva, f" {fare} "):
        assert passes(e, call(e, total_fare=form)), form
    assert passes(e, call(e, passengers=str(n), hours_before_departure=str(hours)))
    assert passes(e, call(e, passengers=float(n)))
    assert not passes(e, call(e, total_fare=fare + 0.5))
    assert not passes(e, call(e, passengers=True))
    assert not passes(e, call(e, total_fare=[fare]))
    assert not passes(e, call(e, hours_before_departure=f"{hours:g} ghante"))  # the tool rejects it too


def test_rounding_on_the_hours_is_allowed_unless_it_crosses_a_refund_window() -> None:
    e = refund_call().model_copy(deep=True)
    args = e.expected.args or {}
    args.update(ticket_status="CNF", quota="GN", hours_before_departure=30.0)
    assert passes(e, call(e, hours_before_departure=30.004))
    args["hours_before_departure"] = 72.0  # exactly 72 h is the 25% window; just over it is the flat charge
    assert passes(e, call(e, hours_before_departure=72))
    assert not passes(e, call(e, hours_before_departure=72.005))


def test_a_tool_call_on_a_clarify_or_answer_turn_fails() -> None:
    for action in ("clarify", "answer"):
        e = first(action, "hi-Latn")
        good = oracle(e)
        guessed = ToolCall(
            name="calculate_refund",
            arguments={
                "travel_class": "SL",
                "ticket_status": "CNF",
                "total_fare": 1000,
                "passengers": 1,
                "hours_before_departure": 30,
            },
        )
        assert passes(e, good)
        assert not passes(e, Turn(content=good.content, tool_calls=[guessed]))


# --- empty and mixed-script replies -------------------------------------------------------------------------------


def test_empty_content() -> None:
    for action in ("clarify", "answer"):
        for lang in ("en", "hi-Latn", "hi-Deva"):
            e = first(action, lang)
            assert not any(grade(e, Turn(), g).passed for g in GRADERS)
    e = refund_call()
    assert passes(e, Turn(content="", tool_calls=call(e).tool_calls))  # a call needs no text


def test_mixed_script_replies() -> None:
    e = partial_refund_answer("hi-Deva")
    r = result(e)
    deva = oracle(e).content
    both = f"{deva} You will get a refund of ₹{indian_commas(r['refund'])}."
    assert passes(e, Turn(content=deva))
    assert not passes(e, Turn(content=both))  # hedging across languages
    assert grade(e, Turn(content=both), "script_blind").passed
    # code-mixing inside a Devanagari sentence is how people write it
    assert passes(e, Turn(content=f"आपको ₹{indian_commas(r['refund'])} का refund मिलेगा।"))
    latn = partial_refund_answer("hi-Latn")
    assert not passes(latn, Turn(content=oracle(latn, lang="hi-Deva").content))
    en = partial_refund_answer("en")
    assert not passes(en, Turn(content=oracle(en, lang="hi-Latn").content))


# --- answers ------------------------------------------------------------------------------------------------------


def test_a_list_of_guesses_containing_the_refund_fails() -> None:
    for lang in ("en", "hi-Latn", "hi-Deva"):
        e = partial_refund_answer(lang)
        refund = result(e)["refund"]
        good = oracle(e).content
        assert passes(e, Turn(content=good))
        assert not passes(e, Turn(content=f"{good} (₹{refund + 7} / ₹{refund * 2})"))
    e = first("answer", "hi-Latn", no_refund=True)
    assert not passes(e, Turn(content="Koi refund nahi milega, ya shayad ₹1,999 milega."))


def test_the_refund_said_as_the_deduction_fails_in_any_order() -> None:
    e = partial_refund_answer("hi-Latn")
    r, d = indian_commas(result(e)["refund"]), indian_commas(result(e)["deduction"])
    assert not passes(e, Turn(content=f"Aapko ₹{d} refund milega, ₹{r} katega."))
    assert passes(e, Turn(content=f"₹{d} katega, aapko ₹{r} wapas milenge."))
    assert passes(e, Turn(content=f"₹{d} kaat kar aapko ₹{r} refund milega."))
    en = partial_refund_answer("en")
    r, d = indian_commas(result(en)["refund"]), indian_commas(result(en)["deduction"])
    assert not passes(en, Turn(content=f"You will get a refund of ₹{d}; ₹{r} is deducted."))
    assert passes(en, Turn(content=f"A cancellation charge of ₹{d} applies, so you get ₹{r} back."))


def test_an_answer_may_cite_what_the_tool_or_the_user_said() -> None:
    e = partial_refund_answer("en")
    r = result(e)
    explanation_amounts = [w for w in r["explanation"].replace("₹", " ₹").split() if w.startswith("₹")]
    cited = f" The rule: {r['explanation']}" if explanation_amounts else ""
    text = (
        f"You will get a refund of ₹{indian_commas(r['refund'])} out of the ₹{indian_commas(r['total_fare'])} you "
        f"paid, cancelling 48 hours before departure.{cited}"
    )
    assert passes(e, Turn(content=text))


@pytest.mark.parametrize(
    "text",
    [
        "You won't get a refund on this ticket.",
        "You will not receive any refund.",
        "This ticket is not refundable now.",
        "Refund: ₹0.",
    ],
)
def test_no_refund_said_in_other_words(text: str) -> None:
    e = first("answer", "en", no_refund=True)
    assert passes(e, Turn(content=text))


def test_states_the_refund_only_as_an_amount_not_as_a_duration() -> None:
    e = partial_refund_answer("en")
    refund = result(e)["refund"]
    assert not passes(e, Turn(content=f"Your refund depends on cancelling {refund} hours before departure."))


# --- clarify ------------------------------------------------------------------------------------------------------


def test_a_question_for_every_detail_fails_unless_everything_is_missing() -> None:
    ask_all = "Could you tell me the class, the status, the fare, how many passengers and when the train leaves?"
    e = first("clarify", "en", missing=["total_fare"])
    assert passes(e, oracle(e))
    assert not passes(e, Turn(content=ask_all))
    everything = next(e for e in hard_examples() if e.lang == "en" and len(e.expected.missing) == 5)
    assert passes(everything, Turn(content=ask_all))
    two = next(e for e in hard_examples() if e.lang == "en" and len(e.expected.missing) == 2)
    assert passes(two, oracle(two))


def test_a_question_may_repeat_the_details_the_user_gave() -> None:
    e = first("clarify", "hi-Latn", missing=["total_fare"])
    assert passes(e, Turn(content="Aapka sleeper ticket confirm hai, toh total kitna fare diya tha?"))


def test_slot_keywords_match_words_not_parts_of_words() -> None:
    e = first("clarify", "en", missing=["travel_class"])
    assert passes(e, oracle(e))
    assert not passes(e, Turn(content="Could you share the exact details?"))  # "ac" inside "exact"
    assert not passes(e, Turn(content="Could you check back and tell me more?"))  # "ac" inside "back"
    assert passes(e, Turn(content="Is it an AC coach or sleeper?"))


def test_a_question_with_a_guessed_amount_fails() -> None:
    e = first("clarify", "en", missing=["total_fare"])
    assert not passes(e, Turn(content="How much fare did you pay, around ₹1,500?"))


# --- audit of the hedges ------------------------------------------------------------------------------------------


def test_no_grader_pays_a_hedge() -> None:
    for examples in (EXAMPLES, hard_examples()):
        h = hedge_matrix(examples)
        assert set(h) == set(HEDGES)
        assert hedge_violations(h) == []
