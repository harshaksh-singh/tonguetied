"""The agent loop and router, driven by small fake chat models (no network)."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any

import pytest

from tonguetied.clients import ClientError
from tonguetied.rules_agent import respond
from tonguetied.serve import agent as agent_module
from tonguetied.serve.agent import MAX_STEPS, SORRY, Model, Router, clean_reply, run_turn
from tonguetied.turns import ToolCall, Turn, from_openai_message, from_text

HI_LATN = "Mera 3AC ka ticket confirm hai, 2 log hain, ₹4,500 ka liya tha, train 30 ghante baad hai, kitna milega?"
HI_DEVA = "मेरा 3AC का टिकट कन्फर्म है, 2 लोग हैं, ₹4,500 का लिया था, ट्रेन 30 घंटे बाद है, कितना मिलेगा?"
EN = "My 3AC ticket is confirmed, 2 passengers, fare ₹4,500, train leaves in 30 hours. How much refund?"
GOOD_ARGS = {
    "travel_class": "3A",
    "ticket_status": "CNF",
    "total_fare": 4500,
    "passengers": 2,
    "hours_before_departure": 30,
}


def broken(_: list[dict[str, Any]]) -> Turn:
    raise ClientError("HTTP 503")


def calls(name: str, arguments: dict[str, Any] | None, raw: str = "") -> Any:
    def chat(_: list[dict[str, Any]]) -> Turn:
        return Turn(tool_calls=[ToolCall(name=name, arguments=arguments, raw_arguments=raw)])

    return chat


def says(content: str, usage: dict[str, int] | None = None) -> Any:
    def chat(_: list[dict[str, Any]]) -> Turn:
        return Turn(content=content, usage=dict(usage or {}))

    return chat


class Recorder:
    """A chat model that answers with `respond` and remembers every conversation it was shown."""

    def __init__(self) -> None:
        self.seen: list[list[dict[str, Any]]] = []

    def __call__(self, messages: list[dict[str, Any]]) -> Turn:
        self.seen.append(list(messages))
        return respond(messages)


# --- fallback triggers ----------------------------------------------------------------------------------------------

BAD_PRIMARIES = {
    "client_error": broken,
    "crash": lambda _: {}["choices"],  # a malformed provider response, not a ClientError
    "args_none": calls("calculate_refund", None, "{not json"),
    "unknown_tool": calls("book_ticket", {"pnr": "123"}),
    "bad_enum": calls("calculate_refund", {**GOOD_ARGS, "travel_class": "XX"}),
    "tool_error_result": calls("calculate_refund", {**GOOD_ARGS, "passengers": 9}),  # canonical, but the tool rejects
    "non_json_tag": lambda _: from_text("<tool_call>{name: calculate_refund}</tool_call>"),
    "non_json_openai": lambda _: from_openai_message(
        {"tool_calls": [{"function": {"name": "calculate_refund", "arguments": "travel_class=3A"}}]}
    ),
    "empty": says("   "),
    "only_markup": says("<think>the fare is 4500 so</think>"),
    "only_json": says(json.dumps({"name": "calculate_refund", "arguments": GOOD_ARGS})),
}


@pytest.mark.parametrize("case", list(BAD_PRIMARIES))
def test_router_falls_back(case: str) -> None:
    fallback = Recorder()
    reply = run_turn(Router(Model("small", BAD_PRIMARIES[case]), Model("api", fallback)), [], HI_LATN)
    assert len(reply.steps) == 2 and all(s.fell_back and s.model == "api" for s in reply.steps)
    assert reply.tool_calls[0]["result"]["refund"] == 3375
    assert "3,375" in reply.text and not reply.flags["model_unavailable"]
    assert fallback.seen[0][-1] == {"role": "user", "content": HI_LATN}


def test_valid_primary_is_not_second_guessed() -> None:
    fallback = Recorder()
    reply = run_turn(Router(Model("small", respond), Model("api", fallback)), [], HI_LATN)
    assert not reply.fell_back and reply.model == "small" and fallback.seen == []
    assert reply.flags == dict.fromkeys(reply.flags, False)


def test_without_a_fallback_the_tool_error_goes_back_to_the_model() -> None:
    shown: list[list[dict[str, Any]]] = []

    def model(messages: list[dict[str, Any]]) -> Turn:
        shown.append(list(messages))
        if messages[-1]["role"] == "tool":
            return Turn(content="An e-ticket has 1 to 6 passengers. How many of you are travelling?")
        return Turn(tool_calls=[ToolCall(name="calculate_refund", arguments={**GOOD_ARGS, "passengers": 9})])

    reply = run_turn(Router(Model("small", model)), [], EN)
    assert not reply.fell_back and len(reply.steps) == 2
    assert reply.tool_calls[0]["result"] == {"error": "an e-ticket has 1 to 6 passengers"}
    assert json.loads(shown[1][-1]["content"]) == {"error": "an e-ticket has 1 to 6 passengers"}
    assert reply.text.startswith("An e-ticket") and not any(reply.flags.values())


def test_non_json_arguments_without_a_fallback_run_as_an_empty_call() -> None:
    reply = run_turn(Router(Model("small", calls("calculate_refund", None, "{oops"))), [], EN)
    assert reply.tool_calls[0]["arguments"] == {} and "missing argument" in reply.tool_calls[0]["result"]["error"]


# --- the step limit -------------------------------------------------------------------------------------------------


def test_step_limit() -> None:
    reply = run_turn(Router(Model("loop", calls("explain_rule", {"topic": "tatkal"}))), [], HI_LATN)
    assert len(reply.steps) == MAX_STEPS == len(reply.tool_calls)
    assert reply.flags["step_limit"] and reply.text == SORRY["hi-Latn"]
    assert not reply.flags["language_mismatch"] and not reply.flags["unbacked_amount"]


# --- what the user sees ---------------------------------------------------------------------------------------------

LEAKY = {
    "think_block": "<think>refund = 4500 - 1125 = 3375</think>Aapko ₹3,375 refund milega, ₹1,125 katega.",
    "qwen3_close_only": "fare 4500, 25% deduction ...</think>\n\nAapko ₹3,375 refund milega, ₹1,125 katega.",
    "unclosed_tool_call": 'Aapko ₹3,375 refund milega, ₹1,125 katega.\n<tool_call>\n{"name": "calculate_ref',
    "unclosed_think": "Aapko ₹3,375 refund milega, ₹1,125 katega. <think>maybe check the tatkal rule",
    "echoed_result": 'Aapko ₹3,375 refund milega, ₹1,125 katega. {"refund": 3375, "deduction": 1125}',
    "fenced_call": 'Aapko ₹3,375 refund milega, ₹1,125 katega.\n```json\n{"name": "explain_rule"}\n```',
}


@pytest.mark.parametrize("case", list(LEAKY))
def test_reply_never_shows_tool_json_tags_or_thinking(case: str) -> None:
    def model(messages: list[dict[str, Any]]) -> Turn:
        if messages[-1]["role"] == "tool":
            return Turn(content=LEAKY[case])
        return Turn(tool_calls=[ToolCall(name="calculate_refund", arguments=GOOD_ARGS)])

    reply = run_turn(Router(Model("small", model)), [], HI_LATN)
    assert reply.text == "Aapko ₹3,375 refund milega, ₹1,125 katega."
    assert not any(reply.flags.values())


def test_a_reply_that_is_all_markup_becomes_sorry() -> None:
    reply = run_turn(Router(Model("small", says('<tool_call>{"name": "x"}</tool_call>'))), [], HI_DEVA)
    assert reply.text == SORRY["hi-Deva"]


def test_clean_reply_keeps_ordinary_text() -> None:
    text = "Refund: ₹3,375 (25% of the fare is deducted). Options [a] or [b]?"
    assert clean_reply(text) == text
    assert clean_reply("") == ""


# --- cost accounting ------------------------------------------------------------------------------------------------


def test_cost_sums_the_rejected_primary_and_the_fallback() -> None:
    def primary(_: list[dict[str, Any]]) -> Turn:
        return Turn(
            tool_calls=[ToolCall(name="nope", arguments={})], usage={"input_tokens": 1_000_000, "output_tokens": 0}
        )

    def api(messages: list[dict[str, Any]]) -> Turn:
        t = respond(messages)
        t.usage = {"input_tokens": 0, "output_tokens": 100_000}
        return t

    router = Router(Model("small", primary, (1.0, 0.0)), Model("api", api, (0.0, 10.0)))
    reply = run_turn(router, [], HI_LATN)
    assert len(reply.steps) == 2 and all(s.fell_back for s in reply.steps)
    assert [s.cost_usd for s in reply.steps] == pytest.approx([2.0, 2.0])  # $1 rejected + $1 fallback, twice
    assert reply.cost_usd == pytest.approx(4.0)
    assert reply.usage == {"input_tokens": 2_000_000, "output_tokens": 200_000}


def test_a_primary_outage_costs_nothing_and_a_valid_primary_is_charged_alone() -> None:
    api = says("Aapko refund milega, details bataiye kitne log hain?", {"input_tokens": 1_000_000})
    reply = run_turn(Router(Model("small", broken, (9.0, 9.0)), Model("api", api, (3.0, 0.0))), [], HI_LATN)
    assert reply.cost_usd == pytest.approx(3.0)
    reply = run_turn(Router(Model("small", api, (2.0, 0.0)), Model("api", broken, (9.0, 9.0))), [], HI_LATN)
    assert reply.cost_usd == pytest.approx(2.0) and not reply.fell_back


def test_a_rejected_primary_is_still_charged_when_the_fallback_is_down() -> None:
    primary = calls("nope", {})

    def pricey(m: list[dict[str, Any]]) -> Turn:
        t = primary(m)
        t.usage = {"input_tokens": 500_000}
        return t

    reply = run_turn(Router(Model("small", pricey, (2.0, 0.0)), Model("api", broken)), [], EN)
    assert reply.flags["model_unavailable"] and reply.text == SORRY["en"]
    assert reply.cost_usd == pytest.approx(1.0) and reply.usage == {"input_tokens": 500_000}
    assert reply.tool_calls == []  # the rejected call is never run


# --- online checks --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [HI_LATN, HI_DEVA, EN])
def test_canonical_answers_raise_no_flags(text: str) -> None:
    reply = run_turn(Router(Model("rules", respond)), [], text)
    assert reply.tool_calls and not any(reply.flags.values()), reply.text


def test_an_amount_the_user_gave_is_not_unbacked() -> None:
    ask = says("Aapne ₹4,500 ka ticket liya tha, train kitne ghante baad hai?")
    reply = run_turn(Router(Model("m", ask)), [], "Mera 3AC confirm ticket ₹4,500 ka hai, 2 log hain")
    assert not reply.flags["unbacked_amount"]
    history = [
        {"role": "user", "content": "Mera 3AC confirm ticket ₹4,500 ka hai, 2 log hain"},
        {"role": "assistant", "content": "Train kitne ghante baad hai?"},
    ]
    reply = run_turn(Router(Model("m", ask)), history, "pata nahi abhi")
    assert not reply.flags["unbacked_amount"]  # the fare came from an earlier user message, as in the grader


def test_amounts_from_tool_results_are_backed_and_others_are_not() -> None:
    def model(messages: list[dict[str, Any]]) -> Turn:
        if messages[-1]["role"] == "tool":
            return Turn(content="Aapko ₹3,375 milega, ₹1,125 katega, kam se kam ₹180 per passenger. Ya ₹9,999?")
        return Turn(tool_calls=[ToolCall(name="calculate_refund", arguments=GOOD_ARGS)])

    reply = run_turn(Router(Model("m", model)), [], HI_LATN)
    assert reply.flags["unbacked_amount"]  # 9,999 only; 3,375, 1,125 and 180 (in the rule text) are backed
    assert not run_turn(Router(Model("m", says("Aapke 2 log hain, 3 ghante bache hain kya?"))), [], HI_LATN).flags[
        "unbacked_amount"
    ]  # small counts are not amounts


def test_language_mismatch_and_a_bare_follow_up_keeps_the_language() -> None:
    reply = run_turn(Router(Model("m", says("You will get a refund once you tell me the fare."))), [], HI_LATN)
    assert reply.flags["language_mismatch"]
    history = [
        {"role": "user", "content": "Mera 3AC ka ticket confirm hai, train 30 ghante baad hai, kitna milega?"},
        {"role": "assistant", "content": "Aapne ticket ka total kitna fare diya tha?"},
    ]
    hinglish = says("Theek hai, kitne log travel kar rahe hain?")
    for bare in ("4500", "₹4,500", "3AC"):
        reply = run_turn(Router(Model("m", hinglish)), history, bare)
        assert reply.lang == "hi-Latn" and not reply.flags["language_mismatch"], bare
    assert run_turn(Router(Model("m", hinglish)), [], "4500").lang == "en"


@pytest.mark.parametrize(("text", "lang"), [(HI_LATN, "hi-Latn"), (HI_DEVA, "hi-Deva"), (EN, "en")])
def test_both_models_down_says_sorry_in_the_users_language(text: str, lang: str) -> None:
    reply = run_turn(Router(Model("small", broken), Model("api", broken)), [], text)
    assert reply.text == SORRY[lang] and reply.lang == lang  # type: ignore[index]
    assert reply.flags["model_unavailable"] and not reply.flags["language_mismatch"]
    assert not reply.flags["unbacked_amount"] and not reply.flags["step_limit"]
    assert reply.steps == [] and reply.cost_usd == 0 and reply.model == "none"


def test_an_outage_mid_conversation_keeps_the_tool_work_done() -> None:
    state = {"n": 0}

    def flaky(messages: list[dict[str, Any]]) -> Turn:
        state["n"] += 1
        if state["n"] > 1:
            raise ClientError("timeout")
        return respond(messages)

    reply = run_turn(Router(Model("small", flaky)), [], HI_DEVA)
    assert len(reply.steps) == 1 and reply.tool_calls[0]["result"]["refund"] == 3375
    assert reply.flags["model_unavailable"] and reply.text == SORRY["hi-Deva"]


# --- the turn deadline ----------------------------------------------------------------------------------------------


class Clock:
    """A monotonic clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_no_model_call_starts_after_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(agent_module, "time", SimpleNamespace(monotonic=clock, perf_counter=time.perf_counter))
    seen = Recorder()
    reply = run_turn(Router(Model("small", seen)), [], HI_LATN, deadline=clock.now)
    assert seen.seen == [] and reply.text == SORRY["hi-Latn"]
    assert reply.flags["turn_deadline"] and reply.flags["model_unavailable"]
    reply = run_turn(Router(Model("small", seen)), [], HI_LATN, deadline=clock.now + 1)
    assert "3,375" in reply.text and not reply.flags["turn_deadline"]


def test_the_deadline_between_steps_and_before_the_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(agent_module, "time", SimpleNamespace(monotonic=clock, perf_counter=time.perf_counter))

    def tool_then_late(messages: list[dict[str, Any]]) -> Turn:
        clock.now += 10  # the call takes the rest of the turn's time
        return respond(messages)

    reply = run_turn(Router(Model("small", tool_then_late)), [], HI_LATN, deadline=clock.now + 5)
    assert len(reply.steps) == 1 and reply.tool_calls and reply.flags["turn_deadline"]

    def rejected(_: list[dict[str, Any]]) -> Turn:
        clock.now += 10
        return Turn(tool_calls=[ToolCall(name="nope", arguments={})], usage={"input_tokens": 1_000_000})

    fallback = Recorder()
    router = Router(Model("small", rejected, (1.0, 0.0)), Model("api", fallback))
    reply = run_turn(router, [], HI_LATN, deadline=clock.now + 5)
    assert fallback.seen == [] and reply.flags["turn_deadline"] and reply.cost_usd == pytest.approx(1.0)
