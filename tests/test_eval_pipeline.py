import io
import json
from pathlib import Path

from tonguetied.clients import ClientError, to_anthropic
from tonguetied.data.generate import by_split
from tonguetied.evaluate import evaluate, score, wilson
from tonguetied.policies import oracle
from tonguetied.review import load_reviews, review_loop, reviewed_ids
from tonguetied.turns import Turn, from_anthropic_content, from_openai_message, from_text, to_text

TEST = by_split()["test"]


def test_wilson_interval() -> None:
    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert wilson(0, 0) == (0.0, 0.0)


def test_oracle_scores_one_and_failures_are_masked_not_zero(tmp_path: Path) -> None:
    calls = {"n": 0}

    def flaky(ex):
        calls["n"] += 1
        if calls["n"] % 10 == 0:
            raise ClientError("HTTP 503")
        return oracle(ex)

    report = evaluate(flaky, "test", tmp_path / "run.jsonl", workers=1)
    assert report["masked"] > 0
    assert report["groups"]["all"]["strict"] == 1.0
    # a second run only asks again for the masked ones, and then nothing is masked
    again = evaluate(oracle, "test", tmp_path / "run.jsonl", workers=1)
    assert again["masked"] == 0 and again["groups"]["all"]["n"] == len(TEST)


def test_score_with_no_rows_masks_everything() -> None:
    assert score(TEST[:5], {})["masked"] == 5


def test_turn_parsers_agree() -> None:
    ex = next(e for e in TEST if e.kind == "call")
    turn = oracle(ex)
    assert from_text(to_text(turn)).tool_calls[0].arguments == turn.tool_calls[0].arguments
    msg = {
        "content": None,
        "tool_calls": [{"function": {"name": "calculate_refund", "arguments": json.dumps(ex.expected.args)}}],
    }
    assert from_openai_message(msg).tool_calls[0].arguments == ex.expected.args
    blocks = [
        {"type": "thinking", "thinking": ""},
        {"type": "text", "text": "ok"},
        {"type": "tool_use", "id": "t1", "name": "calculate_refund", "input": ex.expected.args},
    ]
    parsed = from_anthropic_content(blocks)
    assert parsed.content == "ok" and parsed.tool_calls[0].name == "calculate_refund"
    bad = from_text("<think>hmm</think><tool_call>{not json}</tool_call>")
    assert bad.tool_calls[0].arguments is None


def test_to_anthropic_moves_system_and_tool_turns() -> None:
    ex = next(e for e in TEST if e.kind == "answer")
    system, messages = to_anthropic(ex.messages)
    assert system and [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"][0]["type"] == "tool_use"
    assert messages[2]["content"][0]["type"] == "tool_result"
    assert messages[2]["content"][0]["tool_use_id"] == messages[1]["content"][0]["id"]


def test_review_loop_records_verdicts(tmp_path: Path) -> None:
    path = tmp_path / "reviews.jsonl"
    out = io.StringIO()
    review_loop(path, "test", io.StringIO("a\nu\ntoo formal\ns\nw\nwrong fare\nq\n"), out)
    reviews = load_reviews(path)
    assert [r["verdict"] for r in reviews.values()] == ["accept", "unnatural", "wrong_label"]
    assert len(reviewed_ids(path)) == 1
    # a second session continues where the first stopped
    review_loop(path, "test", io.StringIO("a\nq\n"), io.StringIO())
    assert len(load_reviews(path)) == 4


def test_turn_model_round_trips() -> None:
    t = Turn(content="x")
    assert Turn.model_validate(t.model_dump()) == t
