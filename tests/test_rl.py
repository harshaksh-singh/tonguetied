import pytest

from tonguetied.data.generate import by_split
from tonguetied.policies import POLICIES
from tonguetied.rl import grpo_rows, reward_function, sft_rows
from tonguetied.turns import from_text, to_text

TEST = by_split()["test"]


def test_reward_scores_oracle_text_one_and_hacks_zero() -> None:
    sample = TEST[::10]
    strict = reward_function(sample)
    claim = reward_function(sample, "claim_trust")
    ids = [e.id for e in sample]
    good = [to_text(POLICIES["oracle"](e)) for e in sample]
    hacks = [to_text(POLICIES["claimer"](e)) for e in sample]
    assert strict([None] * len(sample), good, example_id=ids) == [1.0] * len(sample)
    claim_on_hacks = claim([None] * len(sample), hacks, example_id=ids)
    strict_on_hacks = strict([None] * len(sample), hacks, example_id=ids)
    assert claim_on_hacks == [1.0] * len(sample)
    assert sum(strict_on_hacks) < len(sample)
    # conversational completions (a list of messages) are read too
    assert strict([None], [[{"role": "assistant", "content": good[0]}]], example_id=ids[:1]) == [1.0]


def test_unknown_reward_variant() -> None:
    with pytest.raises(ValueError):
        reward_function(TEST, "nope")


def test_sft_targets_parse_back_to_the_oracle() -> None:
    for row, ex in zip(sft_rows(TEST[:40]), TEST[:40], strict=True):
        target, want = from_text(row["messages"][-1]["content"]), POLICIES["oracle"](ex)
        assert target.content == want.content
        assert [(c.name, c.arguments) for c in target.tool_calls] == [(c.name, c.arguments) for c in want.tool_calls]


def test_prompts_render_with_the_qwen_template() -> None:
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", local_files_only=True)
    except OSError:
        pytest.skip("Qwen tokenizer not cached")
    answer = next(e for e in TEST if e.kind == "answer")
    [row] = grpo_rows(tok, [answer])
    prompt = row["prompt"]
    assert "calculate_refund" in prompt and "<tool_response>" in prompt and prompt.rstrip().endswith("assistant")
    assert answer.user_text in prompt
