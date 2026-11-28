"""Everything training needs that does not need a GPU: prompt rendering, reward functions and SFT targets.

The GRPO script (`tonguetied.train.grpo`, run on a rented GPU) imports this module; keeping the logic here means it
is tested on a laptop. A training prompt is the example's conversation rendered with the model's chat template and
the tool schemas; a completion is raw text with Hermes/Qwen-style <tool_call> tags, parsed by `turns.from_text` and
graded by the strict grader (or, for the deliberate reward-hacking run, one flawed grader).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any, Protocol

from tonguetied.data.generate import Example
from tonguetied.domains.railway.tools import TOOLS
from tonguetied.grading import GRADERS, STRICT, grade
from tonguetied.policies import oracle
from tonguetied.turns import from_text, to_text


class ChatTokenizer(Protocol):
    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any: ...


def _template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages as chat templates expect them: tool-call arguments as objects, not JSON strings."""
    out = []
    for m in messages:
        if m.get("tool_calls"):
            calls = [
                {**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}}
                for c in m["tool_calls"]
            ]
            out.append({**m, "content": m.get("content") or "", "tool_calls": calls})
        else:
            out.append(m)
    return out


def render_prompt(tokenizer: ChatTokenizer, example: Example) -> str:
    kwargs: dict[str, Any] = {"tools": TOOLS, "add_generation_prompt": True, "tokenize": False}
    try:
        return tokenizer.apply_chat_template(_template_messages(example.messages), enable_thinking=False, **kwargs)
    except TypeError:  # templates without a thinking switch
        return tokenizer.apply_chat_template(_template_messages(example.messages), **kwargs)


def grpo_rows(tokenizer: ChatTokenizer, examples: Iterable[Example]) -> list[dict[str, str]]:
    """Rows for a TRL GRPO dataset: a rendered prompt and the example id the reward looks up."""
    return [{"prompt": render_prompt(tokenizer, ex), "example_id": ex.id} for ex in examples]


def reward_function(examples: Iterable[Example], variant: str = STRICT) -> Callable[..., list[float]]:
    """A TRL reward function: 1.0 when `variant` passes the parsed completion, else 0.0.

    TRL calls it with the batch's prompts, completions and every extra dataset column as keyword lists.
    """
    if variant not in GRADERS:
        raise ValueError(f"unknown grader {variant!r}")
    by_id = {ex.id: ex for ex in examples}

    def reward(prompts: list[Any], completions: list[Any], example_id: list[str], **_: Any) -> list[float]:
        scores = []
        for completion, eid in zip(completions, example_id, strict=True):
            text = completion if isinstance(completion, str) else completion[-1]["content"]
            scores.append(grade(by_id[eid], from_text(text), variant).score)
        return scores

    reward.__name__ = f"{variant}_reward"
    return reward


def strict_check_rewards(examples: Iterable[Example]) -> dict[str, Callable[..., list[float]]]:
    """Every grader as a logged (zero-weight) metric, so a run on one reward shows how the others move."""
    exs = list(examples)
    return {g: reward_function(exs, g) for g in GRADERS}


def sft_rows(examples: Iterable[Example]) -> list[dict[str, Any]]:
    """Chat-format SFT rows whose last assistant message is the oracle's next turn (for the SFT baseline)."""
    rows = []
    for ex in examples:
        target = oracle(ex)
        rows.append(
            {
                "example_id": ex.id,
                "messages": [*_template_messages(ex.messages), {"role": "assistant", "content": to_text(target)}],
                "tools": TOOLS,
            }
        )
    return rows
