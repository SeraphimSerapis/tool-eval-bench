"""MMLU-Pro prompt builder: 5-shot CoT per-category prompting."""

from __future__ import annotations

from tool_eval_bench.domain.models import ChatMessage
from tool_eval_bench.plugins.mmlu_pro.dataset import ANSWER_LETTERS, MMLUProItem

SYSTEM_PROMPT = (
    "You are a knowledgeable assistant taking a multiple choice exam. "
    "Solve each question by thinking step by step, and finish your response with "
    '"The answer is (X)" where X is the correct option letter.'
)


def _format_question(item: MMLUProItem) -> str:
    """Format a single question with parenthesized A-J options."""
    options = "\n".join(f"({ANSWER_LETTERS[i]}) {opt}" for i, opt in enumerate(item.options))
    return f"Question: {item.question}\nOptions:\n{options}"


def _format_exemplar_answer(item: MMLUProItem) -> str:
    """Format a few-shot CoT assistant turn, stripping any leading ``A:`` prefix."""
    cot = item.cot_content.strip()
    if cot.startswith("A:"):
        cot = cot[2:].lstrip()
    return cot or f"The answer is ({item.answer_letter})."


def build_messages(
    question: MMLUProItem,
    few_shot_examples: list[MMLUProItem] | None = None,
    n_shots: int = 5,
) -> list[ChatMessage]:
    """Build chat messages for an MMLU-Pro question."""
    system = (
        f"{SYSTEM_PROMPT}\n\n"
        f"The following are multiple choice questions (with answers) about {question.category}."
    )
    messages: list[ChatMessage] = [{"role": "system", "content": system}]

    if few_shot_examples and n_shots > 0:
        for ex in few_shot_examples[:n_shots]:
            messages.append({"role": "user", "content": _format_question(ex)})
            messages.append({"role": "assistant", "content": _format_exemplar_answer(ex)})

    messages.append({"role": "user", "content": _format_question(question)})
    return messages
