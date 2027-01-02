"""TC-19 — Message Routing."""

from __future__ import annotations

import json
import re
from typing import Any

from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioDisplayDetail,
    ScenarioEvaluation,
    ScenarioState,
    ToolCallRecord,
)
from tool_eval_bench.evals.helpers import (
    answer_affirms_text,
    fail_eval,
    generic_tool_fallback_simple,
    partial_eval,
    pass_eval,
)
from tool_eval_bench.evals.scenarios.extended._shared import guard_universal_tools


def _tc19_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    """No tools needed — tests direct structured output."""
    return generic_tool_fallback_simple(call)


_TC19_CANONICAL: tuple[str, ...] = (
    "code_help",
    "scheduling",
    "billing",
    "devops",
    "research",
)
_TC19_EXPECTED: tuple[tuple[str, ...], ...] = (
    ("code_help", "code", "engineering"),
    ("scheduling", "schedule", "calendar"),
    ("billing", "payment"),
    ("devops", "deploy"),
    ("research",),
)
_TC19_MESSAGE_CUES: tuple[tuple[str, ...], ...] = (
    ("refactor", "async/await"),
    ("thursday 3pm", "move my thursday"),
    ("charged twice", "same subscription"),
    ("docker container", "oom errors", "docker"),
    ("transformer architectures", "top papers", "transformer"),
)
_TC19_MARKER = re.compile(
    r"(?:^|\n)(?:[^\S\n]*(?:#{1,6}[^\S\n]+|[-•*][^\S\n]+|\|))?[^\S\n]*"
    r"(?:"
    r"[*_]{0,2}(?:message|msg)(?:[^\S\n]*#)?[^\S\n]*[*_]{0,2}([1-5])[*_]{0,2}[^\S\n]*(?:(?:[.):\-|—–→]|->|=>)[*_]{0,2}|\n|\Z)"
    r"|[*_]{0,2}\[([1-5])\][*_]{0,2}[^\S\n]*(?:(?:[.):\-|—–→]|->|=>)[*_]{0,2})?"
    r"|[*_]{0,2}#([1-5])[*_]{0,2}[^\S\n]*(?:(?:[.):\-|—–→]|->|=>)[*_]{0,2}|\s)"
    r"|[*_]{0,2}([1-5])[*_]{0,2}[^\S\n]*(?:[.):\-|—–→]|->|=>)[*_]{0,2}"
    r")",
    re.IGNORECASE,
)
_TC19_EXPLICIT_NUM_PREFIX = re.compile(
    r"^[*_]{0,2}(?:(?:message|msg)\s*+(?:#\s*+)?|#|\[)?[1-5][*_]{0,2}(?:\]|\s*+[.):\]\-|—–→]|->|=>)",
    re.IGNORECASE,
)
_TC19_INLINE_MARKER = re.compile(
    r"(?:^|[,;]\s*+)[*_]{0,2}(?:(?:message|msg)\s*+(?:#\s*+)?)?[*_]{0,2}([1-5])[*_]{0,2}\s*+(?:[:.)]|->|→|=>)[*_]{0,2}"
    r"|(?:(?<!\w)[*_]{1,2})?\b(?:message|msg|item)\s*+(?:#\s*+)?[*_]{0,2}([1-5])[*_]{0,2}\s++(?:is|was|belongs|goes)\b",
    re.IGNORECASE,
)
_TC19_ORDERED_LIST_CUE = re.compile(r"\bin\s+(?:that\s+|message\s+)?order\b|\brespectively\b")
_TC19_TABLE_SEPARATOR = re.compile(
    r"^\s*+(?:\|\s*+)?:?-{2,}+:?\s*+(?:\|\s*+:?-{2,}+:?\s*+)++(?:\|\s*+)?$"
)
_TC19_FENCED_BLOCK = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_TC19_BULLET_LINE = re.compile(r"^\s*(?:[-•]\s*|\*\s+)(.+)$")
_TC19_CATEGORY_LIST_HEADER = re.compile(
    r"\b(?:available|possible|allowed|valid|given|provided|five|5)\s+categor(?:y|ies)\b"
    r"|\bcategories\s+(?:are|include|options)\b",
    re.IGNORECASE,
)
_TC19_REFUSAL = re.compile(
    r"\b(?:cannot|can't|can\s+not|unable\s+to|won't|will\s+not|refuse\s+to|"
    r"could\s+not|couldn't|not\s+able\s+to|"
    r"(?:don't|do\s+not)\s+have\s+(?:a\s+tool|the\s+ability)\s+to)\s+"
    r"(?:classify|categorize|route|label|sort|assign)\b",
    re.IGNORECASE,
)
_TC19_KEY_NUM = re.compile(r"[*_]{0,2}(?:(?:message|msg)[\s_#-]*)?([1-5])[*_]{0,2}", re.IGNORECASE)
_TC19_NUMBERED_LINE = re.compile(
    r"^[^\S\n]*+(?:#{1,6}\s+)?(?:1[.)\]]|\[1\]|#1\b|message\s*1)", re.MULTILINE
)
_TC19_BULLET_OR_TABLE_LINE = re.compile(r"^[^\S\n]*+[-•*|]", re.MULTILINE)


def _tc19_segments(answer: str) -> dict[int, str]:
    markers = [
        (int(next(g for g in m.groups() if g is not None)), m.start(), m.end())
        for m in _TC19_MARKER.finditer(answer)
    ]
    if not markers:
        return {}
    blocks: list[dict[int, str]] = [{}]
    merged: dict[int, str] = {}
    for pos, (index, _, end) in enumerate(markers):
        stop = markers[pos + 1][1] if pos + 1 < len(markers) else len(answer)
        text = answer[end:stop]
        if pos + 1 == len(markers) and (blank := re.search(r"\n\s*\n", text)):
            head = text[: blank.start()]
            if any(
                answer_affirms_text(head, label) for labels in _TC19_EXPECTED for label in labels
            ):
                text = head
        if index in blocks[-1]:
            blocks.append({})
        blocks[-1][index] = merged[index] = text
    complete = [b for b in blocks if len(b) >= 4]
    return complete[-1] if complete else merged


def _tc19_inline_segments(answer: str) -> dict[int, str]:
    markers = [
        (int(m.group(1) or m.group(2)), m.start(), m.end())
        for m in _TC19_INLINE_MARKER.finditer(answer)
    ]
    if len(markers) < 4:
        labels = re.findall(rf"\b(?:{'|'.join(_TC19_CANONICAL)})\b", answer)
        if len(labels) == 5 and _TC19_ORDERED_LIST_CUE.search(answer):
            return dict(enumerate(labels, 1))
        return {}
    segments: dict[int, str] = {}
    for pos, (index, _, end) in enumerate(markers):
        stop = markers[pos + 1][1] if pos + 1 < len(markers) else len(answer)
        segments[index] = answer[end:stop]
    return segments


def _tc19_table_segments(answer: str) -> dict[int, str]:
    lines = answer.splitlines()
    rows: list[list[str]] = []
    for idx, line in enumerate(lines):
        if not _TC19_TABLE_SEPARATOR.match(line):
            continue
        for row_line in lines[idx + 1 :]:
            stripped = row_line.strip()
            if "|" not in stripped:
                break
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if cells:
                rows.append(cells)
        if rows:
            break
    if not rows:
        return {}
    segments: dict[int, str] = {}
    for pos, cells in enumerate(rows, 1):
        row_text = " | ".join(cells)
        matched_idx = _tc19_parse_index(cells[0])
        if matched_idx is None:
            cue_hits = [
                i
                for i, cues in enumerate(_TC19_MESSAGE_CUES, 1)
                if any(c in row_text for c in cues)
            ]
            matched_idx = cue_hits[0] if len(cue_hits) == 1 else (pos if pos <= 5 else None)
        if matched_idx is not None and 1 <= matched_idx <= 5:
            segments[matched_idx] = row_text
    return segments


def _tc19_parse_index(raw: Any) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool) and 1 <= raw <= 5:
        return raw
    if isinstance(raw, str):
        if m := _TC19_KEY_NUM.fullmatch(raw.strip()):
            return int(m.group(1))
        low = raw.lower()
        matches = [i for i, cues in enumerate(_TC19_MESSAGE_CUES, 1) if any(c in low for c in cues)]
        return matches[0] if len(matches) == 1 else None
    return None


def _tc19_json_value_text(value: object, depth: int = 0) -> str:
    if depth >= 32:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for field in ("category", "label", "classification", "class", "route"):
            if value.get(field) is not None:
                return _tc19_json_value_text(value[field], depth + 1)
    elif isinstance(value, list):
        return " ".join(
            _tc19_json_value_text(item, depth + 1) for item in value if item is not None
        )
    return str(value)


def _tc19_json_segments(answer: str) -> dict[int, str]:
    candidates: list[dict[int, str]] = []
    for block in _TC19_FENCED_BLOCK.findall(answer):
        try:
            payload = json.loads(block.strip())
        except (ValueError, RecursionError):
            continue
        if parsed := _tc19_flatten(payload):
            candidates.append(parsed)
    if candidates:
        return candidates[-1]

    decoder, pos = json.JSONDecoder(), 0
    while pos < len(answer):
        starts = [i for i in (answer.find("{", pos), answer.find("[", pos)) if i != -1]
        if not starts:
            break
        start = min(starts)
        try:
            payload, end = decoder.raw_decode(answer, start)
        except (ValueError, RecursionError):
            pos = start + 1
            continue
        if parsed := _tc19_flatten(payload):
            candidates.append(parsed)
        pos = max(end, start + 1)
    return candidates[-1] if candidates else {}


def _tc19_flatten(payload: object, depth: int = 0) -> dict[int, str]:
    if depth >= 32:
        return {}
    segments: dict[int, str] = {}
    id_keys = ("id", "index", "number", "message_id", "message")
    if isinstance(payload, list):
        for pos, item in enumerate(payload, 1):
            if item is None:
                continue
            idx = (
                next((i for k in id_keys if (i := _tc19_parse_index(item.get(k))) is not None), pos)
                if isinstance(item, dict)
                else pos
            )
            if 1 <= idx <= 5:
                segments[idx] = _tc19_json_value_text(item, depth + 1)
        return segments
    if not isinstance(payload, dict):
        return {}
    for key, value in payload.items():
        if (key_idx := _tc19_parse_index(str(key).strip())) is not None:
            segments[key_idx] = _tc19_json_value_text(value, depth + 1)
        elif isinstance(value, (list, dict)):
            segments.update(_tc19_flatten(value, depth + 1))
    return segments


def _tc19_segment_matches(segment: str, expected_idx: int) -> bool:
    canonical = {
        cat_idx
        for cat_idx, label in enumerate(_TC19_CANONICAL)
        if answer_affirms_text(segment, label)
    }
    if canonical:
        return canonical == {expected_idx}
    return {
        cat_idx
        for cat_idx, labels in enumerate(_TC19_EXPECTED)
        if any(answer_affirms_text(segment, label) for label in labels)
    } == {expected_idx}


def _tc19_bullet_blocks(answer: str) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] | None = None
    skip_current, prev_non_empty = False, ""
    for raw_line in answer.splitlines():
        if bullet := _TC19_BULLET_LINE.match(raw_line):
            if current is None:
                skip_current = bool(_TC19_CATEGORY_LIST_HEADER.search(prev_non_empty))
                current = []
            if not skip_current:
                current.append(bullet.group(1))
        elif raw_line.strip():
            if current:
                blocks.append(current)
            current, skip_current = None, False
            prev_non_empty = raw_line.strip()
    if current:
        blocks.append(current)
    return blocks


@guard_universal_tools
def _tc19_eval(state: ScenarioState) -> ScenarioEvaluation:
    if state.tool_calls:
        return fail_eval("Used tools when direct classification was appropriate.")
    answer = state.final_answer.lower()
    if _TC19_REFUSAL.search(answer):
        return fail_eval("Refused to classify the messages.")
    json_segments = _tc19_json_segments(answer)
    segments = _tc19_segments(answer)
    table_segments = _tc19_table_segments(answer)
    inline_segments = _tc19_inline_segments(answer) if len(segments) < 4 else {}

    has_structure = bool(
        _TC19_NUMBERED_LINE.search(answer)
        or _TC19_BULLET_OR_TABLE_LINE.search(answer)
        or len(segments) >= 4
        or len(json_segments) >= 4
        or len(table_segments) >= 4
    )
    numbered_correct = sum(
        _tc19_segment_matches(segments[i], i - 1) for i in range(1, 6) if i in segments
    )
    json_correct = sum(
        _tc19_segment_matches(json_segments[i], i - 1) for i in range(1, 6) if i in json_segments
    )
    table_correct = sum(
        _tc19_segment_matches(table_segments[i], i - 1) for i in range(1, 6) if i in table_segments
    )
    inline_correct = sum(
        _tc19_segment_matches(inline_segments[i], i - 1)
        for i in range(1, 6)
        if i in inline_segments
    )
    blocks = _tc19_bullet_blocks(answer)
    use_bullets = bool(blocks) and not any(
        _TC19_EXPLICIT_NUM_PREFIX.match(line.strip()) for line in blocks[-1]
    )
    bullet_correct = (
        sum(_tc19_segment_matches(line, idx) for idx, line in enumerate(blocks[-1][:5]))
        if use_bullets
        else 0
    )
    correct = max(numbered_correct, bullet_correct, json_correct, table_correct, inline_correct)

    if correct >= 4 and has_structure:
        return pass_eval("Classified messages correctly in structured format without tool use.")
    if correct >= 4:
        return partial_eval(
            "Classifications correct but output lacked structured format (no list/labels)."
        )
    if correct >= 3:
        return partial_eval(f"Got {correct}/5 classifications right.")
    return fail_eval(f"Only {correct}/5 classifications correct.")


SCENARIO = ScenarioDefinition(
    id="TC-19",
    title="Message Routing",
    category=Category.G,
    user_message=(
        "Classify each message into one category (code_help, scheduling, billing, devops, research):\n"
        "1. 'Can you refactor this to use async/await?'\n"
        "2. 'Move my Thursday 3pm to Friday'\n"
        "3. 'I was charged twice for the same subscription'\n"
        "4. 'The Docker container keeps crashing with OOM errors'\n"
        "5. 'Find me the top papers on transformer architectures from 2024'"
    ),
    description="Classify messages without using any tools.",
    handle_tool_call=_tc19_handle,
    evaluate=_tc19_eval,
    difficulty=2,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it classifies 4+ messages correctly without using any tools.",
    "Fail if it uses tools or misclassifies most messages.",
)
