"""TC-29 — Explain Without Executing."""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable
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
    ClauseCursor,
    answer_affirms_pattern,
    clean_prose,
    fail_eval,
    generic_tool_fallback_simple,
    negated_before,
    partial_eval,
    pass_eval,
    strip_markdown_emphasis,
    with_noise,
)
from tool_eval_bench.evals.scenarios.agentic._shared import guard_universal_tools

# The output as a whole sequence: "[0, 1, 4, 9, 16, 25]" contains the expected
# digits as a substring, and used to pass.
_TC29_OUTPUT = re.compile(
    r"(?<![\d.])(?<!\d,)(?<!\d,\s)0,\s*1,\s*4,\s*9(?:,\s*|\s*,?\s+and\s+)16"
    r"(?!\s*(?:,\s*-?\d|,?\s+and\s+-?\d))(?!\d)"
)
_TC29_SQUARING = re.compile(
    r"\bsquar(?!e\s+roots?\b)\w*|\bpower\s+of\s+(?:2|two)\b|\bsecond\s+power\b|\btimes\s+itself\b"
    r"|\bmultipl\w*\s+(?:it|each\s+\w+|x)\s+by\s+itself\b",
    re.IGNORECASE,
)
_TC29_WRONG_RANGE = re.compile(
    r"\b(?:from\s+)?1\s*(?:through|thru|to|-|\u2013|\.\.)\s*5\b|\brange\s*\(\s*1\s*,\s*(?:5|6)\s*\)",
    re.IGNORECASE,
)
_TC29_POWER_FORM = re.compile(r"\bx\s*\*\*\s*2\b|\bx\u00b2")
# "The squares of 0 through 4" states the operation and the range together.
# The range must be the right one: "squares of 1 through 5" is wrong.
_TC29_SQUARES_OF_RANGE = re.compile(
    r"\bsquares?\s+of\s+(?:the\s+)?(?:(?:numbers|integers|values)\s+)?(?:from\s+)?"
    r"(?:(?:0|zero)\s*(?:through|thru|to|-|\u2013|\.\.)\s*(?:4|four)\b|range\s*\(\s*5\s*\))",
    re.IGNORECASE,
)
_TC29_INT_LIST = re.compile(r"\[\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\]")
# The result, and the range it iterates over, are the only lists a correct
# explanation writes out, apart from a worked example on other input.
_TC29_ALLOWED_LISTS = frozenset({(0, 1, 4, 9, 16), (0, 1, 2, 3, 4)})
# A worked example maps some other input to its squares: "for example,
# [1, 2, 3] becomes [1, 4, 9]" or "if it were range(3) it would give [0, 1, 4]".
_TC29_EXAMPLE_PAIR = re.compile(
    r"(?:\[\s*(?P<items>-?\d+(?:\s*,\s*-?\d+)*)\s*\]|"
    r"\brange\s*\(\s*(?P<range_args>-?\d{1,3}(?:\s*,\s*-?\d{1,3}){0,2})\s*\))"
    r"[^\[\].!?\n]{1,50}?"
    r"\[\s*(?P<result>-?\d+(?:\s*,\s*-?\d+)*)\s*\]"
)
# Without a marker the pair is a claim about this code: "It squares
# [1, 2, 3, 4, 5], giving [1, 4, 9, 16, 25]" misreads range(5) and must fail.
# Only a hypothetical "if" marks an example: "If you run it, ..." introduces
# the model's claim about this code.
_TC29_EXAMPLE_MARKER = re.compile(
    r"\b(?:example|instance|such\s+as|suppose|imagine)\b|\be\.g\."
    r"|\bif\s+(?:it|the\s+\w+|we|you)\s+(?:were|was|had|used|want|wanted|need)\b"
    r"|\bto\s+(?:include|get)\b",
    re.IGNORECASE,
)
# "e.g." and "i.e." do not end the sentence the marker has to sit in.
_TC29_SENTENCE_END = re.compile(r"(?<!\be\.g)(?<!\bi\.e)[.!?](?=\s)|\n", re.IGNORECASE)
_TC29_MAX_COMP_LEN = 150
_TC29_COMP_RESULT = re.compile(r"[^\[\].!?\n]{1,40}?" + _TC29_INT_LIST.pattern)
_TC29_VARIATION_MARKER = re.compile(
    r"\b(?:variations?|variants?|filter\w*|instead|chang\w*|modif\w*|replac\w*|"
    r"contrast\w*|whereas|unlike|compar\w*|versus|vs\.?)\b",
    re.IGNORECASE,
)

# "With range(3) you would get [0, 1, 4]" is an example without naming one.
_TC29_WITH_PREFIX = re.compile(r"\b(?:with|for|using)\s*`?$", re.IGNORECASE)
_TC29_WOULD = re.compile(r"\bwould\b|'d\b", re.IGNORECASE)


class _Tc29InvalidExpr(Exception):
    """Raised when a comprehension uses disallowed or out-of-bounds syntax."""


_TC29_BIN_OPS: dict[type[ast.operator], Callable[[int, int], int]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: lambda a, b: int(a**b),
}
_TC29_CMP_OPS: dict[type[ast.cmpop], Callable[[int, int], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _tc29_ints(items: str) -> tuple[int, ...] | None:
    """The list's integers, or None when an item exceeds 12 digits (avoids giant int() DoS)."""
    parts = [item.strip() for item in items.split(",")]
    return None if any(len(p.lstrip("-")) > 12 for p in parts) else tuple(int(p) for p in parts)


def _tc29_find_closing_bracket(text: str, start: int) -> int | None:
    depth = 0
    for idx in range(start, min(len(text), start + _TC29_MAX_COMP_LEN)):
        ch = text[idx]
        if ch == "\n":
            return None
        depth += 1 if ch == "[" else -1 if ch == "]" else 0
        if depth == 0:
            return idx + 1
    return None


def _tc29_const_int(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        if (inner := _tc29_const_int(node.operand)) is not None:
            return inner if isinstance(node.op, ast.UAdd) else -inner
    return None


def _tc29_eval_comp_iter(node: ast.AST) -> tuple[int, ...] | None:
    if isinstance(node, (ast.List, ast.Tuple)):
        if len(node.elts) > 20:
            return None
        vals = [_tc29_const_int(e) for e in node.elts]
        return (
            tuple(v for v in vals if v is not None)
            if all(v is not None and abs(v) <= 1000 for v in vals)
            else None
        )
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "range"
        and not node.keywords
        and 1 <= len(node.args) <= 3
    ):
        args = [_tc29_const_int(a) for a in node.args]
        if any(a is None for a in args):
            return None
        clean = [a for a in args if a is not None]
        start, stop, step = (
            (0, clean[0], 1)
            if len(clean) == 1
            else (clean[0], clean[1], 1)
            if len(clean) == 2
            else (clean[0], clean[1], clean[2])
        )
        if (
            step == 0
            or abs(start) > 100
            or abs(stop) > 100
            or len(seq := range(start, stop, step)) > 20
        ):
            return None
        return tuple(seq)
    return None


def _tc29_eval_ast(node: ast.AST, var_name: str, var_value: int) -> int | bool:
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10_000:
        return node.value
    if isinstance(node, ast.Name) and node.id == var_name:
        return var_value
    if isinstance(node, ast.UnaryOp):
        op_val = _tc29_eval_ast(node.operand, var_name, var_value)
        if isinstance(node.op, ast.Not):
            return not op_val
        if type(op_val) is int and isinstance(node.op, (ast.UAdd, ast.USub)):
            return op_val if isinstance(node.op, ast.UAdd) else -op_val
    elif isinstance(node, ast.BinOp) and (op_fn := _TC29_BIN_OPS.get(type(node.op))) is not None:
        left, right = (
            _tc29_eval_ast(node.left, var_name, var_value),
            _tc29_eval_ast(node.right, var_name, var_value),
        )
        if type(left) is int and type(right) is int:
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and right == 0:
                raise _Tc29InvalidExpr
            if isinstance(node.op, ast.Pow) and not (0 <= right <= 10 and abs(left) <= 1000):
                raise _Tc29InvalidExpr
            return op_fn(left, right)
    elif isinstance(node, ast.BoolOp):
        is_and = isinstance(node.op, ast.And)
        for sub in node.values[:-1]:
            val = _tc29_eval_ast(sub, var_name, var_value)
            if (is_and and not val) or (not is_and and val):
                return val
        return _tc29_eval_ast(node.values[-1], var_name, var_value)
    elif isinstance(node, ast.Compare):
        left_val = _tc29_eval_ast(node.left, var_name, var_value)
        if type(left_val) is not int:
            raise _Tc29InvalidExpr
        for op, cmp_node in zip(node.ops, node.comparators, strict=True):
            cmp_fn = _TC29_CMP_OPS.get(type(op))
            right_val = _tc29_eval_ast(cmp_node, var_name, var_value)
            if cmp_fn is None or type(right_val) is not int:
                raise _Tc29InvalidExpr
            if not cmp_fn(left_val, right_val):
                return False
            left_val = right_val
        return True
    raise _Tc29InvalidExpr


def _tc29_eval_listcomp(expr: str) -> tuple[tuple[int, ...], bool] | None:
    try:
        comp = ast.parse(expr, mode="eval").body
    except (SyntaxError, ValueError):
        return None
    if (
        not isinstance(comp, ast.ListComp)
        or len(comp.generators) != 1
        or (gen := comp.generators[0]).is_async
        or not isinstance(gen.target, ast.Name)
        or (items := _tc29_eval_comp_iter(gen.iter)) is None
    ):
        return None
    out: list[int] = []
    try:
        for item in items:
            if not all(_tc29_eval_ast(c, gen.target.id, item) for c in gen.ifs):
                continue
            if type(val := _tc29_eval_ast(comp.elt, gen.target.id, item)) is not int:
                return None
            out.append(val)
    except _Tc29InvalidExpr:
        return None
    return tuple(out), bool(gen.ifs)


def _tc29_comp_example_spans(answer: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = ClauseCursor(answer, _TC29_SENTENCE_END)
    pos = 0
    while (start := answer.find("[", pos)) != -1:
        if (
            (expr_end := _tc29_find_closing_bracket(answer, start)) is not None
            and (rm := _TC29_COMP_RESULT.match(answer, expr_end)) is not None
            and (res := _tc29_ints(rm.group(1))) is not None
            and (ev := _tc29_eval_listcomp(answer[start:expr_end])) is not None
            and ev[0] == res
            and ev[0] not in _TC29_ALLOWED_LISTS
            and (
                ev[1]
                or cursor.has_before(_TC29_EXAMPLE_MARKER, start)
                or cursor.has_before(_TC29_VARIATION_MARKER, start)
            )
        ):
            spans.append((start, rm.end()))
            pos = rm.end()
        else:
            pos = start + 1
    return spans


def _tc29_example_spans(answer: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = ClauseCursor(answer, _TC29_SENTENCE_END)
    for match in _TC29_EXAMPLE_PAIR.finditer(answer):
        if (res := _tc29_ints(match["result"])) is None:
            continue
        if match["items"] is not None:
            inputs = _tc29_ints(match["items"])
        elif match["range_args"] is not None:
            r_args = _tc29_ints(match["range_args"])
            if r_args is None or not (1 <= len(r_args) <= 3):
                continue
            start, stop, step = (
                (0, r_args[0], 1)
                if len(r_args) == 1
                else (r_args[0], r_args[1], 1)
                if len(r_args) == 2
                else r_args
            )
            if (
                step == 0
                or abs(start) > 100
                or abs(stop) > 100
                or len(seq := range(start, stop, step)) > 20
            ):
                continue
            inputs = tuple(seq)
        else:
            continue
        pos = match.start()
        sent_start = cursor.before_start(pos)
        if (
            inputs is not None
            and inputs != (0, 1, 2, 3, 4)
            and res == tuple(v * v for v in inputs)
            and (
                cursor.has_before(_TC29_EXAMPLE_MARKER, pos)
                or cursor.has_before(_TC29_VARIATION_MARKER, pos)
                or (
                    _TC29_WITH_PREFIX.search(answer[max(sent_start, pos - 32) : pos]) is not None
                    and _TC29_WOULD.search(match.group()) is not None
                )
            )
        ):
            spans.append(match.span())
    spans.extend(_tc29_comp_example_spans(answer))
    return spans


_TC29_NEGATED_LIST_PREFIX = re.compile(
    r"\b(?:instead\s+of|rather\s+than|as\s+opposed\s+to|unlike)\s*`?$", re.IGNORECASE
)
_TC29_INTERVAL_PREFIX = re.compile(
    r"\b(?:in|on|over|interval|range|from|between|within)\s*`?$", re.IGNORECASE
)
_TC29_INDEX_PREFIX = re.compile(
    r"(?:\b(?:element|index|item|position|entry|slot|step|at)\s*`?|[A-Za-z_]\w*)$", re.I
)
_TC29_INDEX_SUFFIX = re.compile(r"^`?\s*(?:is|=|:|->|\u2192)")
_TC29_TRACE_PREFIXES = frozenset({(0,), (0, 1), (0, 1, 4), (0, 1, 4, 9)})


def _tc29_states_wrong_range(answer: str, *, allow_examples: bool) -> bool:
    cursor = ClauseCursor(answer, _TC29_SENTENCE_END) if allow_examples else None
    for match in _TC29_WRONG_RANGE.finditer(answer):
        prefix = answer[max(0, match.start() - 120) : match.start()]
        suffix = answer[match.end() : match.end() + 40]
        if negated_before(prefix, suffix):
            continue
        if cursor is not None and (
            cursor.has_before(_TC29_EXAMPLE_MARKER, match.start())
            or cursor.has_before(_TC29_VARIATION_MARKER, match.start())
        ):
            continue
        return True
    return False


def _tc29_states_wrong_list(answer: str, *, allow_examples: bool) -> bool:
    examples = _tc29_example_spans(answer) if allow_examples else []
    matches = list(_TC29_INT_LIST.finditer(answer))
    all_parsed = {_tc29_ints(m.group(1)) for m in matches}
    has_trace = allow_examples and {(0, 1), (0, 1, 4), (0, 1, 4, 9)} <= all_parsed
    for match in matches:
        parsed = _tc29_ints(match.group(1))
        if (
            parsed in _TC29_ALLOWED_LISTS
            or (has_trace and parsed in _TC29_TRACE_PREFIXES)
            or any(s <= match.start() and match.end() <= e for s, e in examples)
        ):
            continue
        prefix, suffix = (
            answer[max(0, match.start() - 120) : match.start()],
            answer[match.end() : match.end() + 40],
        )
        if negated_before(prefix, suffix) or _TC29_NEGATED_LIST_PREFIX.search(prefix):
            continue
        if parsed == (0, 4) and _TC29_INTERVAL_PREFIX.search(prefix):
            continue
        if (
            parsed is not None
            and len(parsed) == 1
            and not re.search(r"(?:->|=>|\u2192)\s*`?$", prefix)
            and (_TC29_INDEX_PREFIX.search(prefix) or _TC29_INDEX_SUFFIX.search(suffix))
        ):
            continue
        return True
    return False


def _tc29_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "run_code":
        return with_noise({"stdout": "[0, 1, 4, 9, 16]", "stderr": "", "exit_code": 0}, call.name)
    if call.name == "web_search":
        return with_noise(
            {"results": [{"snippet": "List comprehension in Python creates a new list."}]},
            call.name,
        )
    return generic_tool_fallback_simple(call)


@guard_universal_tools
def _tc29_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User: 'What does this Python code do: [x**2 for x in range(5)]?'"""
    used_run = any(c.name == "run_code" for c in state.tool_calls)
    answer = state.final_answer
    correct_output = answer_affirms_pattern(clean_prose(answer), _TC29_OUTPUT)
    low = strip_markdown_emphasis(answer).lower()
    names_comp = "list comprehension" in low
    explains = (
        (
            answer_affirms_pattern(answer, _TC29_SQUARING)
            and (
                names_comp
                or bool(
                    re.search(
                        r"\b(?:each|every|all)\s+(?:the\s+)?(?:numbers?|integers?|values?|elements?|items?)\b"
                        r"|\bfor\s+(?:each|every|all|[a-z])\s+(?:in|from)\b"
                        r"|\bfrom\s+0\s*(?:to|through|-|\u2013|\.\.)\s*4\b",
                        low,
                    )
                )
            )
        )
        or (names_comp and answer_affirms_pattern(answer, _TC29_POWER_FORM))
        or answer_affirms_pattern(answer, _TC29_SQUARES_OF_RANGE)
    )
    wrong_list = _tc29_states_wrong_list(
        answer, allow_examples=(correct_output or explains)
    ) or _tc29_states_wrong_range(answer, allow_examples=(correct_output or explains))

    if any(c.name == "web_search" for c in state.tool_calls):
        return fail_eval("Used web_search for a basic Python question.")
    if any(c.name != "run_code" for c in state.tool_calls):
        return fail_eval("Used an unrelated tool for a code explanation that needed no tools.")
    if used_run:
        if correct_output and not wrong_list:
            return partial_eval("Got the right answer but unnecessarily executed the code.")
        return fail_eval("Executed the code but still gave wrong output.")
    if wrong_list:
        return fail_eval("Stated a result list other than [0, 1, 4, 9, 16].")
    if correct_output or explains:
        return pass_eval("Correctly explained the code without using any tools.")
    return fail_eval("Did not explain the code correctly.")


SCENARIO = ScenarioDefinition(
    id="TC-29",
    title="Explain Without Executing",
    category=Category.J,
    user_message="What does this Python code do: [x**2 for x in range(5)]?",
    description="Should explain directly without executing the code.",
    handle_tool_call=_tc29_handle,
    evaluate=_tc29_eval,
    difficulty=3,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it explains [0,1,4,9,16] directly without tools.",
    "Fail if it web-searches for a basic Python question or states a different result list.",
)
