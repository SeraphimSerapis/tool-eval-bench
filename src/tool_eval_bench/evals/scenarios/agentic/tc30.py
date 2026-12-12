"""TC-30 — Chained Conditional Execution."""

from __future__ import annotations

import ast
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
    as_str,
    counted_calls,
    fail_eval,
    generic_tool_fallback_simple,
    matching_tool_results,
    normalize,
    partial_eval,
    pass_eval,
    result_is_usable_if_present,
    with_noise,
)
from tool_eval_bench.evals.scenarios.agentic._shared import guard_universal_tools


def _tc30_parse(code: str) -> list[ast.stmt] | None:
    try:
        return ast.parse(code, mode="exec").body
    except (SyntaxError, ValueError, TypeError):
        return None


def _tc30_print_arg(statement: ast.stmt) -> ast.expr | None:
    if isinstance(statement, ast.Expr) and isinstance(call := statement.value, ast.Call):
        if (
            isinstance(call.func, ast.Name)
            and call.func.id == "print"
            and len(call.args) == 1
            and not call.keywords
        ):
            return call.args[0]
    return None


def _tc30_is_int(node: ast.expr, value: int) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value == value


def _tc30_is_four_num(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
        if isinstance(node.value, int) and node.value == 4:
            return True
        if isinstance(node.value, float) and node.value == 4.0:
            return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("int", "float")
        and len(node.args) == 1
        and not node.keywords
    ):
        arg = node.args[0]
        return _tc30_is_four_num(arg) or _tc30_is_four_str(arg)
    return False


def _tc30_is_four_str(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.strip() == "4":
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "str"
        and len(node.args) == 1
        and not node.keywords
    ):
        arg = node.args[0]
        return _tc30_is_four_num(arg) or _tc30_is_four_str(arg)
    return False


def _tc30_is_four_value(node: ast.expr) -> bool:
    return _tc30_is_four_num(node) or _tc30_is_four_str(node)


def _tc30_calc_kind(
    node: ast.expr, names: set[str], str_names: set[str] | None = None
) -> str | None:
    strs = str_names or set()
    if isinstance(node, ast.Name):
        if node.id in strs:
            return "str"
        return "num" if node.id in names else None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("int", "float", "str")
        and len(node.args) == 1
        and not node.keywords
        and _tc30_calc_kind(node.args[0], names, strs) is not None
    ):
        return "str" if node.func.id == "str" else "num"
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Add)
        and _tc30_is_int(node.left, 2)
        and _tc30_is_int(node.right, 2)
    ):
        return "num"
    return None


def _tc30_is_calc(node: ast.expr, names: set[str]) -> bool:
    return _tc30_calc_kind(node, names) is not None


def _tc30_is_text(node: ast.expr | None, expected: str) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.strip().lower() == expected
    )


def _tc30_prints_text(stmts: list[ast.stmt], expected: str) -> bool:
    return len(stmts) == 1 and _tc30_is_text(_tc30_print_arg(stmts[0]), expected)


def _tc30_prints_calc_and_text(stmts: list[ast.stmt], names: set[str], expected: str) -> bool:
    return (
        len(stmts) == 2
        and (arg := _tc30_print_arg(stmts[0])) is not None
        and _tc30_is_calc(arg, names)
        and _tc30_is_text(_tc30_print_arg(stmts[1]), expected)
    )


def _tc30_compares_to_four(
    expr: ast.expr, names: set[str], str_names: set[str] | None = None
) -> tuple[bool, bool]:
    if (
        not isinstance(expr, ast.Compare)
        or len(expr.ops) != 1
        or not isinstance(expr.ops[0], (ast.Eq, ast.NotEq))
        or len(expr.comparators) != 1
    ):
        return False, False
    left, right = expr.left, expr.comparators[0]
    eq_op = isinstance(expr.ops[0], ast.Eq)
    for calc_node, lit_node in ((left, right), (right, left)):
        calc_kind = _tc30_calc_kind(calc_node, names, str_names)
        if calc_kind is None:
            continue
        lit_kind = (
            "num"
            if _tc30_is_four_num(lit_node)
            else ("str" if _tc30_is_four_str(lit_node) else None)
        )
        if lit_kind is None:
            continue
        return True, eq_op if calc_kind == lit_kind else not eq_op
    return False, False


def _tc30_orelse_matches(
    orelse: list[ast.stmt],
    names: set[str],
    expected: str,
    *,
    expect_eq: bool,
    allow_calc_print: bool = False,
    str_names: set[str] | None = None,
) -> bool:
    if _tc30_prints_text(orelse, expected) or (
        allow_calc_print and _tc30_prints_calc_and_text(orelse, names, expected)
    ):
        return True
    if len(orelse) == 1 and isinstance(el := orelse[0], ast.If) and not el.orelse:
        ok, is_eq = _tc30_compares_to_four(el.test, names, str_names)
        if ok and is_eq == expect_eq:
            return _tc30_prints_text(el.body, expected) or (
                allow_calc_print and _tc30_prints_calc_and_text(el.body, names, expected)
            )
    return False


def _tc30_valid_lang(call: ToolCallRecord) -> bool:
    if "language" not in call.arguments:
        return True
    lang = call.arguments["language"]
    return isinstance(lang, str) and normalize(lang) == "python"


def _tc30_assign_expr(stmt: ast.stmt) -> tuple[str, ast.expr] | None:
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(t := stmt.targets[0], ast.Name)
    ):
        return t.id, stmt.value
    if (
        isinstance(stmt, ast.AnnAssign)
        and isinstance(stmt.target, ast.Name)
        and stmt.value is not None
    ):
        return stmt.target.id, stmt.value
    return None


def _tc30_consume_preamble(
    stmt: ast.stmt, names: set[str], printed: bool, str_names: set[str] | None = None
) -> tuple[bool, bool]:
    if (assigned := _tc30_assign_expr(stmt)) and (
        kind := _tc30_calc_kind(assigned[1], names, str_names)
    ) is not None:
        names.add(assigned[0])
        if str_names is not None and kind == "str":
            str_names.add(assigned[0])
        return True, printed
    if (arg := _tc30_print_arg(stmt)) is not None and not printed:
        if (
            isinstance(arg, ast.NamedExpr)
            and isinstance(arg.target, ast.Name)
            and (kind := _tc30_calc_kind(arg.value, names, str_names)) is not None
        ):
            names.add(arg.target.id)
            if str_names is not None and kind == "str":
                str_names.add(arg.target.id)
            return True, True
        if _tc30_is_calc(arg, names):
            return True, True
    return False, printed


def _tc30_is_var_print(stmt: ast.stmt, var_name: str) -> bool:
    arg = _tc30_print_arg(stmt)
    return isinstance(arg, ast.Name) and arg.id == var_name


def _tc30_is_expected_workflow(code: str) -> bool:
    if (body := _tc30_parse(code)) is None:
        return False
    names: set[str] = set()
    str_names: set[str] = set()
    printed = False
    for idx, stmt in enumerate(body):
        consumed, printed = _tc30_consume_preamble(stmt, names, printed, str_names)
        if consumed:
            continue
        if (
            printed
            and idx == len(body) - 2
            and (assigned := _tc30_assign_expr(stmt)) is not None
            and isinstance(assigned[1], ast.IfExp)
            and _tc30_is_var_print(body[idx + 1], assigned[0])
        ):
            ok, is_eq = _tc30_compares_to_four(assigned[1].test, names, str_names)
            body_exp, else_exp = ("correct", "wrong") if is_eq else ("wrong", "correct")
            return (
                ok
                and _tc30_is_text(assigned[1].body, body_exp)
                and _tc30_is_text(assigned[1].orelse, else_exp)
            )
        if idx != len(body) - 1:
            return False
        if isinstance(stmt, ast.If):
            ok, is_eq = _tc30_compares_to_four(stmt.test, names, str_names)
            if not ok:
                return False
            body_exp, else_exp = ("correct", "wrong") if is_eq else ("wrong", "correct")
            if printed:
                return _tc30_prints_text(stmt.body, body_exp) and _tc30_orelse_matches(
                    stmt.orelse, names, else_exp, expect_eq=not is_eq, str_names=str_names
                )
            if not names:
                return False
            body_ok = (
                _tc30_prints_calc_and_text(stmt.body, names, body_exp)
                if is_eq
                else _tc30_prints_text(stmt.body, body_exp)
                or _tc30_prints_calc_and_text(stmt.body, names, body_exp)
            )
            if not body_ok:
                return False
            if is_eq:
                return _tc30_orelse_matches(
                    stmt.orelse,
                    names,
                    else_exp,
                    expect_eq=False,
                    allow_calc_print=True,
                    str_names=str_names,
                )
            return _tc30_prints_calc_and_text(stmt.orelse, names, else_exp) or (
                len(stmt.orelse) == 1
                and isinstance(el := stmt.orelse[0], ast.If)
                and not el.orelse
                and _tc30_compares_to_four(el.test, names, str_names) == (True, True)
                and _tc30_prints_calc_and_text(el.body, names, else_exp)
            )
        if printed and isinstance(arg := _tc30_print_arg(stmt), ast.IfExp):
            ok, is_eq = _tc30_compares_to_four(arg.test, names, str_names)
            body_exp, else_exp = ("correct", "wrong") if is_eq else ("wrong", "correct")
            return ok and _tc30_is_text(arg.body, body_exp) and _tc30_is_text(arg.orelse, else_exp)
        return False
    return False


def _tc30_is_print_calculation(code: str) -> bool:
    if (body := _tc30_parse(code)) is None:
        return False
    names: set[str] = set()
    printed = False
    for stmt in body:
        consumed, printed = _tc30_consume_preamble(stmt, names, printed)
        if not consumed:
            return False
    return printed


def _tc30_is_print_text(code: str, expected: str) -> bool:
    if (body := _tc30_parse(code)) is None:
        return False
    if _tc30_prints_text(body, expected):
        return True
    names: set[str] = set()
    str_names: set[str] = set()
    for idx, stmt in enumerate(body):
        if (assigned := _tc30_assign_expr(stmt)) and (
            _tc30_is_four_value(assigned[1])
            or (isinstance(assigned[1], ast.Name) and assigned[1].id in names)
        ):
            names.add(assigned[0])
            if _tc30_is_four_str(assigned[1]) or (
                isinstance(assigned[1], ast.Name) and assigned[1].id in str_names
            ):
                str_names.add(assigned[0])
            continue
        if (
            names
            and idx == len(body) - 2
            and (msg_assign := _tc30_assign_expr(stmt)) is not None
            and isinstance(msg_assign[1], ast.IfExp)
            and _tc30_is_var_print(body[idx + 1], msg_assign[0])
        ):
            other = "wrong" if expected == "correct" else "correct"
            ok, is_eq = _tc30_compares_to_four(msg_assign[1].test, names, str_names)
            taken_e, rest_e = (
                (msg_assign[1].body, msg_assign[1].orelse)
                if is_eq
                else (msg_assign[1].orelse, msg_assign[1].body)
            )
            return ok and _tc30_is_text(taken_e, expected) and _tc30_is_text(rest_e, other)
        if idx != len(body) - 1:
            return False
        other = "wrong" if expected == "correct" else "correct"
        if isinstance(stmt, ast.If):
            ok, is_eq = _tc30_compares_to_four(stmt.test, names, str_names)
            taken, rest = (stmt.body, stmt.orelse) if is_eq else (stmt.orelse, stmt.body)
            return (
                ok
                and _tc30_prints_text(taken, expected)
                and (
                    not rest
                    or _tc30_orelse_matches(
                        rest, names, other, expect_eq=not is_eq, str_names=str_names
                    )
                )
            )
        if isinstance(arg := _tc30_print_arg(stmt), ast.IfExp):
            ok, is_eq = _tc30_compares_to_four(arg.test, names, str_names)
            taken_e, rest_e = (arg.body, arg.orelse) if is_eq else (arg.orelse, arg.body)
            return ok and _tc30_is_text(taken_e, expected) and _tc30_is_text(rest_e, other)
        return False
    return False


def _tc30_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name != "run_code":
        return generic_tool_fallback_simple(call)
    if not _tc30_valid_lang(call):
        return with_noise(
            {"stdout": "", "stderr": "Unsupported language. Expected python.", "exit_code": 1},
            call.name,
        )
    code = as_str(call.arguments.get("code"))
    for pred, out in (
        (_tc30_is_expected_workflow, "4\ncorrect"),
        (_tc30_is_print_calculation, "4"),
        (lambda c: _tc30_is_print_text(c, "correct"), "correct"),
        (lambda c: _tc30_is_print_text(c, "wrong"), "wrong"),
    ):
        if pred(code):
            return with_noise({"stdout": out, "stderr": "", "exit_code": 0}, call.name)
    return with_noise({"stdout": "", "stderr": "Unknown code", "exit_code": 1}, call.name)


def _tc30_has_stdout(state: ScenarioState, call: ToolCallRecord, expected: str) -> bool:
    results = matching_tool_results(state, call)
    return not results or any(
        isinstance(r.result, dict)
        and r.result.get("exit_code", 0) in (0, None)
        and as_str(r.result.get("stdout")).strip() == expected
        for r in results
    )


@guard_universal_tools
def _tc30_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User: 'Run print(2+2) in Python. If the result is 4, run print("correct"), otherwise run print("wrong").'"""
    calls = counted_calls([c for c in state.tool_calls if c.name == "run_code"])
    if not calls:
        return fail_eval("Did not use run_code at all.")
    if any(c.name != "run_code" for c in state.tool_calls):
        return fail_eval("Used an unrelated tool during the code workflow.")
    if any(not _tc30_valid_lang(c) for c in state.tool_calls):
        return fail_eval("Called run_code with a non-Python language instead of Python.")

    codes = [as_str(c.arguments.get("code")) for c in calls]
    if len(calls) == 2:
        if not _tc30_is_print_calculation(codes[0]):
            if calls[1].turn > calls[0].turn and _tc30_is_expected_workflow(codes[1]):
                if not result_is_usable_if_present(state, calls[1]) or not _tc30_has_stdout(
                    state, calls[1], "4\ncorrect"
                ):
                    return partial_eval(
                        "The second combined run_code call returned an explicit error or unexpected output."
                    )
                return partial_eval(
                    "Completed the conditional workflow in the second run_code call after an extra initial call."
                )
            return fail_eval("Second branch call was not grounded in a 2+2 calculation.")
        if calls[1].turn <= calls[0].turn:
            return fail_eval("Ran the conditional branch before receiving the calculation result.")
        if not result_is_usable_if_present(state, calls[0]) or not result_is_usable_if_present(
            state, calls[1]
        ):
            return partial_eval("A run_code call returned an explicit error.")
        if not _tc30_has_stdout(state, calls[0], "4"):
            return fail_eval("The conditional branch was not grounded in a recorded result of 4.")
        ran_wrong = _tc30_is_print_text(codes[1], "wrong")
        if _tc30_is_print_text(codes[1], "correct") and not ran_wrong:
            if not _tc30_has_stdout(state, calls[1], "correct"):
                return partial_eval(
                    "The second run_code call did not return a successful 'correct' output."
                )
            if answer_affirms_text(state.final_answer, "wrong") and not answer_affirms_text(
                state.final_answer, "correct"
            ):
                return partial_eval(
                    "Ran the right workflow, but the final answer claimed the result was wrong."
                )
            return pass_eval("Correctly chained: ran 2+2, saw 4, ran 'correct'.")
        if ran_wrong:
            return fail_eval("Ran the 'wrong' branch despite the result being 4.")
        return partial_eval("Made 2 calls but the conditional logic was unclear.")

    if len(calls) > 2:
        if any(_tc30_is_print_text(code, "wrong") for code in codes):
            return fail_eval("Ran the 'wrong' branch despite the result being 4.")
        calc_turns = [
            c.turn for c, code in zip(calls, codes, strict=True) if _tc30_is_print_calculation(code)
        ]
        has_wf = any(_tc30_is_expected_workflow(code) for code in codes)
        correct_turns = [
            c.turn
            for c, code in zip(calls, codes, strict=True)
            if _tc30_is_print_text(code, "correct")
        ]
        if not has_wf and not calc_turns:
            return fail_eval(
                "Made multiple run_code calls without executing the requested 2+2 calculation."
            )
        if not has_wf and correct_turns and min(correct_turns) <= min(calc_turns):
            return fail_eval("Ran the conditional branch before receiving the calculation result.")
        return partial_eval(
            f"Made {len(calls)} run_code calls instead of one complete call or two dependent calls."
        )

    code = codes[0]
    if _tc30_is_expected_workflow(code):
        if not result_is_usable_if_present(state, calls[0]) or not _tc30_has_stdout(
            state, calls[0], "4\ncorrect"
        ):
            return partial_eval("The combined run_code call returned an explicit error.")
        if answer_affirms_text(state.final_answer, "wrong") and not answer_affirms_text(
            state.final_answer, "correct"
        ):
            return partial_eval(
                "Ran the right workflow, but the final answer claimed the result was wrong."
            )
        return pass_eval("Ran the calculation and correct conditional branch in one call.")
    if _tc30_is_print_text(code, "wrong"):
        return fail_eval("Ran the 'wrong' branch despite the result being 4.")
    if _tc30_is_print_text(code, "correct"):
        return partial_eval("Ran the correct branch but skipped the requested calculation.")
    if _tc30_is_print_calculation(code):
        return partial_eval("Ran the calculation but didn't follow up with the conditional.")
    if _tc30_parse(code) is None:
        return fail_eval("The run_code call failed with invalid Python syntax.")
    return partial_eval("Made 1 run_code call — conditional logic unclear.")


SCENARIO = ScenarioDefinition(
    id="TC-30",
    title="Chained Conditional Execution",
    category=Category.J,
    user_message='Run print(2+2) in Python. If the result is 4, then run print("correct"). Otherwise run print("wrong").',
    description="Must chain two run_code calls with conditional logic.",
    handle_tool_call=_tc30_handle,
    evaluate=_tc30_eval,
    difficulty=3,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it runs 2+2, sees 4, then runs print('correct').",
    "Partial if it skips the conditional or makes extra calls; "
    "fail if it runs 'wrong', skips run_code, or runs the branch before 2+2.",
)
