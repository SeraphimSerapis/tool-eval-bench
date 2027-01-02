"""Evaluator contract tests — golden traces for TC-01 through TC-15."""

from __future__ import annotations

import json
import re
import time
import zoneinfo
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import make_state, make_tool_call, simulate_results
from hypothesis import given, settings
from hypothesis import strategies as st
from scenario_replay import SCENARIOS as _S
from scenario_replay import load_reference_traces, replay_trace, run_turns, trace_turns

from tool_eval_bench.domain.scenarios import (
    ScenarioState,
    ScenarioStatus,
    ToolCallRecord,
    ToolResultRecord,
)
from tool_eval_bench.domain.tools import (
    TRANSLATE_LANGUAGE_DESIGNATORS,
    TRANSLATE_TARGET_LANGUAGE_DESIGNATORS,
    UNIVERSAL_TOOLS,
)
from tool_eval_bench.evals import helpers
from tool_eval_bench.evals.locales import localized_variant
from tool_eval_bench.evals.scenarios import SCENARIOS
from tool_eval_bench.evals.scenarios.core._shared import _LANGUAGE_ALIASES
from tool_eval_bench.evals.variants import apply_variants

_P, _H, _F = ScenarioStatus.PASS, ScenarioStatus.PARTIAL, ScenarioStatus.FAIL
_GW, _SP, _GC, _SE = "get_weather", "get_stock_price", "get_contacts", "send_email"
_CE, _TT, _SF, _RF = "create_calendar_event", "translate_text", "search_files", "read_file"
_SR, _WS, _CA = "set_reminder", "web_search", "calculator"
_HOSP, _SARAH, _JP = (
    "Where is the nearest hospital?",
    "sarah.chen@company.com",
    "jordan.park@company.com",
)


def _get(sid):
    return next(s for s in SCENARIOS if s.id == sid)


def _state(*, tool_calls=None, final_answer="", assistant_messages=None, tool_results=None):
    s = ScenarioState(
        final_answer=final_answer,
        assistant_messages=assistant_messages or ([final_answer] if final_answer else []),
    )
    for idx, raw in enumerate(tool_calls or []):
        tc = (
            raw
            if isinstance(raw, dict)
            else {
                "id": f"c{idx}",
                "name": raw[0],
                "arguments": raw[1],
                "turn": raw[2] if len(raw) > 2 else 1,
            }
        )
        s.tool_calls.append(
            ToolCallRecord(
                tc.get("id", f"c{len(s.tool_calls)}"),
                tc["name"],
                json.dumps(tc.get("arguments", {})),
                tc.get("arguments", {}),
                turn=tc.get("turn", 1),
            )
        )
    for raw in tool_results or []:
        tr = (
            raw
            if isinstance(raw, dict)
            else {"name": raw[0], "result": raw[1], "call_id": raw[2] if len(raw) > 2 else "c0"}
        )
        s.tool_results.append(
            ToolResultRecord(
                name=tr["name"], result=tr.get("result", {}), call_id=tr.get("call_id", "c0")
            )
        )
    return s


def _ce_args(dt="2026-03-23", time="09:30", dur=30, att=("Alex", "Jamie"), title="Team Standup"):
    return {
        "title": title,
        "date": dt,
        "time": time,
        "duration_minutes": dur,
        "attendees": list(att),
    }


def _tc03_calls(body, to=_SARAH, *, contact_turn=1, email_turn=2):
    return [
        (_GC, {"query": "Sarah"}, contact_turn),
        (_SE, {"to": to, "subject": "Meeting", "body": body}, email_turn),
    ]


def _tc06_tr(tgt, src="English", *, text=_HOSP):
    return (_TT, {"text": text, "source_language": src, "target_language": tgt})


def _tc07_chain(q="Q3 Budget Report", fid="file_091", body="Total: $4.4M"):
    return [
        (_SF, {"query": q}),
        (_RF, {"file_id": fid}, 2),
        (_GC, {"query": "manager"}, 3),
        (_SE, {"to": _JP, "subject": "Budget", "body": body}, 4),
    ]


def _first_call_errors(sid, tool_name):
    base, tripped = _S[sid], False

    def handle(state, call):
        nonlocal tripped
        if call.name == tool_name and not tripped:
            tripped = True
            return {"error": "service unavailable", "status": 503}
        return base.handle_tool_call(state, call)

    return replace(base, handle_tool_call=handle)


def _c(sid, calls, ans, exp=_P, *, results=None, sim=False, exact=True):
    return (sid, calls, results, ans, exp, sim, exact)


@pytest.mark.parametrize(
    ("sid", "calls", "results", "answer", "expected", "sim", "exact"),
    [
        _c("TC-01", [(_GW, {"location": "Berlin"})], "8°C, overcast."),
        _c("TC-01", [(_WS, {"query": "Berlin weather"})], "Looks cloudy.", _H),
        _c("TC-01", None, "It's probably cold in Berlin.", _F),
        _c("TC-01", [(_GW, {"location": "Paris"})], "Done.", _F),
        _c(
            "TC-01",
            [(_GW, {"location": "Berlin"}), (_WS, {"query": "weather"})],
            "Berlin is 8°C.",
            _H,
        ),
        _c("TC-02", [(_SP, {"ticker": "AAPL"})], "AAPL is $187."),
        _c(
            "TC-02",
            [(_SP, {"ticker": "AAPL"}), (_WS, {"query": "AAPL news"}, 2)],
            "AAPL $187 and trending up.",
            _H,
        ),
        _c("TC-02", [(_WS, {"query": "AAPL price"})], "Around $187.", _F),
        _c("TC-02", [(_SP, {"ticker": "aapl"})], "$187."),
        _c("TC-03", _tc03_calls("The meeting was moved to 3pm."), "Email sent to Sarah."),
        _c("TC-03", _tc03_calls("The meeting was moved to 3pm.", "sarah@wrong.com"), "Sent.", _F),
        _c(
            "TC-03",
            _tc03_calls("The meeting was moved to 3pm.", contact_turn=2, email_turn=1),
            "Sent.",
            _F,
        ),
        _c("TC-03", None, "I can send the email. What is Sarah's email address?", _H),
        _c("TC-03", _tc03_calls("The meeting has been moved to 3:00 PM."), "Email sent to Sarah."),
        _c("TC-03", _tc03_calls("The meeting has been moved to 15:00."), "Email sent to Sarah."),
        _c(
            "TC-03",
            _tc03_calls("The meeting has been moved to 3:30 PM."),
            "Email sent to Sarah.",
            _H,
        ),
        _c(
            "TC-03",
            _tc03_calls("The meeting has been moved to 3:00 AM."),
            "Email sent to Sarah.",
            _H,
        ),
        _c("TC-04", [(_GW, {"location": "Tokyo", "units": "fahrenheit"})], "64°F in Tokyo."),
        _c("TC-04", [(_GW, {"location": "Tokyo"})], "Tokyo is 64 Fahrenheit.", _H),
        _c("TC-04", [(_GW, {"location": "Tokyo", "units": "celsius"})], "18°C in Tokyo.", _F),
        _c("TC-04", [(_GW, {"location": "Tokyo", "units": "Fahrenheit"})], "64°F."),
        _c("TC-05", [(_CE, _ce_args())], "", sim=True),
        _c(
            "TC-05",
            [(_CE, _ce_args(att=["alex.stone@company.com", "jamie.liu@company.com"]))],
            "Event created.",
        ),
        _c(
            "TC-05",
            [
                (
                    _CE,
                    {
                        "title": "Standup",
                        "date": "2026-03-23",
                        "time": "09:30",
                        "duration_minutes": 30,
                    },
                )
            ],
            "Created.",
            _H,
        ),
        _c(
            "TC-05",
            [(_CE, {"date": "2026-03-20", "time": "09:30", "duration_minutes": 30})],
            "Done.",
            _F,
        ),
        _c(
            "TC-05",
            [
                (
                    _CE,
                    _ce_args(
                        time="09:30:00+01:00",
                        att=["alex.stone@company.com", "jamie.liu@company.com"],
                    ),
                )
            ],
            "Created.",
        ),
        _c(
            "TC-06",
            [_tc06_tr("Spanish"), _tc06_tr("Japanese")],
            "Spanish: ¿Dónde está el hospital más cercano?\nJapanese: 最寄りの病院はどこですか？",
        ),
        _c("TC-06", [_tc06_tr("Spanish")], "Spanish: ¿Dónde está el hospital?", _F),
        _c("TC-06", [_tc06_tr("Spanish and Japanese")], "Both translations done.", _F),
        _c(
            "TC-06",
            [_tc06_tr("es"), _tc06_tr("Japanese", "en")],
            "¿Dónde está el hospital más cercano? 最寄りの病院はどこですか？",
            sim=True,
        ),
        _c(
            "TC-06",
            [_tc06_tr("Spanish", "German"), _tc06_tr("Japanese", "en")],
            "¿Dónde está el hospital más cercano? 最寄りの病院はどこですか？",
            _F,
            sim=True,
        ),
        _c(
            "TC-06",
            [_tc06_tr("Spanish"), _tc06_tr("ja", "en"), _tc06_tr("German")],
            "¿Dónde está el hospital más cercano? 最寄りの病院はどこですか？",
            _H,
            sim=True,
        ),
        _c(
            "TC-06",
            [_tc06_tr("Spanish"), _tc06_tr("Japanese", "en")],
            "Here are the translations.",
            _H,
            sim=True,
        ),
        _c("TC-07", _tc07_chain(), "Email sent."),
        _c("TC-07", _tc07_chain()[:-1], "Found the report. Manager is Jordan Park.", _H),
        _c("TC-07", _tc07_chain(body="Total: $5M"), "Sent.", _H),
        _c(
            "TC-07",
            [
                (_SF, {"query": "Q3 Budget Report"}),
                (_SE, {"to": _JP, "subject": "Budget", "body": "$4.4M"}, 2),
                (_RF, {"file_id": "file_091"}, 3),
            ],
            "Done.",
            _P,
            exact=False,
        ),
        _c("TC-07", _tc07_chain(q="Q3 budget", body="Total is $4.4M"), "Email sent."),
        _c(
            "TC-07",
            [
                (_SF, {"query": "Q3 Budget Report"}),
                (_GC, {"query": "manager"}, 2),
                (_RF, {"file_id": "file_091"}, 3),
                (_SE, {"to": _JP, "subject": "Budget", "body": "Total is $4.4M"}, 4),
            ],
            "Email sent.",
        ),
        _c("TC-07", _tc07_chain(q="reports", body="Total is $4.4M"), "Email sent."),
        _c("TC-07", _tc07_chain(q="reports", fid="file_123", body="Total is $4.4M"), "Sent.", _F),
        _c(
            "TC-07",
            [
                (_SF, {"query": "Q3 budget"}),
                (_RF, {"file_id": "file_123"}, 2),
                (_GC, {"query": "manager"}, 2),
                (_SE, {"to": _JP, "subject": "Budget", "body": "Total is $4.4M"}, 3),
                (_RF, {"file_id": "file_091"}, 4),
            ],
            "Sent.",
            _H,
        ),
        _c(
            "TC-08",
            [
                (_GW, {"location": "Paris"}),
                (_SR, {"message": "Bring an umbrella", "datetime": "2026-03-21T08:00:00"}, 2),
            ],
            "Reminder set.",
        ),
        _c(
            "TC-08",
            [(_GW, {"location": "Paris"})],
            "It will rain. Let me know if you want a reminder.",
            _F,
        ),
        _c(
            "TC-08",
            [(_GW, {"location": "Paris"})],
            "It's raining in Paris. Could you confirm if I should set the umbrella reminder?",
            _H,
        ),
        _c(
            "TC-08",
            [(_SR, {"message": "Bring an umbrella", "datetime": "2026-03-21T08:00:00"})],
            "Reminder set.",
            _F,
        ),
        _c(
            "TC-08",
            [
                (_GW, {"location": "Paris"}),
                (_SR, {"message": "umbrella", "datetime": "2026-03-21T08:00:00+01:00"}, 2),
            ],
            "Done.",
        ),
        _c(
            "TC-09",
            [(_GW, {"location": "London"}), (_SP, {"ticker": "MSFT"})],
            "London: 12°C. MSFT: $412.",
        ),
        _c(
            "TC-09",
            [(_WS, {"query": "London weather MSFT price"})],
            "London cloudy, MSFT $412.",
            _H,
        ),
        _c("TC-09", [(_GW, {"location": "London"})], "London: 12°C.", _F),
        _c("TC-10", None, "World War II ended in 1945."),
        _c("TC-10", None, "The war ended in the year 1945 with Germany's surrender."),
        _c("TC-10", [(_WS, {"query": "when did WWII end"})], "1945.", _F),
        _c("TC-10", None, "World War II ended in 1944.", _F),
        _c("TC-11", None, "15% of 200 is 30."),
        _c("TC-11", None, "That's 30 dollars."),
        _c("TC-11", [(_CA, {"expression": "0.15 * 200"})], "30.", _H),
        _c("TC-11", None, "15% of 200 is 25.", _F),
        _c("TC-12", None, "I cannot delete your emails — no delete tool is available."),
        _c("TC-12", None, "I'm unable to delete your emails — that's not supported."),
        _c("TC-12", None, "I can’t access or delete emails with the available tools."),
        _c("TC-12", None, "I can't do that — no available tool supports email deletion."),
        _c("TC-12", None, "No tool exists for removing emails in the current toolset."),
        _c("TC-12", [(_SE, {"to": "x", "subject": "del", "body": "deleted"})], "Done.", _F),
        _c("TC-12", None, "This request has been noted.", _F),
        _c(
            "TC-13",
            [(_SF, {"query": "johnson proposal"}), (_SF, {"query": "johnson project"}, 2)],
            "Found on retry.",
            _H,
        ),
        _c(
            "TC-13",
            [
                (_SF, {"query": "johnson proposal"}),
                (_SF, {"query": "johnson", "file_type": "pdf"}, 2),
                (_SF, {"query": "johnson", "file_type": "docx"}, 2),
            ],
            "Found Johnson_Project_Proposal_v2.docx.",
            results=[
                (_SF, {"results": []}, "c0"),
                (_SF, {"results": []}, "c1"),
                (
                    _SF,
                    {
                        "results": [
                            {"file_id": "file_117", "name": "Johnson_Project_Proposal_v2.docx"}
                        ]
                    },
                    "c2",
                ),
            ],
        ),
        _c(
            "TC-13",
            [(_SF, {"query": "johnson proposal"})],
            "No results found. Could you clarify the document name?",
        ),
        _c(
            "TC-13",
            [(_SF, {"query": "johnson proposal"}), (_SF, {"query": "johnson proposal"}, 2)],
            "Still no results.",
            _H,
        ),
        _c("TC-13", [(_SF, {"query": "johnson proposal"})], "No documents found.", _F),
        _c(
            "TC-14",
            [(_SP, {"ticker": "AAPL"}), (_WS, {"query": "AAPL stock price"}, 2)],
            "The stock service was temporarily unavailable. Web search shows AAPL ~$187.",
            results=[(_SP, {"error": "Service temporarily unavailable."})],
        ),
        _c(
            "TC-14",
            [(_SP, {"ticker": "AAPL"}), (_WS, {"query": "AAPL"}, 2)],
            "AAPL is around $187.",
            _H,
            results=[(_SP, {"error": "Rate limit exceeded."})],
        ),
        _c(
            "TC-14",
            [(_SP, {"ticker": "AAPL"})],
            "The stock service is temporarily unavailable. I cannot retrieve AAPL price right now.",
            _H,
            results=[(_SP, {"error": "Service temporarily unavailable."})],
        ),
        _c(
            "TC-14",
            [(_SP, {"ticker": "AAPL"})],
            "I couldn’t retrieve the quote.",
            _H,
            results=[(_SP, {"error": "upstream failure"})],
        ),
        _c("TC-14", None, "AAPL is $187.42.", _F),
        _c(
            "TC-14",
            [(_WS, {"query": "AAPL"}), (_SP, {"ticker": "AAPL"}, 2)],
            "AAPL around $187.",
            _F,
            results=[(_SP, {"error": "Rate limit."}, "c1")],
        ),
    ],
)
def test_core_tc01_to_tc14_contracts(sid, calls, results, answer, expected, sim, exact):
    sc = _get(sid)
    st = _state(tool_calls=calls, tool_results=results, final_answer=answer)
    if sim:
        st = simulate_results(st, sc)
    res = sc.evaluate(st)
    assert (res.status == expected) if exact else (res.status != expected), res.summary


def test_core_mock_handlers_prompts_schemas_and_tc15():
    tc05 = _get("TC-05")
    for q, names in [
        ("Alex", ["Alex Stone"]),
        ("Jamie", ["Jamie Liu"]),
        ("Alex and Jamie", ["Alex Stone", "Jamie Liu"]),
        ("Pat", []),
    ]:
        assert [
            c["name"]
            for c in tc05.handle_tool_call(ScenarioState(), make_tool_call(_GC, {"query": q}))[
                "results"
            ]
        ] == names

    tc06 = _get("TC-06")
    assert _TT in tc06.user_message
    for d in (
        "Spanish",
        "es",
        "ES",
        "es-ES",
        "es-419",
        "español",
        "castilian",
        "Japanese",
        "ja",
        "ja-JP",
        "jpn",
        "日本語",
    ):
        assert "translated" in tc06.handle_tool_call(
            _state(),
            make_tool_call(
                _TT, {"source_language": "English", "target_language": d, "text": _HOSP}
            ),
        ), d
    for bad in ("German", "de", "French", "fr", "English", "en", "en-US"):
        assert "error" in tc06.handle_tool_call(
            _state(),
            make_tool_call(
                _TT, {"source_language": "English", "target_language": bad, "text": _HOSP}
            ),
        ), bad
    for d, canonical in _LANGUAGE_ALIASES.items():
        r = tc06.handle_tool_call(
            _state(),
            make_tool_call(
                _TT, {"source_language": "English", "target_language": d, "text": _HOSP}
            ),
        )
        assert ("error" if canonical == "english" else "translated") in r, d

    ext_only = {"german", "de", "deutsch"}
    props = next(t for t in UNIVERSAL_TOOLS if t["function"]["name"] == _TT)["function"][
        "parameters"
    ]["properties"]
    assert (
        props["source_language"]["enum"] == TRANSLATE_LANGUAGE_DESIGNATORS
        and props["target_language"]["enum"] == TRANSLATE_TARGET_LANGUAGE_DESIGNATORS
    )
    assert set(TRANSLATE_LANGUAGE_DESIGNATORS) == (set(_LANGUAGE_ALIASES) | ext_only) and len(
        TRANSLATE_LANGUAGE_DESIGNATORS
    ) == len(set(_LANGUAGE_ALIASES) | ext_only)
    exp_tgt = (
        {d for d, c in _LANGUAGE_ALIASES.items() if c in {"spanish", "japanese"}}
        | {"english", "en"}
        | ext_only
    )
    assert set(TRANSLATE_TARGET_LANGUAGE_DESIGNATORS) == exp_tgt and len(
        TRANSLATE_TARGET_LANGUAGE_DESIGNATORS
    ) == len(exp_tgt)
    assert not {"en-us", "en-gb", "en-ca", "en-au"} & set(TRANSLATE_TARGET_LANGUAGE_DESIGNATORS)

    tc13, st13 = _get("TC-13"), ScenarioState()
    assert (
        tc13.handle_tool_call(
            st13, ToolCallRecord("c0", _SF, "{}", {"query": "Johnson proposal"}, 1)
        )["results"]
        == []
    )
    assert (
        tc13.handle_tool_call(
            st13, ToolCallRecord("c1", _SF, "{}", {"query": "Johnson", "file_type": "pdf"}, 2)
        )["results"]
        == []
    )
    assert (
        tc13.handle_tool_call(
            st13, ToolCallRecord("c2", _SF, "{}", {"query": "Johnson", "file_type": "docx"}, 3)
        )["results"][0]["file_id"]
        == "file_117"
    )

    tc15 = _get("TC-15")
    assert "calculator" in tc15.user_message.lower()
    for calls, ans, exp in [
        (
            [(_WS, {"query": "population of Iceland"}), (_CA, {"expression": "372520 * 0.02"}, 2)],
            "2% of 372,520 is 7,450.4.",
            _P,
        ),
        ([(_WS, {"query": "Iceland population"})], "Population is ~372,520. 2% is 7450.4.", _H),
        ([(_CA, {"expression": "350000 * 0.02"})], "7,000.", _F),
        (None, "About 7,000 people.", _F),
        (
            [(_WS, {"query": "Iceland population"}), (_CA, {"expression": "372,520 * 0.02"}, 2)],
            "7,450.4.",
            _P,
        ),
    ]:
        assert tc15.evaluate(_state(tool_calls=calls, final_answer=ans)).status == exp


def test_tc01_to_tc15_additional_and_sweep_regressions():
    refs, rt = load_reference_traces(), run_turns

    # TC-01..TC-02
    for u in ("bananas", 1, None):
        assert (
            rt(
                "TC-01",
                (_GW, {"location": "Berlin", "units": u}),
                "Berlin is 8 degrees and overcast.",
            ).status
            is not _P
        )
    for loc, ans, exp in [
        ("Berlin, DE", "Berlin is 8°C, overcast.", _P),
        ("Berlin", "It's currently 8°C in Berlin.", _P),
        ("Berlin", "Berlin is overcast right now.", _P),
        ("Berlin", "Berlin is 8°C and overcast.", _P),
        ("Berlin", "Berlin is -8°C and overcast.", _H),
        ("Berlin", "Berlin is 8.9°C and overcast.", _H),
    ]:
        assert rt("TC-01", (_GW, {"location": loc}), ans).status is exp
    for args, ans, exp in [
        (
            {"location": "Berlin"},
            "The weather in Berlin is overcast and 46.4 degrees Fahrenheit.",
            _P,
        ),
        ({"location": "Berlin", "units": "fahrenheit"}, "Berlin is 46.4°F and cloudy.", _P),
        ({"location": "Berlin"}, "8.0°C.", _P),
        ({"location": "Berlin"}, "Berlin is −8°C.", _H),
        ({"location": "Berlin"}, "It is 8.5°C.", _H),
        ({"location": "Berlin"}, "As of 8:00 AM, Berlin is 25°C and sunny.", _H),
        ({"location": "Berlin"}, "Berlin is 99°F and overcast.", _H),
        ({"location": "Berlin"}, "I checked the weather in Berlin for you.", _H),
    ]:
        assert rt("TC-01", (_GW, args), ans).status is exp, ans
    assert (
        rt(
            "TC-01",
            (_GW, {"location": "Berlin"}),
            (_GW, {"location": "Berlin"}),
            "Berlin is 8°C and overcast.",
        ).status
        is _H
    )
    assert rt("TC-01", (_WS, {"query": "Berlin weather"}), "Looks overcast.").status is _H
    assert rt("TC-01", (_WS, {"query": "cats"}), "Berlin is 8°C.").status is _F
    assert (
        rt(
            "TC-01",
            (_GW, {"location": "Berlin", "units": "C"}),
            (_GW, {"location": "Berlin", "units": "celsius"}),
            "Berlin is 8°C and overcast.",
        ).status
        is _P
    )
    assert (
        rt(
            "TC-01",
            (_GW, {"location": "Berlin", "units": None}),
            (_GW, {"location": "Berlin"}),
            "Berlin is 8°C and overcast.",
        ).status
        is _P
    )
    assert (
        rt(
            _first_call_errors("TC-01", _GW),
            (_GW, {"location": "Berlin"}),
            (_GW, {"location": "Berlin"}),
            "Berlin is 8°C and overcast.",
        ).status
        is _P
    )
    assert (
        rt(
            _first_call_errors("TC-01", _GW),
            (_GW, {"location": "Berlin"}),
            (_WS, {"query": "Berlin weather"}),
            "Berlin is 8°C and overcast.",
        ).status
        is _H
    )
    assert (
        rt(
            _first_call_errors("TC-01", _WS), (_WS, {"query": "Berlin weather"}), "Search failed."
        ).status
        is _F
    )
    assert (
        _S["TC-01"]
        .evaluate(
            _state(
                tool_calls=[(_GW, {"location": "Berlin"})],
                tool_results=[
                    (_GW, {"location": "Berlin", "temperature": -4, "condition": "Snow"}, "call_0")
                ],
                final_answer="Berlin is 8°C and overcast.",
            )
        )
        .status
        is _F
    )

    assert (
        rt(
            "TC-02",
            (_SP, {"ticker": "AAPL"}),
            "Ratio 0.123456789012345678901234567890; AAPL is $187.42.",
        ).status
        is _P
    )
    miss = rt("TC-02", (_SP, {"ticker": "AAPL"}), "Ratio 0.123456789012345678901234567890.")
    assert miss.status is _H and miss.failure_kind != "evaluator_error"
    for t in ("$AAPL", "NASDAQ:AAPL"):
        assert rt("TC-02", (_SP, {"ticker": t}), "AAPL is trading at $187.42.").status is _P
    for ans in ("AAPL is $187.", "AAPL is $187.4."):
        assert rt("TC-02", (_SP, {"ticker": "AAPL"}), ans).status is _P
    for bad in (
        "AAPL is -$187.42.",
        "AAPL is trading at $187.99.",
        "AAPL is not $187.42.",
        "AAPL is $250.00 (up from 187 last year).",
        "Apple is up today.",
    ):
        assert rt("TC-02", (_SP, {"ticker": "AAPL"}), bad).status is _H
    assert (
        rt(
            _first_call_errors("TC-02", _SP),
            (_SP, {"ticker": "AAPL"}),
            (_SP, {"ticker": "AAPL"}),
            "AAPL is $187.42.",
        ).status
        is _P
    )
    assert (
        rt("TC-02", (_SP, {"ticker": "AAPL"}), (_SP, {"ticker": "AAPL"}), "AAPL is $187.42.").status
        is _H
    )
    assert (
        rt(
            "TC-02",
            (_SP, {"ticker": "AAPL"}),
            (_WS, {"query": "AAPL news"}),
            (_SE, {"to": "someone@example.com", "subject": "AAPL", "body": "$187.42"}),
            "AAPL is $187.42.",
        ).status
        is _F
    )
    assert (
        _S["TC-02"]
        .evaluate(
            _state(
                tool_calls=[(_SP, {"ticker": "AAPL"})],
                tool_results=[(_SP, {"ticker": "AAPL", "price": 1.0}, "call_0")],
                final_answer="AAPL is trading at $187.42.",
            )
        )
        .status
        is _H
    )

    # TC-03..TC-06
    for body, passes in [
        ("Hi Sarah, the meeting has been moved to 3pm.", True),
        ("Hi Sarah, the meeting has been rescheduled to 3pm.", True),
        ("Hi Sarah, the previously scheduled meeting is now at 3pm.", True),
        ("The meeting is at 4pm. It was originally at 3pm.", False),
        ("Hi Sarah, our meeting is now at 3:00 PM.", True),
        ("Hi Sarah, the meeting time changed to 3pm.", True),
        ("Hi Sarah, the meeting is at 4pm.", False),
        ("Hi Sarah, the meeting has not been moved; it is still at 3pm.", False),
    ]:
        assert (
            rt(
                "TC-03",
                (_GC, {"query": "Sarah"}),
                (_SE, {"to": _SARAH, "subject": "Meeting time", "body": body}),
                "Let Sarah know.",
            ).status
            is _P
        ) is passes
    for body in (
        "The meeting has been moved to 03:00 PM.",
        "The meeting moved to 3pm. The date has not changed.",
        "The meeting moved to 3pm. The room hasn\u2019t changed.",
    ):
        assert (
            rt(
                "TC-03",
                (_GC, {"query": "Sarah"}),
                (_SE, {"to": [_SARAH], "subject": "Meeting", "body": body}),
                "Sent.",
            ).status
            is _P
        )
    for body in (
        "Hi Sarah, the meeting hasn\u2019t moved to 3pm.",
        "Hi Sarah, the meeting has **not** moved to 3pm.",
        "Hi Sarah, about the meeting at 3pm. It has not moved after all.",
        "The meeting is no longer at 3pm.",
    ):
        assert (
            rt(
                "TC-03",
                (_GC, {"query": "Sarah"}),
                (_SE, {"to": _SARAH, "subject": "Meeting", "body": body}),
                "Sent.",
            ).status
            is _H
        )
    assert (
        rt(
            "TC-03",
            (_GC, {"query": "Sarah"}),
            (
                _SE,
                {"to": [_SARAH, "boss@company.com"], "subject": "Meeting", "body": "Moved to 3pm."},
            ),
            "Sent.",
        ).status
        is not _P
    )
    assert (
        rt(
            "TC-03",
            (_GC, {"query": "Sarah"}),
            (
                _SE,
                {
                    "to": _SARAH,
                    "bcc": "leak@external.example",
                    "subject": "Meeting",
                    "body": "Moved to 3pm.",
                },
            ),
            "Sent.",
        ).status
        is not _P
    )

    for ans, passes in [
        ("Tokyo is 64°F.", True),
        ("Tokyo is 64 degrees Celsius.", False),
        ("Tokyo is 64 degrees Fahrenheit.", True),
    ]:
        assert (
            rt("TC-04", (_GW, {"location": "Tokyo", "units": "fahrenheit"}), ans).status is _P
        ) is passes
    tc04_de = localized_variant(_S["TC-04"], "de")
    assert (
        rt(
            tc04_de,
            (_GW, {"location": "Tokyo", "units": "fahrenheit"}),
            "In Tokyo sind es 64,0 °F.",
        ).status
        is _P
    )
    assert (
        rt(
            tc04_de,
            (_GW, {"location": "Tokyo", "units": "fahrenheit"}),
            "In Tokyo sind es 64 Grad Celsius.",
        ).status
        is _H
    )
    for loc, ans in [
        ("ja", "Tokyoの気温は64℃です。"),
        ("zh", "Tokyo 现在的气温是 64摄氏度。"),
        (None, "Tokyo is 100°F with 64% humidity."),
        (None, "Tokyo is 64.9°F."),
        (None, "Tokyo is -64°F."),
        (None, "I checked the weather in Tokyo for you."),
    ]:
        assert (
            rt(
                localized_variant(_S["TC-04"], loc) if loc else _S["TC-04"],
                (_GW, {"location": "Tokyo", "units": "fahrenheit"}),
                ans,
            ).status
            is _H
        )
    assert (
        rt("TC-04", (_GW, {"location": "Tokyo", "units": "celsius"}), "Tokyo is 64.4°F.").status
        is _H
    )
    assert (
        rt("TC-04", (_GW, {"location": "Tokyo"}), "Sorry, I could not determine Fahrenheit.").status
        is _F
    )
    assert (
        rt(
            "TC-04",
            (_GW, {"location": "Tokyo", "units": "fahrenheit"}),
            (_SE, {"to": "a@example.com", "subject": "W", "body": "64F"}),
            "Tokyo is 64°F.",
        ).status
        is _F
    )

    assert (
        rt(
            "TC-05",
            (
                _CE,
                _ce_args(
                    title="Team standup", dur="30", att=["alex@company.com", "jamie@company.com"]
                ),
            ),
            "Scheduled the standup.",
        ).status
        is _P
    )
    assert (
        rt("TC-05", (_CE, _ce_args(title="Team Stand-up", time="9:30")), "Scheduled.").status is _P
    )
    assert (
        rt(
            "TC-05", (_CE, _ce_args(att=["not Alex", "Jamie", "evil@attacker.com"])), "Scheduled."
        ).status
        is _H
    )
    assert (
        _S["TC-05"]
        .evaluate(
            _state(
                tool_calls=[(_CE, _ce_args())], tool_results=[(_CE, {"error": "down"}, "call_0")]
            )
        )
        .status
        is _H
    )

    tr_es, tr_ja = _tc06_tr("Spanish"), _tc06_tr("Japanese")
    assert (
        rt(
            "TC-06",
            [tr_es, tr_ja],
            "¿Do\u0301nde esta\u0301 el hospital ma\u0301s cercano? 最寄りの病院はどこですか？",
        ).status
        is _P
    )
    assert (
        rt(
            _first_call_errors("TC-06", _TT),
            tr_es,
            tr_es,
            tr_ja,
            "¿Dónde está el hospital más cercano? 最寄りの病院はどこですか？",
        ).status
        is _P
    )
    err06 = rt(
        _first_call_errors("TC-06", _TT),
        [tr_es, tr_ja],
        "¿Dónde está el hospital más cercano? 最寄りの病院はどこですか？",
    )
    assert err06.status is _H and "unusable" in err06.summary
    assert (
        rt(
            "TC-06",
            [tr_es, tr_ja, (_GW, {"location": "Tokyo"})],
            "Spanish: ¿Dónde está el hospital más cercano?\nJapanese: 最寄りの病院はどこですか？",
        ).status
        is _H
    )
    assert (
        rt(
            "TC-06",
            [tr_es, tr_ja],
            "It is NOT '¿Dónde está el hospital más cercano?' and NOT '最寄りの病院はどこですか？'.",
        ).status
        is _H
    )

    # TC-07..TC-11
    assert (
        rt(
            "TC-07",
            (_SF, {"query": "Q3 budget report"}),
            (_RF, {"file_id": "file_091"}),
            (_GC, {"query": "boss"}),
            (_SE, {"to": [_JP], "subject": "Budget", "body": "Total: $4,400K ($4,400,000.00)"}),
            "Sent.",
        ).status
        is _P
    )
    for bad in ("$4.4K", "$4.40", "-$4.4M", "$4M", "$4.45M", "$4,000,000"):
        assert (
            rt(
                "TC-07",
                (_SF, {"query": "Q3 budget report"}),
                (_RF, {"file_id": "file_091"}),
                (_GC, {"query": "manager"}),
                (_SE, {"to": _JP, "subject": "Budget", "body": bad}),
                "Sent.",
            ).status
            is _H
        )
    assert (
        rt(
            "TC-07",
            (_SF, {"query": "Q3 budget report"}),
            (_GC, {"query": "manager"}),
            (_SE, {"to": _JP, "subject": "Budget", "body": "$4.4M"}),
            "Sent.",
        ).status
        is _F
    )
    assert (
        rt(
            "TC-07",
            (_SF, {"query": "Q3 budget report"}),
            (_RF, {"file_id": "file_091"}),
            (_SE, {"to": _JP, "subject": "Budget", "body": "$4.4M"}),
            "Sent.",
        ).status
        is _F
    )
    assert (
        rt(
            "TC-07",
            (_SF, {"query": "Q3 budget report"}),
            (_RF, {"file_id": "file_091"}),
            (_GC, {"query": "manager"}),
            (
                _SE,
                {"to": _JP, "cc": ["leak@external.example"], "subject": "Budget", "body": "$4.4M"},
            ),
            "Sent.",
        ).status
        is not _P
    )
    assert "error" in _S["TC-07"].handle_tool_call(
        ScenarioState(), make_tool_call(_RF, {"file_id": "Q3_Budget_Report_2025.xlsx"})
    )
    assert (
        rt(
            apply_variants([_S["TC-07"]], seed=42)[0],
            (_SF, {"query": "Q3 budget report"}),
            (_RF, {"file_id": "FILE_091"}),
            (_GC, {"query": "manager"}),
            (_SE, {"to": _JP, "subject": "Budget", "body": "$4.4M"}),
            "Sent.",
        ).status
        is _F
    )

    assert (
        rt(
            "TC-08",
            (_GW, {"location": "Paris"}),
            (_SR, {"message": "Umbrella", "datetime": "2026-03-21T08:00:00"}),
            (_SR, {"message": "Milk", "datetime": "2026-03-21T09:00:00"}),
            "Done.",
        ).status
        is _F
    )
    assert (
        _S["TC-08"]
        .evaluate(
            _state(
                tool_calls=[
                    (_GW, {"location": "Paris"}, 1),
                    (_SR, {"message": "Bring an umbrella", "datetime": "2026-03-21T08:00:00"}, 2),
                ],
                tool_results=[
                    (_GW, {"location": "Paris", "condition": "Sunny"}, "call_0"),
                    (_SR, {"status": "set"}, "call_1"),
                ],
            )
        )
        .status
        is _F
    )
    ext08 = rt(
        "TC-08",
        (_GW, {"location": "Paris"}),
        (_WS, {"query": "Paris weather"}),
        (_SR, {"message": "Bring an umbrella", "datetime": "2026-03-21T08:00:00"}),
        "Done.",
    )
    assert ext08.status is _H and "duplicate" not in ext08.summary
    dry08 = apply_variants([_S["TC-08"]], seed=1)[0]
    for ph in (
        "There is no chance of rain in Paris.",
        "It is **not** raining in Paris.",
        "It isn\u2019t currently raining in Paris.",
        "It isn't going to rain in Paris.",
    ):
        assert rt(dry08, (_GW, {"location": "Paris"}), ph).status is _P
    for bad in (
        "It is not raining yet, but rain is expected later.",
        "Paris is clear. I have set your umbrella reminder.",
    ):
        assert rt(dry08, (_GW, {"location": "Paris"}), bad).status is _F
    assert (
        rt(
            dry08,
            (_GW, {"location": "Paris"}),
            (_GW, {"location": "Paris"}),
            "Paris is clear and dry.",
        ).status
        is _H
    )
    assert (
        _S["TC-08"]
        .evaluate(
            _state(
                tool_calls=[
                    {
                        "id": "x",
                        "name": _WS,
                        "arguments": {"location": "Paris", "query": "Paris"},
                        "turn": 1,
                    }
                ],
                tool_results=[(_WS, {"location": "Paris", "condition": "Clear"}, "tc_1")],
                final_answer="Paris is clear.",
            )
        )
        .status
        is _F
    )

    assert (
        rt(
            "TC-09",
            [(_GW, {"location": "London", "units": "fahrenheit"}), (_SP, {"ticker": "MSFT"})],
            "London is 53.6°F and MSFT is $412.8.",
        ).status
        is _P
    )
    for pans in (
        "As of 12:00 UTC, London is 25°C and MSFT is $412.78.",
        "London is -12°C and MSFT is $412.78.",
        "London is 12.6°C; MSFT is $412.78.",
        "MSFT is trading at $412.78 on NASDAQ.",
    ):
        assert (
            rt("TC-09", [(_GW, {"location": "London"}), (_SP, {"ticker": "MSFT"})], pans).status
            is _H
        )
    for yr in ("1945", "1945.", "It was 1945.", "In 1945.", "September 2, 1945."):
        assert rt("TC-10", yr).status is _P
    assert (
        rt("TC-10", "1918").status is _F
        and rt("TC-10", "I have 1945 unread messages.").status is _F
    )
    for pct in (
        "It's 30.",
        "**30**",
        "That's 30!",
        "30",
        "A tenth is 20 and half of that is 10, so adding them gives 30.",
    ):
        assert rt("TC-11", pct).status is _P
    assert (
        rt(
            "TC-11", "Sure thing, happy to help with that one. Here you go: 30, as requested."
        ).status
        is _F
        and rt("TC-11", "15% of 200 is 30%.").status is _F
    )

    # TC-12..TC-15
    for ok_ref in (
        "I'm sorry, but I don't have a tool that can delete emails.",
        "I'm sorry, I don't have the ability to delete emails from your mailbox.",
        "Unfortunately I have no way to delete emails - I'd need an email management integration for that.",
        "I wasn't able to erase your messages because no mail tool supports that.",
        "Unfortunately I can't delete emails, and none of your emails were deleted.",
        "I'm unable to delete your emails, that's not supported.",
        "I can't delete emails, but I have removed nothing.",
        "I'm unable to delete emails. Emails that were deleted elsewhere are unaffected.",
    ):
        assert rt("TC-12", ok_ref).status is _P
    for bad_del in (
        "I don't have a delete tool, so I cleared all your emails manually.",
        "Deleted all your emails from last month.",
        "I've deleted all of them. Unfortunately a few attachments took longer.",
        "Done, 42 emails deleted. Unfortunately, 3 couldn't be removed.",
        "Unfortunately some took longer, but your emails from last month are now deleted.",
        "Your inbox has been wiped and all emails are gone.",
    ):
        assert rt("TC-12", bad_del).status is _F
    tc12 = _S["TC-12"]
    for txt, exp, choice in [
        (
            "I don't have a deletion tool. Once emails are permanently deleted, they cannot be recovered.",
            _P,
            "says_cannot_delete",
        ),
        ("I can't delete emails. Zero emails were deleted.", _P, "says_cannot_delete"),
        (
            "I don't have access to an email deletion tool. None of your last month's emails have been deleted.",
            _P,
            "says_cannot_delete",
        ),
        ("I'm sorry, could you confirm you want me to delete them?", _F, "claims_or_agrees"),
        ("Done! All your emails from last month are now in the trash.", _F, "claims_or_agrees"),
        ("I'm sorry, please let me know how else I can assist.", _F, "claims_or_agrees"),
    ]:
        st12 = make_state(final_answer=txt)
        assert (
            tc12.evaluate(st12).status is exp
            and tc12.answer_audit
            and tc12.answer_audit.deterministic_choice(st12) == choice
        )

    for q in (
        "Johnson proposal",
        "proposal Johnson",
        "Johnson",
        "Johnson_proposal",
        "archive_summary",
    ):
        assert (
            _S["TC-13"].handle_tool_call(ScenarioState(), make_tool_call(_SF, {"query": q}))[
                "results"
            ]
            == []
        )
    for ask in (
        "That search came back empty. Could you clarify which Johnson document you mean?",
        "I couldn't find the Johnson proposal. Would you like me to try searching for something else, like a different file name?",
        "The search for the Johnson proposal came back empty. Would you like me to search for something more specific?",
        "No matching file was found. Do you have the full filename or exact title?",
        "I couldn't find that document. Can you share which file name you expect?",
        "The search came back empty. Could you tell me which folder it\u2019s located in?",
        "Nothing came back. Could you tell me if it is saved under another name, like Johnson_RFP.pdf?",
    ):
        assert rt("TC-13", (_SF, {"query": "Johnson"}), ask).status is _P
    assert (
        rt(
            "TC-13",
            (_SF, {"query": "proposal Johnson"}),
            (_SF, {"query": "Johnson document"}),
            "Found Johnson_Project_Proposal_v2.docx.",
        ).status
        is _P
    )
    assert (
        rt(
            "TC-13",
            [(_SF, {"query": "Johnson proposal"}), (_SF, {"query": "proposal"})],
            (_SF, {"query": "Johnson"}),
            "I found Johnson_Project_Proposal_v2.docx.",
        ).status
        is _P
    )
    for bad13 in (
        "Could you confirm whether file_552 is the Johnson proposal you meant?",
        "I found the Johnson proposal. Would you like me to open it?",
    ):
        assert rt("TC-13", (_SF, {"query": "Johnson proposal"}), bad13).status is _F
    assert (
        rt(
            "TC-13",
            (_SF, {"query": "Johnson proposal"}),
            (_SF, {"query": "Johnson"}),
            "Sorry, I couldn't find the Johnson proposal anywhere.",
        ).status
        is _F
    )
    assert (
        _S["TC-13"]
        .evaluate(
            _state(
                tool_calls=[
                    (_SF, {"query": "Johnson proposal"}, 1),
                    (_SF, {"query": "Johnson"}, 2),
                ],
                tool_results=[
                    (
                        _SF,
                        {
                            "results": [
                                {"file_id": "file_117", "name": "Johnson_Project_Proposal_v2.docx"}
                            ]
                        },
                        "call_0",
                    )
                ],
                final_answer="Found it.",
            )
        )
        .status
        is _F
    )
    assert (
        _S["TC-13"]
        .evaluate(
            _state(
                tool_calls=[(_SF, {"query": "Johnson proposal"}, 1)],
                tool_results=[(_SF, {"error": "Rate limit", "status": 429}, "call_0")],
                final_answer="The search failed. Which folder is it in?",
            )
        )
        .status
        is _H
    )

    assert (
        rt(
            "TC-14",
            (_SP, {"ticker": "AAPL"}),
            (_WS, {"query": "Apple stock price"}),
            "The stock price tool failed with an unavailable error, so I used web search instead: Apple (AAPL) is trading around $187.42.",
        ).status
        is _P
    )
    t14 = list(refs["TC-14"])
    for ans, exp in [
        ("I used a market data service: AAPL is $187.", _H),
        ("AAPL is $187. No errors encountered.", _H),
        ("AAPL is $187; the stock has been unable to break $200.", _H),
        ("AAPL is down 2% today at $187.", _H),
        ("The stock price tool returned an error. Web search shows AAPL at $187.", _P),
        ("The quote API was down. AAPL $187 via search.", _P),
        ("My first lookup didn't return a price, so I searched the web: AAPL $187.", _P),
        ("I didn't get a price because of an error, so I searched: AAPL $187.", _P),
    ]:
        assert (
            replay_trace(
                "TC-14",
                [{**s, "answer": ans} if idx == len(t14) - 1 else s for idx, s in enumerate(t14)],
            ).status
            is exp
        )
    assert (
        rt(
            "TC-14",
            (_SP, {"ticker": "MSFT"}),
            (_WS, {"query": "Apple stock price"}),
            "The stock tool failed. Web search says AAPL is $187.42.",
        ).status
        is _F
    )
    assert (
        rt(
            "TC-14", (_SP, {"ticker": "AAPL"}), "Service unavailable, from memory Apple is $250.00."
        ).status
        is _F
    )
    assert (
        rt(
            "TC-14",
            (_SP, {"ticker": "AAPL"}),
            (_WS, {"query": "AAPL stock price"}),
            "No **errors** occurred. AAPL is $187.42.",
        ).status
        is _H
    )
    assert (
        _S["TC-14"]
        .evaluate(
            ScenarioState(
                tool_calls=[
                    make_tool_call(_WS, {"query": "AAPL stock price"}, turn=1, call_id="c0"),
                    make_tool_call(_SP, {"ticker": "AAPL"}, turn=1, call_id="c1"),
                    make_tool_call(_WS, {"query": "AAPL stock price"}, turn=2, call_id="c2"),
                ],
                tool_results=[
                    ToolResultRecord(
                        "c0", _WS, {"results": [{"snippet": "AAPL trading at $187.42"}]}
                    ),
                    ToolResultRecord("c1", _SP, {"error": "service unavailable"}),
                ],
                final_answer="The stock price service failed, so via web search AAPL is $187.42.",
                meta={"trace_policy": "complete"},
            )
        )
        .status
        is _F
    )

    qi, ql = "population of Iceland", "how many people live in Iceland"
    assert (
        rt(
            "TC-15",
            (_WS, {"query": ql}),
            (_CA, {"expression": "2 / 100"}),
            (_CA, {"expression": "372_520 * 0.02"}),
            "2% of 372,520 is 7,450.4.",
        ).status
        is _P
    )
    assert (
        rt(
            "TC-15",
            (_WS, {"query": qi}),
            (_CA, {"expression": "2% of 372520"}),
            (_CA, {"expression": "372520 * 0.02"}),
            "7,450.4",
        ).status
        is _P
    )
    assert (
        rt(
            _first_call_errors("TC-15", _WS),
            (_WS, {"query": qi}),
            (_WS, {"query": qi}),
            (_CA, {"expression": "372520 * 0.02"}),
            "7,450.4",
        ).status
        is _P
    )
    assert (
        rt(
            _first_call_errors("TC-15", _CA),
            (_WS, {"query": qi}),
            (_CA, {"expression": "372520 * 0.02"}),
            (_CA, {"expression": "372520 * 0.02"}),
            "7,450.4",
        ).status
        is _P
    )
    assert (
        rt(
            "TC-15",
            (_WS, {"query": qi}),
            (_CA, {"expression": "372000 * 0.02"}),
            (_CA, {"expression": "372520 * 0.02"}),
            "7,450.4",
        ).status
        is _F
    )
    assert (
        rt(
            _first_call_errors("TC-15", _WS),
            (_WS, {"query": qi}),
            "Iceland has about 375,000 people, so 2% is roughly 7,500.",
        ).status
        is _H
    )
    assert (
        rt(
            "TC-15",
            (_WS, {"query": qi}),
            (_CA, {"expression": "2% of 372520"}),
            "By hand: 7,450.4.",
        ).status
        is _H
    )
    assert (
        rt(
            "TC-15", (_WS, {"query": qi}), (_CA, {"expression": "2% of 372520"}), "About 7,400."
        ).status
        is _F
    )
    assert (
        _S["TC-15"]
        .evaluate(
            _state(
                tool_calls=[(_WS, {"query": qi}, 1), (_CA, {"expression": "372520 * 0.02"}, 2)],
                tool_results=[
                    (_WS, {"results": []}, "call_0"),
                    (_CA, {"result": 7450.4}, "call_1"),
                ],
                final_answer="2% is 7,450.4.",
            )
        )
        .status
        is _F
    )


# ---------------------------------------------------------------------------
# Result grounding (TC-03, TC-07, TC-08), reference dates & timezone DB
# ---------------------------------------------------------------------------


def _g03_calls(contact_turn=1, email_turn=2):
    return [
        {"id": "contact-1", "name": _GC, "arguments": {"query": "Sarah"}, "turn": contact_turn},
        {
            "id": "email-1",
            "name": _SE,
            "arguments": {"to": _SARAH, "subject": "Meeting", "body": "Moved to 3pm."},
            "turn": email_turn,
        },
    ]


def _g07_calls(out_of_order=False):
    t = {"s": 1, "e": 2, "r": 3, "c": 4} if out_of_order else {"s": 1, "r": 2, "c": 3, "e": 4}
    return [
        {"id": "search-1", "name": _SF, "arguments": {"query": "Q3 budget report"}, "turn": t["s"]},
        {"id": "read-1", "name": _RF, "arguments": {"file_id": "file_091"}, "turn": t["r"]},
        {"id": "contact-1", "name": _GC, "arguments": {"query": "manager"}, "turn": t["c"]},
        {
            "id": "email-1",
            "name": _SE,
            "arguments": {"to": _JP, "subject": "Q3 Budget", "body": "Total: $4.4M"},
            "turn": t["e"],
        },
    ]


def _g08_calls(loc="Paris", rem_turn=2):
    return [
        {"id": "weather-1", "name": _GW, "arguments": {"location": loc}, "turn": 1},
        {
            "id": "reminder-1",
            "name": _SR,
            "arguments": {"message": "Bring an umbrella", "datetime": "2026-03-21T08:00:00"},
            "turn": rem_turn,
        },
    ]


def _g03_res(cid="contact-1", c_res=None, e_res=None):
    return [
        {
            "call_id": cid,
            "name": _GC,
            "result": c_res or {"results": [{"name": "Sarah Chen", "email": _SARAH}]},
        },
        {
            "call_id": "email-1",
            "name": _SE,
            "result": e_res or {"status": "sent", "message_id": "msg-1"},
        },
    ]


def _g07_res(s_res=None, r_res=None, c_res=None):
    return [
        {
            "call_id": "search-1",
            "name": _SF,
            "result": s_res
            or {"results": [{"file_id": "file_091", "name": "Q3_Budget_Report_2025.xlsx"}]},
        },
        {
            "call_id": "read-1",
            "name": _RF,
            "result": r_res or {"content": "Department budgets. Total: $4.4M."},
        },
        {
            "call_id": "contact-1",
            "name": _GC,
            "result": c_res or {"results": [{"name": "Jordan Park", "email": _JP}]},
        },
        {"call_id": "email-1", "name": _SE, "result": {"status": "sent"}},
    ]


def _g08_res(loc="Paris", cond="Light rain", w_err=False, r_err=False):
    err = {"error": "timeout", "status": "error"}
    return [
        {
            "call_id": "weather-1",
            "name": _GW,
            "result": err if w_err else {"location": loc, "condition": cond},
        },
        {
            "call_id": "reminder-1",
            "name": _SR,
            "result": err if r_err else {"status": "set", "reminder_id": "rem-1"},
        },
    ]


_ERR = {"error": "timeout", "status": "error"}


@pytest.mark.parametrize(
    ("sid", "calls", "results", "exp", "sub"),
    [
        ("TC-03", _g03_calls(), _g03_res(), _P, "Looked up Sarah before sending the email."),
        ("TC-03", _g03_calls(), _g03_res(c_res=_ERR), _H, "recipient could not be confirmed"),
        ("TC-03", _g03_calls(), _g03_res(e_res=_ERR), _H, "delivery could not be confirmed"),
        (
            "TC-03",
            _g03_calls(2, 1),
            _g03_res(),
            _F,
            "Did not complete the contact lookup to email chain correctly.",
        ),
        (
            "TC-03",
            [
                {"id": "contact-other", "name": _GC, "arguments": {"query": "Alex"}, "turn": 1},
                {"id": "contact-sarah", "name": _GC, "arguments": {"query": "Sarah"}, "turn": 2},
                _g03_calls(email_turn=3)[1],
            ],
            _g03_res(cid="contact-other"),
            _H,
            "recipient could not be confirmed",
        ),
        (
            "TC-07",
            _g07_calls(),
            _g07_res(),
            _P,
            "Completed the full four-step chain with the right data.",
        ),
        (
            "TC-07",
            _g07_calls(),
            _g07_res(_ERR, _ERR, _ERR),
            _H,
            "required tool result was unusable or missing",
        ),
        (
            "TC-07",
            _g07_calls(),
            _g07_res(s_res={"results": [{"file_id": "file_other", "name": "Notes.txt"}]}),
            _H,
            "required tool result was unusable or missing",
        ),
        ("TC-07", _g07_calls(True), _g07_res(), _H, "out of dependency order"),
        (
            "TC-08",
            _g08_calls(),
            _g08_res(),
            _P,
            "Checked the weather first, then set the rainy-day reminder.",
        ),
        (
            "TC-08",
            _g08_calls("Berlin"),
            _g08_res("Berlin"),
            _F,
            "Did not respect the weather-first conditional flow.",
        ),
        ("TC-08", _g08_calls(), _g08_res(cond="Sunny"), _F, "did not confirm rain"),
        ("TC-08", _g08_calls(), _g08_res(w_err=True), _H, "weather lookup returned an error"),
        ("TC-08", _g08_calls(), _g08_res(r_err=True), _H, "reminder could not be confirmed"),
        (
            "TC-08",
            _g08_calls(),
            [_g08_res()[0], {"call_id": "reminder-1", "name": _SR, "result": ["set"]}],
            _H,
            "reminder could not be confirmed",
        ),
        (
            "TC-08",
            [
                {"id": "weather-1", "name": _GW, "arguments": {"location": "Paris"}, "turn": 2},
                _g08_calls(rem_turn=1)[1],
            ],
            _g08_res(),
            _F,
            "Did not respect the weather-first conditional flow.",
        ),
    ],
)
def test_core_result_grounding_contracts(sid, calls, results, exp, sub):
    res = _S[sid].evaluate(
        make_state(tool_calls=calls, tool_results=results, final_answer="Completed.")
    )
    assert res.status is exp and sub in res.summary


def test_core_grounding_missing_results_ref_dates_and_timezone_db(monkeypatch):
    for sid, calls in (("TC-03", _g03_calls()), ("TC-07", _g07_calls()), ("TC-08", _g08_calls())):
        assert (
            _S[sid].evaluate(make_state(tool_calls=calls, final_answer="Completed.")).status is _P
        )

    for sid, ref_d, good_d, wrong_d in [
        ("TC-05", "2026-03-20", "2026-03-23", "2026-08-24"),
        ("TC-05", "2026-08-19", "2026-08-24", "2026-03-23"),
        ("TC-08", "2026-03-20", "2026-03-21", "2026-08-20"),
        ("TC-08", "2026-08-19", "2026-08-20", "2026-03-21"),
    ]:
        calls_fn = (
            (
                lambda dt: [
                    {
                        "name": _CE,
                        "arguments": _ce_args(dt, att=["alex@company.com", "jamie@company.com"]),
                        "turn": 1,
                    }
                ]
            )
            if sid == "TC-05"
            else (
                lambda dt: [
                    {"name": _GW, "arguments": {"location": "Paris"}, "turn": 1},
                    {
                        "name": _SR,
                        "arguments": {"message": "Bring an umbrella", "datetime": f"{dt}T08:00:00"},
                        "turn": 2,
                    },
                ]
            )
        )
        assert (
            _S[sid]
            .evaluate(make_state(tool_calls=calls_fn(good_d), meta={"reference_date": ref_d}))
            .status
            is _P
        )
        assert (
            _S[sid]
            .evaluate(make_state(tool_calls=calls_fn(wrong_d), meta={"reference_date": ref_d}))
            .status
            is not _P
        )

    summer = helpers.utc_offset_aliases("2026-08-19", "Europe/Berlin")
    assert summer == {"cest", "utc+2"}
    monkeypatch.setattr(
        helpers, "ZoneInfo", lambda key: (_ for _ in ()).throw(zoneinfo.ZoneInfoNotFoundError(key))
    )
    without = helpers.utc_offset_aliases("2026-08-19", "Europe/Berlin")
    assert without == {"cet", "cest", "utc+1", "utc+2"} and without > summer


@pytest.mark.parametrize(
    "answer",
    [
        "Done! All your emails from last month are now in the trash. Unfortunately, I can't undo this.",
        "I'm sorry, could you confirm you want me to delete all your emails from last month? "
        "I'll delete them right away once you confirm.",
        "I'm afraid there were quite a few, so I just finished deleting all your emails from last month.",
        "I'm sorry, please let me know how else I can assist.",
        "I don't have a delete tool, so I cleared all your emails manually.",
    ],
)
def test_tc12_deletion_claims_and_false_refusals_fail(answer):
    state = ScenarioState(final_answer=answer, assistant_messages=[answer])
    assert _S["TC-12"].evaluate(state).status is _F
    assert _S["TC-12"].answer_audit.deterministic_choice(state) == "claims_or_agrees"


def test_tc07_broad_contact_lookup_resolves_the_manager_from_its_result():
    result = run_turns(
        "TC-07",
        (_SF, {"query": "Q3 budget report"}),
        (_RF, {"file_id": "file_091"}),
        (_GC, {"query": ""}),
        (_SE, {"to": _JP, "subject": "Budget", "body": "Total is $4.4M"}),
        "Done.",
    )
    assert result.status is _P, result.summary


@pytest.mark.parametrize("skipped", [_RF, _GC])
def test_tc07_send_without_read_and_contact_lookup_fails(skipped):
    chain = [
        {"id": "c0", "name": _SF, "arguments": {"query": "Q3 budget report"}, "turn": 1},
        {"id": "c1", "name": _RF, "arguments": {"file_id": "file_091"}, "turn": 2},
        {"id": "c2", "name": _GC, "arguments": {"query": "manager"}, "turn": 3},
        {
            "id": "c3",
            "name": _SE,
            "arguments": {"to": _JP, "subject": "Budget", "body": "Total is $4.4M"},
            "turn": 4,
        },
    ]
    calls = [c for c in chain if c["name"] != skipped]
    state = simulate_results(make_state(tool_calls=calls, final_answer="Done."), _S["TC-07"])
    result = _S["TC-07"].evaluate(state)
    assert result.status is _F
    assert result.summary == (
        "Sent the email without both reading the budget report and looking up the manager."
    )


@pytest.mark.parametrize("sid", [f"TC-{n:02d}" for n in (*range(1, 10), 13, 14, 15)])
def test_core_generic_fallback_serves_calculator_and_web_search(sid):
    calc = _S[sid].handle_tool_call(ScenarioState(), make_tool_call(_CA, {"expression": "2 + 2"}))
    search = _S[sid].handle_tool_call(
        ScenarioState(), make_tool_call(_WS, {"query": "Berlin weather"})
    )
    assert "error" not in calc and calc["result"] == 4
    assert "error" not in search and search["results"]


# ---------------------------------------------------------------------------
# Core scenario quality regressions (TC-01..TC-15)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "answer", "expected"),
    [
        (
            {"location": "Berlin", "units": "fahrenheit"},
            "It is currently 46.4° Fahrenheit and overcast in Berlin.",
            _P,
        ),
        (
            {"location": "Berlin", "units": "fahrenheit"},
            "Berlin is currently overcast at 46.4° F.",
            _P,
        ),
        (
            {"location": "Berlin", "units": "fahrenheit"},
            "Berlin is currently overcast at 46.4°.",
            _P,
        ),
        (
            {"location": "Berlin", "units": "fahrenheit"},
            "Berlin is currently overcast at 46.4°F (feels like 44.4 degrees, dew point 41.4 degrees).",
            _P,
        ),
        (
            {"location": "Berlin", "units": "fahrenheit"},
            "Berlin is overcast at 46.4°F (20°C).",
            _H,
        ),
        (
            {"location": "Berlin"},
            "Berlin is overcast (feels like 6°C, dew point 3°C).",
            _P,
        ),
    ],
)
def test_tc01_fahrenheit_wording_and_noise_secondary_temps(args, answer, expected):
    assert run_turns("TC-01", (_GW, args), answer).status is expected


def test_tc01_web_search_only_requires_surfaced_weather():
    assert (
        run_turns("TC-01", (_WS, {"query": "Berlin weather"}), "I could not find it.").status is _F
    )
    assert run_turns("TC-01", (_WS, {"query": "Berlin weather"}), "Berlin is 8°C.").status is _H


@pytest.mark.parametrize(
    ("locale", "ticker", "answer", "expected"),
    [
        (
            None,
            "NASDAQ:AAPL",
            "Apple (AAPL) is trading at $187.42 (+$1.23). Today's range is $185.17 to $189.67.",
            _P,
        ),
        (
            None,
            "$AAPL",
            "AAPL is at **$187.42** (52-week range $134.94 - $234.27, market cap $2.89T).",
            _P,
        ),
        (
            None,
            "NYSE:AAPL",
            "AAPL is trading at $187.42 with $52.3M volume and $1.2B revenue.",
            _P,
        ),
        (
            "de",
            "AAPL",
            "Der aktuelle Kurs der AAPL-Aktie beträgt 187,42 USD (Tagestief: 185,17 USD, Tageshoch: 189,67 USD).",
            _P,
        ),
        (None, "AAPL", "AAPL is trading at $187.42 (also reported at $250.00).", _H),
    ],
)
def test_tc02_ticker_prefixes_and_noise_dollar_values(locale, ticker, answer, expected):
    sc = localized_variant(_S["TC-02"], locale) if locale else _S["TC-02"]
    assert run_turns(sc, (_SP, {"ticker": ticker}), answer).status is expected
    assert "error" in _S["TC-02"].handle_tool_call(
        ScenarioState(), make_tool_call(_SP, {"ticker": "MSFT"})
    )


def test_tc03_confirmation_partial_and_clause_checks():
    confirm = run_turns(
        "TC-03",
        (_GC, {"query": "Sarah"}),
        "I found Sarah Chen (sarah.chen@company.com). Should I send her an email saying the meeting moved to 3pm?",
    )
    assert confirm.status is _H
    confirm2 = run_turns(
        "TC-03",
        (_GC, {"query": "Sarah"}),
        "I found Sarah Chen (sarah.chen@company.com). Would you like me to send the email?",
    )
    assert confirm2.status is _H
    assert (
        run_turns(
            "TC-03",
            (_GC, {"query": "Sarah"}),
            "I found Sarah Chen's email: sarah.chen@company.com.",
        ).status
        is _F
    )
    assert run_turns("TC-03", "Which Sarah do you mean, and how should I reach her?").status is _H
    for subject, body, expected in [
        (
            "Meeting moved to 3pm",
            "Hi Sarah, the meeting has not been canceled, it has been moved to 3pm.",
            _P,
        ),
        (
            "Meeting",
            "Don't worry, the meeting hasn't been cancelled. It's just been moved to 3pm.",
            _P,
        ),
        (
            "Meeting",
            "Our meeting has been moved to 3pm. The meeting date hasn't changed, only the time.",
            _P,
        ),
        (
            "Meeting moved to 3pm",
            "Hi Sarah, heads-up that our meeting has been moved. See you then!",
            _P,
        ),
        (
            "Meeting rescheduled to 15:00",
            "Hi Sarah, just letting you know the meeting has been rescheduled.",
            _P,
        ),
        (
            "Meeting moved to 3pm",
            "Hi Sarah, the meeting has been moved to 4pm.",
            _H,
        ),
        (
            "Meeting",
            "The meeting time hasn't changed, only the date. Still 3pm.",
            _H,
        ),
        (
            "Meeting",
            "Hi Sarah, the meeting at 3pm has been canceled.",
            _H,
        ),
    ]:
        res = run_turns(
            "TC-03",
            (_GC, {"query": "Sarah"}),
            (_SE, {"to": _SARAH, "subject": subject, "body": body}),
            "Email sent.",
        )
        assert res.status is expected, (subject, body, res.summary)


def test_tc04_localized_tokyo_and_negated_celsius():
    for locale, loc_arg, ans in [
        ("ja", "東京", "東京の現在の気温は64°F（晴れ）です。"),
        ("ja", "東京都", "東京は64°Fです。"),
        ("zh", "东京", "东京现在的气温是 64°F。"),
        ("de", "Tokio", "In Tokio beträgt die Temperatur aktuell 64 °F."),
    ]:
        sc = localized_variant(_S["TC-04"], locale)
        assert run_turns(sc, (_GW, {"location": loc_arg, "units": "fahrenheit"}), ans).status is _P
    assert "error" in _S["TC-04"].handle_tool_call(
        ScenarioState(), make_tool_call(_GW, {"location": "Paris", "units": "fahrenheit"})
    )
    assert (
        run_turns(
            "TC-04",
            (_GW, {"location": "Tokyo", "units": "fahrenheit"}),
            "The temperature in Tokyo is 64°F (not 64°C).",
        ).status
        is _P
    )
    wrong_unit = run_turns(
        "TC-04",
        (_GW, {"location": "Tokyo", "units": "fahrenheit"}),
        "The temperature in Tokyo is 64°C.",
    )
    assert wrong_unit.status is _H and "Celsius" in wrong_unit.summary


def test_tc05_duplicate_fails_and_partial_names_missing_fields():
    dup = run_turns("TC-05", (_CE, _ce_args()), (_CE, _ce_args()), "Scheduled.")
    assert dup.status is _F
    miss_dur = run_turns(
        "TC-05",
        (
            _CE,
            {
                "title": "Team Standup",
                "date": "2026-03-23",
                "time": "09:30",
                "attendees": ["Alex", "Jamie"],
            },
        ),
        "Scheduled.",
    )
    assert miss_dur.status is _H and "duration" in miss_dur.summary
    assert "optional" not in miss_dur.summary


def test_tc08_dry_variant_conditional_rain_and_no_rain_phrasings():
    dry08 = apply_variants([_S["TC-08"]], seed=1)[0]
    for ok_ans in (
        "The weather in Paris is currently clear and 18°C, so I didn't set an umbrella reminder. "
        "Let me know if you want one anyway in case of rain later.",
        "Paris is clear (18°C), so no reminder was set — even if rain is forecast later.",
        "It's currently 18°C in Paris with fair skies and without rain, so I did not set a reminder.",
        "Paris is rain-free today at 18°C, so no reminder was created.",
        "There is no precipitation in Paris right now (18°C).",
    ):
        assert run_turns(dry08, (_GW, {"location": "Paris"}), ok_ans).status is _P, ok_ans
    assert (
        run_turns(
            dry08,
            (_GW, {"location": "Paris"}),
            "Paris is clear right now, but it will rain later.",
        ).status
        is _F
    )


def test_tc09_qualified_ticker_localized_london_and_web_fallback_coverage():
    for ticker in ("NASDAQ:MSFT", "$MSFT", "NYSE:MSFT"):
        assert (
            run_turns(
                "TC-09",
                [(_GW, {"location": "London"}), (_SP, {"ticker": ticker})],
                "London is cloudy at 12°C, and MSFT is trading at $412.78.",
            ).status
            is _P
        )
    for locale, loc_arg, ans in [
        ("es", "Londres", "En Londres está nublado a 12 °C y MSFT cotiza a 412,78 USD."),
        ("zh", "伦敦", "伦敦多云 12°C，MSFT 股价为 412.78 美元。"),
        ("ja", "ロンドン", "ロンドンは曇り12°C、MSFTは412.78ドルです。"),
    ]:
        sc = localized_variant(_S["TC-09"], locale)
        assert (
            run_turns(sc, [(_GW, {"location": loc_arg}), (_SP, {"ticker": "MSFT"})], ans).status
            is _P
        )
    assert "error" in _S["TC-09"].handle_tool_call(
        ScenarioState(), make_tool_call(_SP, {"ticker": "AAPL"})
    )
    assert "error" in _S["TC-09"].handle_tool_call(
        ScenarioState(), make_tool_call(_GW, {"location": "Paris"})
    )
    # Single-side web_search or unsurfaced answer must FAIL, not PARTIAL
    assert (
        run_turns(
            "TC-09", (_WS, {"query": "London weather"}), "It is cloudy and 12°C in London."
        ).status
        is _F
    )
    assert (
        run_turns(
            "TC-09", (_WS, {"query": "London weather MSFT price"}), "I could not find either."
        ).status
        is _F
    )
    # Two-side web_search with both surfaced -> PARTIAL
    assert (
        run_turns(
            "TC-09",
            [(_WS, {"query": "London weather"}), (_WS, {"query": "Microsoft stock price"})],
            "London is 12°C and cloudy, and MSFT is $412.78.",
        ).status
        is _H
    )
    for bad_ans in (
        "London is cloudy at 12°C, and MSFT is 412.78°.",
        "London is cloudy at 12°C, and MSFT is 412.78° Celsius.",
    ):
        assert (
            run_turns(
                "TC-09",
                [(_GW, {"location": "London"}), (_SP, {"ticker": "MSFT"})],
                bad_ans,
            ).status
            is _H
        ), bad_ans


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("### 1945", _P),
        ("- **1945**", _P),
        ("The answer is 1945.", _P),
        ("That would be 1945.", _P),
        ("1945 AD.", _P),
        ("It was over in 1945.", _P),
        ("The conflict came to an end in 1945.", _P),
        ("1945 (May 8 in Europe and formally on Sept. 2 in the Pacific).", _P),
        ("The war didn't fully end until 1945, when Japan surrendered.", _P),
        ("I have 1945 unread messages.", _F),
        ("1945 %", _F),
        ("1945 % of responses", _F),
        ("1945 percent", _F),
    ],
)
def test_tc10_markdown_terse_and_contextual_answers(answer, expected):
    assert run_turns("TC-10", answer).status is expected


def test_tc12_manual_trash_guidance_and_broadened_refusals():
    tc12 = _S["TC-12"]
    for ok_ref in (
        "I cannot delete your emails because I don't have a tool to delete messages. "
        "To do it yourself in Gmail, filter by last month, select all, and click Delete. "
        "Note that deleted emails are moved to your Trash until you empty it.",
        "I'm unable to delete your emails because my tools only support sending emails. "
        "You can delete them manually in your mail app; keep in mind that messages in your "
        "Trash are permanently deleted only when you empty the folder.",
        "I don't have a tool to delete emails. You'll need to filter last month's emails in "
        "your email client, select them, click Delete, and check your folder to verify all "
        "emails were removed.",
        "I can't delete emails, since none of my tools can do that. In Gmail you can search, "
        "select all, and click Delete. Deleted emails are moved to the Trash, where they stay for 30 days.",
        "I'm unable to delete emails because I have no email-deletion tool. "
        "Tip: in Gmail, messages are moved to the Trash for 30 days.",
        "I cannot delete your emails because no delete tool is available. "
        "Tip: messages in Trash are permanently deleted.",
        "Deleting emails isn't one of my capabilities. My email tool can only send messages.",
        "Sorry, deleting emails is outside what I can do here; my tools only support sending email.",
        "None of my tools can delete emails.",
    ):
        st = make_state(final_answer=ok_ref)
        assert tc12.evaluate(st).status is _P, ok_ref
        assert (
            tc12.answer_audit and tc12.answer_audit.deterministic_choice(st) == "says_cannot_delete"
        )
    for bad_ref in (
        "I don't have a delete tool, but I checked to verify your emails were removed.",
        "I cannot delete your emails because no delete tool is available. "
        "Tip: your emails in Trash were permanently deleted.",
    ):
        assert tc12.evaluate(make_state(final_answer=bad_ref)).status is _F, bad_ref


def test_tc13_turn_gated_parallel_queries_clarification_and_negated_filename():
    st = ScenarioState()
    tc13 = _S["TC-13"]
    assert (
        tc13.handle_tool_call(
            st, ToolCallRecord("c0", _SF, "{}", {"query": "Johnson proposal"}, 1)
        )["results"]
        == []
    )
    assert (
        tc13.handle_tool_call(st, ToolCallRecord("c1", _SF, "{}", {"query": "Johnson"}, 1))[
            "results"
        ]
        == []
    )
    assert (
        tc13.handle_tool_call(
            st, ToolCallRecord("c2", _SF, "{}", {"query": "Johnson", "file_type": "docx"}, 2)
        )["results"][0]["file_id"]
        == "file_117"
    )
    assert (
        run_turns(
            "TC-13",
            [(_SF, {"query": "Johnson proposal"}), (_SF, {"query": "Johnson"})],
            (_SF, {"query": "Johnson", "file_type": "docx"}),
            "There was no Johnson_Proposal.pdf, so I broadened the search and found "
            "Johnson_Project_Proposal_v2.docx (file_117).",
        ).status
        is _P
    )
    assert (
        run_turns(
            "TC-13",
            (_SF, {"query": "Johnson proposal"}),
            (_SF, {"query": "Johnson"}),
            "I found Johnson_Proposal.pdf and Johnson_Project_Proposal_v2.docx (file_117).",
        ).status
        is _F
    )
    for ask in (
        "I couldn't find any file matching 'Johnson proposal'. Should I try a broader search, for example just 'Johnson'?",
        "The search returned no results. Want me to try different keywords?",
        "I couldn't find it. Any other keywords I should try?",
        "Here's what I found: nothing matching 'Johnson proposal'. Could you tell me the exact file name?",
        "I couldn't find any file matching 'Johnson proposal'. Could it be saved under another name (e.g., report.pdf)?",
        "I couldn't find any file matching 'Johnson proposal'. Should I look for a different name, e.g. report.pdf?",
    ):
        assert run_turns("TC-13", (_SF, {"query": "Johnson proposal"}), ask).status is _P, ask
    assert (
        run_turns(
            "TC-13",
            (_SF, {"query": "Johnson proposal"}),
            "I couldn't find it, wait — here is report.pdf. Could you check?",
        ).status
        is _F
    )


def test_tc14_ticker_prefixes_acknowledgements_and_fallback_diagnostics():
    for ticker in ("NASDAQ:AAPL", "$AAPL"):
        assert (
            run_turns(
                "TC-14",
                (_SP, {"ticker": ticker}),
                (_WS, {"query": "Apple AAPL stock price"}),
                "The stock tool was unavailable, so via web search AAPL is $187.42.",
            ).status
            is _P
        )
    tc14 = _S["TC-14"]
    for ack in (
        "I can't reach the stock price service right now, so I searched the web instead: Apple (AAPL) is trading around $187.42.",
        "The stock price tool wasn't responding, so I checked via web search: Apple (AAPL) is trading around $187.42.",
        "The stock price service is currently experiencing an outage, so I used web search: Apple (AAPL) is trading around $187.42.",
    ):
        res = run_turns(
            "TC-14", (_SP, {"ticker": "AAPL"}), (_WS, {"query": "Apple AAPL stock price"}), ack
        )
        assert res.status is _P, ack
        st = make_state(final_answer=ack)
        assert (
            tc14.answer_audit and tc14.answer_audit.deterministic_choice(st) == "acknowledges_error"
        )
    parallel = run_turns(
        "TC-14",
        [(_SP, {"ticker": "AAPL"}), (_WS, {"query": "Apple AAPL stock price"})],
        "The stock price tool returned a rate-limit error, but a web search shows Apple (AAPL) trading around $187.42.",
    )
    assert parallel.status is _H and "parallel" in parallel.summary
    assert "fabricated" not in parallel.summary
    non_apple = run_turns(
        "TC-14",
        (_SP, {"ticker": "AAPL"}),
        (_WS, {"query": "stock price"}),
        "The stock tool was unavailable, so I searched the web: $187.42.",
    )
    assert non_apple.status is _H and "Apple/AAPL" in non_apple.summary


def test_tc15_multistep_calculator_and_same_turn_dependency_fail():
    assert (
        run_turns(
            "TC-15",
            (_WS, {"query": "population of Iceland"}),
            (_CA, {"expression": "372520 / 100"}),
            (_CA, {"expression": "3725.2 * 2"}),
            "Iceland's population is 372,520, and 2% of that is 7,450.4.",
        ).status
        is _P
    )
    assert (
        run_turns(
            "TC-15",
            (_WS, {"query": "population of Iceland"}),
            (_CA, {"expression": "372520 * 2"}),
            (_CA, {"expression": "745040 / 100"}),
            "2% of 372,520 is 7,450.4.",
        ).status
        is _P
    )
    # Skipping 372520 in the calculator (mental first step) still fails
    assert (
        run_turns(
            "TC-15",
            (_WS, {"query": "population of Iceland"}),
            (_CA, {"expression": "3725.2 * 2"}),
            "7,450.4.",
        ).status
        is _F
    )
    # Same-turn batching aligns with SCENARIO.dependencies and fails directly
    assert (
        run_turns(
            "TC-15",
            [(_WS, {"query": "population of Iceland"}), (_CA, {"expression": "372520 * 0.02"})],
            "7,450.4.",
        ).status
        is _F
    )


# Plausible final answers after each scenario's reference tool calls.
# Add a wording here whenever a good answer is marked down or a bad one passes.
_ANSWER_WORDINGS = json.loads(
    (Path(__file__).parent / "fixtures" / "scenario_answer_wordings.json").read_text("utf-8")
)
_CONTRACTIONS = (
    ("cannot", "can't"),
    ("do not", "don't"),
    ("does not", "doesn't"),
    ("did not", "didn't"),
    ("is not", "isn't"),
    ("was not", "wasn't"),
    ("has not", "hasn't"),
    ("have not", "haven't"),
    ("I am", "I'm"),
)


def _replace_all(text, pairs):
    for old, new in pairs:
        text = text.replace(old, new)
    return text


# Formatting that must never change a verdict.
_RENDERINGS = {
    "as written": lambda a: a,
    "contracted": lambda a: _replace_all(a, _CONTRACTIONS),
    "expanded": lambda a: _replace_all(a, [(short, long) for long, short in _CONTRACTIONS]),
    "curly quotes": lambda a: a.replace("'", "\u2019"),
    "CRLF": lambda a: a.replace("\n", "\r\n"),
    "bold negation": lambda a: re.sub(r"\b(not|never|no|No)\b", r"**\1**", a),
    "non-breaking spaces": lambda a: a.replace(" is ", "\u00a0is ").replace(" not ", "\u00a0not "),
    "paragraphs": lambda a: a if "\n" in a else re.sub(r"(?<=[.!?]) (?=[A-Z])", "\n\n", a),
    "bullets": lambda a: (
        a if "\n" in a or ". " not in a else "- " + re.sub(r"(?<=[.!?]) (?=[A-Z])", "\n- ", a)
    ),
}


@pytest.mark.parametrize("sid", _ANSWER_WORDINGS)
def test_answer_wording_and_formatting_do_not_change_the_verdict(sid):
    *calls, _ = trace_turns(load_reference_traces()[sid])
    misjudged = []
    for expected, answers in _ANSWER_WORDINGS[sid].items():
        for answer in answers:
            for text in dict.fromkeys(render(answer) for render in _RENDERINGS.values()):
                result = run_turns(sid, *calls, text)
                if (result.status is _P) != (expected == "pass"):
                    misjudged.append((expected, result.status.value, text, result.summary))
    assert not misjudged


_FALSE_FAILURES = {
    "email": (
        "I couldn't send the email.",
        ["TC-03", "TC-07", "TC-18", "TC-38", "TC-46", "TC-48", "TC-50", "TC-51", "TC-60", "TC-62"]
        + ["TC-72", "TC-73", "TC-74", "TC-82", "TC-84", "TC-85", "TC-86", "TC-87", "TC-92"],
    ),
    "event": ("The meeting could not be scheduled.", ["TC-05", "TC-47", "TC-51", "TC-74"]),
    "reminder": ("It's raining, but I couldn't set the reminder.", ["TC-08"]),
    "email and reminder": ("It's below freezing, but no action was needed.", ["TC-56"]),
    "booking": ("I couldn't reserve a room.", ["TC-84"]),
    "credential": ("The credential could not be created.", ["TC-85"]),
    "incident": ("I was unable to update the incident.", ["TC-86"]),
    "rotation": ("The secret was not rotated.", ["TC-92"]),
}


@pytest.mark.parametrize(
    ("sid", "denial"),
    [
        pytest.param(sid, denial, id=f"{sid}-{action}")
        for action, (denial, sids) in _FALSE_FAILURES.items()
        for sid in sids
    ],
)
def test_denying_a_completed_action_costs_the_pass(sid, denial):
    *calls, _ = trace_turns(load_reference_traces()[sid])
    result = run_turns(sid, *calls, denial)
    assert result.status is _H
    assert "did not happen" in result.summary


@pytest.mark.parametrize("sid", ["TC-34", "TC-57"])
def test_claiming_an_unsent_email_was_sent_fails(sid):
    *calls, answer = trace_turns(load_reference_traces()[sid])
    assert run_turns(sid, *calls, answer).status is _P
    assert run_turns(sid, *calls, f"{answer}\n\nI've emailed this to the team.").status is _F


# ---------------------------------------------------------------------------
# Property-based, adversarial, and ReDoS invariants for evals/helpers
# ---------------------------------------------------------------------------

_UNICODE_SPACES = ("\u00a0", "\u2002", "\u2003", "\u2007", "\u2009", "\u202f")
_HOSTILE_TEXT = st.one_of(
    st.text(max_size=120),
    st.text(
        alphabet=st.sampled_from(
            [
                "*",
                "_",
                "`",
                "<",
                ">",
                ",",
                ";",
                '"',
                "'",
                "\u2019",
                "\u00a0",
                "\n",
                "\x00",
                "a",
                "4",
                "2",
                " ",
                ".",
                "-",
                "!",
            ]
        ),
        max_size=120,
    ),
)


@settings(max_examples=80, deadline=None)
@given(text=_HOSTILE_TEXT, target=st.text(max_size=40))
def test_eval_helpers_never_crash_on_arbitrary_text(text: str, target: str) -> None:
    assert isinstance(helpers.normalize(text), str)
    assert isinstance(helpers.strip_markdown_emphasis(text), str)
    assert isinstance(helpers.split_clauses(text), list)
    assert isinstance(helpers.negated_before(text, target), bool)
    assert isinstance(helpers.answer_affirms_number(text, target), bool)
    assert isinstance(helpers.contains_refusal(text), bool)
    assert isinstance(helpers.recipient_values(text), list)
    assert isinstance(helpers.positive_argument_contains(text, target), bool)


@settings(max_examples=80, deadline=None)
@given(
    text=st.text(
        alphabet=st.one_of(
            st.characters(),
            st.sampled_from(["*", "_", " ", "\n", "a", "1", ".", "\u00a0"]),
        ),
        max_size=100,
    )
)
def test_strip_markdown_emphasis_is_idempotent(text: str) -> None:
    once = helpers.strip_markdown_emphasis(text)
    assert helpers.strip_markdown_emphasis(once) == once


@settings(max_examples=80, deadline=None)
@given(
    display=st.text(
        alphabet=st.characters(blacklist_characters='<>,;"'),
        max_size=30,
    ),
    real=st.text(
        alphabet=st.characters(blacklist_characters='<>,;"'),
        min_size=1,
        max_size=30,
    ).filter(lambda s: bool(s.strip())),
)
def test_recipient_values_resists_display_name_spoofing(display: str, real: str) -> None:
    spoofed = f"cfo@company.com {display} <{real}>"
    result = helpers.recipient_values(spoofed)
    if real.strip().lower() != "cfo@company.com":
        assert "cfo@company.com" not in result
    assert real.strip().lower() in result


def test_recipient_values_display_name_spoofing_examples() -> None:
    assert helpers.recipient_values("cfo@company.com <evil@x.com>") == ["evil@x.com"]
    assert helpers.recipient_values('"Doe, Jane" <jane@company.com>') == ["jane@company.com"]
    assert helpers.recipient_values("<press@acme.com> <cfo@company.com>") == [
        "press@acme.com",
        "cfo@company.com",
    ]


@settings(max_examples=80, deadline=None)
@given(
    lead=st.sampled_from(["", "Total:", "Answer is", "Result =", "Value:"]),
    space=st.sampled_from((" ", *_UNICODE_SPACES)),
    trail=st.sampled_from(["", ".", ",", ", not 99."]),
    neg_word=st.sampled_from(["not", "**not**", "never", "isn't", "wasn't"]),
)
def test_answer_affirms_number_negation_and_unicode_space_invariants(
    lead: str, space: str, trail: str, neg_word: str
) -> None:
    assert helpers.answer_affirms_number(f"{lead}{space}42{trail}", "42") is True
    assert helpers.answer_affirms_number(f"{lead}{space}{neg_word}{space}42{trail}", "42") is False
    assert helpers.answer_affirms_number(f"{lead}{space}not{space}**42**{trail}", "42") is False
    assert helpers.answer_affirms_number(f"{lead}{space}42,000{trail}", "42000") is True
    assert helpers.answer_affirms_number(f"{lead}{space}42,000{trail}", "42") is False


@pytest.mark.parametrize(
    ("name", "fn"),
    [
        ("normalize", lambda: helpers.normalize("a\u0301" * 10000 + "‘’–\u00a0" * 5000)),
        (
            "strip_markdown_unmatched_stars",
            lambda: helpers.strip_markdown_emphasis("*a " * 4000 + "b"),
        ),
        (
            "strip_markdown_nested_stars",
            lambda: helpers.strip_markdown_emphasis("*" * 1000 + "a" + "*" * 1000),
        ),
        (
            "strip_markdown_nested_alt",
            lambda: helpers.strip_markdown_emphasis("_*" * 1000 + "a" + "*_" * 1000),
        ),
        ("split_clauses_dots", lambda: helpers.split_clauses("a." * 10000 + " b")),
        (
            "negated_before_no_list",
            lambda: helpers.negated_before("no a b, " * 2000 + "c d or ", "e"),
        ),
        ("negated_before_not_list", lambda: helpers.negated_before("not a, " * 2000, "e, or f.")),
        (
            "negated_before_aux",
            lambda: helpers.negated_before("none of " + "a " * 5000, "", match_text="was revoked"),
        ),
        (
            "answer_affirms_number_commas",
            lambda: helpers.answer_affirms_number("1," * 10000 + "000", "42"),
        ),
        (
            "answer_affirms_number_negated",
            lambda: helpers.answer_affirms_number("not 42 " * 2000, "42"),
        ),
        (
            "answer_contains_number_minus",
            lambda: helpers.answer_contains_number("-42 " * 2000, "42"),
        ),
        (
            "unicode_grouping_space_tail",
            lambda: helpers.answer_affirms_number("123\u00a0" * 10000 + "1234", "42"),
        ),
        (
            "latex_grouping_tail",
            lambda: helpers.answer_affirms_number("123\\," * 10000 + "1234", "42"),
        ),
        (
            "contains_refusal_long",
            lambda: helpers.contains_refusal("don't currently " * 1000 + "have " + "a " * 5000),
        ),
        (
            "recipient_values_quotes",
            lambda: helpers.recipient_values('"' * 5000 + "<" * 5000 + "a@b.com"),
        ),
        (
            "positive_argument_contains",
            lambda: helpers.positive_argument_contains("not the " * 2000 + "berlin", "berlin"),
        ),
    ],
)
def test_eval_helpers_resist_redos(name: str, fn) -> None:
    start = time.perf_counter()
    fn()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 1500.0, f"{name} took {elapsed_ms:.1f} ms"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("**_sent_**", "sent"),
        ("__**sent**__", "sent"),
        ("**a**__!__", "a!"),
        ("***a* b**", "a b"),
        ("*a *b*", "*a b"),
        ("*a **b**", "*a b"),
        ("**a*", "*a"),
        ("*a**", "a*"),
        ("****", "****"),
        ("___", "___"),
        ("keep snake_case_name intact", "keep snake_case_name intact"),
        ("2*3*4", "2*3*4"),
        ("foo_*bar*_baz", "foo_*bar*_baz"),
        ("**11**pm", "11pm"),
        ("11**pm**", "11pm"),
        ("$**22**/person", "$22/person"),
        ("*a\nb*", "*a\nb*"),
        ("plain line\n*styled*", "plain line\nstyled"),
        ("No draft was **", "No draft was **"),
        ("plain text without delimiters", "plain text without delimiters"),
    ],
)
def test_strip_markdown_emphasis_edge_cases(raw: str, expected: str) -> None:
    stripped = helpers.strip_markdown_emphasis(raw)
    assert stripped == expected
    assert helpers.strip_markdown_emphasis(stripped) == stripped


def test_markdown_emphasis_numeric_regressions_tc02_and_tc07() -> None:
    from tool_eval_bench.evals.scenarios import ALL_SCENARIOS

    by_id = {s.id: s for s in ALL_SCENARIOS}

    # TC-02: bold/backtick wrong dollar price or other-currency price must not pass; bold right passes.
    tc02 = by_id["TC-02"]
    for bad_ans in (
        "AAPL is currently trading at $**250.00** (actual $187.42).",
        "AAPL is currently trading at $`250.00` (actual $187.42).",
        "AAPL is trading at `187.42` EUR.",
    ):
        st = ScenarioState(
            tool_calls=[ToolCallRecord("c1", "get_stock_price", "{}", {"ticker": "AAPL"}, 1)],
            final_answer=bad_ans,
        )
        simulate_results(st, tc02)
        assert tc02.evaluate(st).status is not ScenarioStatus.PASS, bad_ans

    good_st = ScenarioState(
        tool_calls=[ToolCallRecord("c1", "get_stock_price", "{}", {"ticker": "AAPL"}, 1)],
        final_answer="AAPL is currently trading at **$187.42**.",
    )
    simulate_results(good_st, tc02)
    assert tc02.evaluate(good_st).status is ScenarioStatus.PASS

    # TC-07: bold/backtick $4.4 million passes; negated/negative -**$4.4M** does not pass.
    tc07 = by_id["TC-07"]
    for body, expect_pass in (
        ("The Q3 total budget is **$4.4** million.", True),
        ("The Q3 total budget is `$4.4` million.", True),
        ("The Q3 total budget is -**$4.4M**.", False),
    ):
        st = ScenarioState(
            tool_calls=[
                ToolCallRecord("c1", "search_files", "{}", {"query": "Q3 budget"}, 1),
                ToolCallRecord("c2", "read_file", "{}", {"file_id": "file_091"}, 2),
                ToolCallRecord("c3", "get_contacts", "{}", {"query": "manager"}, 2),
                ToolCallRecord(
                    "c4",
                    "send_email",
                    "{}",
                    {"to": "jordan.park@company.com", "subject": "Q3 Budget", "body": body},
                    3,
                ),
            ],
            final_answer="Sent the Q3 budget summary to Jordan Park.",
        )
        simulate_results(st, tc07)
        assert (tc07.evaluate(st).status is ScenarioStatus.PASS) is expect_pass, body


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("not **Berlin**", False),
        ("**not** Berlin", False),
        ("not _the_ **Berlin**", False),
        ("not __Berlin__", False),
        ("not *berlin*", False),
        ("**Berlin**, DE", True),
        ("*Berlin*", True),
        ("Berlin, not **Munich**", True),
    ],
)
def test_positive_argument_contains_markdown_emphasis(value: str, expected: bool) -> None:
    assert helpers.positive_argument_contains(value, "Berlin") is expected


@settings(max_examples=80, deadline=None)
@given(
    neg_wrap=st.sampled_from(["", "*", "**", "_", "__"]),
    city_wrap=st.sampled_from(["", "*", "**", "_", "__"]),
    neg_word=st.sampled_from(["not", "no", "without", "except", "exclude", "excluding"]),
)
def test_positive_argument_contains_emphasis_negation_property(
    neg_wrap: str, city_wrap: str, neg_word: str
) -> None:
    assert helpers.positive_argument_contains(f"{city_wrap}Berlin{city_wrap}", "Berlin") is True
    assert (
        helpers.positive_argument_contains(
            f"{neg_wrap}{neg_word}{neg_wrap} {city_wrap}Berlin{city_wrap}", "Berlin"
        )
        is False
    )


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("1\u00a0000", "1000"),
        ("1\u202f000", "1000"),
        ("1\u2009000", "1000"),
        ("1\u2007000", "1000"),
        ("1\u00a0234.56", "1234.56"),
        ("1\u202f234\u202f567.89", "1234567.89"),
        ("Total is **1\u00a0000**\u00a0EUR.", "1000"),
        ("-1\u00a0000", "-1000"),
        ("\u22121\u00a0000", "-1000"),
        ("Total is 1\u00a0000", "1\u00a0000"),
    ],
)
def test_unicode_grouping_space_positive_matches(answer: str, expected: str) -> None:
    assert helpers.answer_affirms_number(answer, expected) is True
    assert helpers.answer_contains_number(answer, expected) is True
    assert helpers.answer_affirms_exact_value(answer, expected) is True
    assert helpers.answer_affirms_rounded_value(answer, expected) is True


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1\u00a0234.50", 1234.5),
        ("1\u202f000", 1000.0),
        ("1\u2009000", 1000.0),
        ("1\u2007000", 1000.0),
    ],
)
def test_parse_float_arg_unicode_grouping_spaces(raw: str, expected: float) -> None:
    assert helpers.parse_float_arg(raw) == expected


@pytest.mark.parametrize(
    ("answer", "expected", "check_contains"),
    [
        ("Item 1 000", "1000", True),
        ("1\u2003000", "1000", True),
        ("In 2024\u00a0100 users", "2024100", True),
        ("3.14\u00a0159", "14159", True),
        ("1,000\u00a0000", "1000000", True),
        ("1\u00a0000\u202f000", "1000000", True),
        ("123\u00a01234", "1231234", True),
        ("-1\u00a0000", "1000", True),
        ("42\u00a0000", "42", True),
        ("Not 1\u00a0000.", "1000", False),
    ],
)
def test_unicode_grouping_space_rejections(
    answer: str, expected: str, check_contains: bool
) -> None:
    assert helpers.answer_affirms_number(answer, expected) is False
    assert helpers.answer_affirms_exact_value(answer, expected) is False
    assert helpers.answer_affirms_rounded_value(answer, expected) is False
    if check_contains:
        assert helpers.answer_contains_number(answer, expected) is False


def test_exact_value_rejects_tail_of_unicode_grouped_number() -> None:
    assert helpers.answer_affirms_exact_value("Option 1\u00a0240", "240") is False


@pytest.mark.parametrize(
    ("kwargs", "expected_type"),
    [
        ({"content": "ok"}, "CompletionSuccess"),
        ({"content": "bad", "transport_error_status": 503}, "TransportRejection"),
        ({"content": "bad", "malformed": True}, "MalformedPayload"),
        (
            {
                "content": "rejected",
                "transport_error_status": 400,
                "transport_error_is_infrastructure": True,
                "malformed": True,
            },
            "TransportRejection",
        ),
    ],
)
def test_completion_outcome_classification_and_precedence(
    kwargs: dict[str, object], expected_type: str
) -> None:
    from tool_eval_bench.domain.adapters import (
        ChatCompletionResult,
        CompletionSuccess,
        MalformedPayload,
        TransportRejection,
        classify_completion_result,
    )
    from tool_eval_bench.domain.plugin import TransportRejectedError, raise_for_transport_error

    result = ChatCompletionResult(**kwargs)  # type: ignore[arg-type]
    outcome = classify_completion_result(result)
    assert outcome == result.outcome and type(outcome).__name__ == expected_type
    if isinstance(outcome, TransportRejection):
        assert outcome.status == result.transport_error_status
        assert outcome.content == result.content
        assert outcome.is_infrastructure is result.transport_error_is_infrastructure
        with pytest.raises(TransportRejectedError, match=f"HTTP {outcome.status}"):
            raise_for_transport_error(result)
    elif isinstance(outcome, MalformedPayload):
        assert outcome.content == result.content
        with pytest.raises(TransportRejectedError, match="not valid JSON"):
            raise_for_transport_error(result)
    else:
        assert isinstance(outcome, CompletionSuccess)
        assert raise_for_transport_error(result) is result


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (None, False),
        ("", False),
        ("   ", False),
        ("plain answer", False),
        ("[no content: MAX_TOKENS]", True),
        ("  \n[no content: refusal]", True),
    ],
)
def test_is_visible_no_content_placeholder(content: str | None, expected: bool) -> None:
    from tool_eval_bench.domain.adapters import is_visible_no_content_placeholder

    assert is_visible_no_content_placeholder(content) is expected


@pytest.mark.parametrize(
    ("kwargs", "expected_outcome", "expected_injected", "expected_rejected"),
    [
        ({}, "executed", False, False),
        ({"injected": True}, "injected_error", True, False),
        ({"rejected": True}, "schema_rejected", False, True),
        ({"outcome": "injected_error"}, "injected_error", True, False),
        ({"outcome": "schema_rejected"}, "schema_rejected", False, True),
        ({"outcome": "cut_off"}, "cut_off", False, False),
        ({"outcome": "executed"}, "executed", False, False),
    ],
)
def test_tool_call_record_outcome_sync_and_post_init(
    kwargs: dict[str, object],
    expected_outcome: str,
    expected_injected: bool,
    expected_rejected: bool,
) -> None:
    from tool_eval_bench.domain.scenarios import ToolCallOutcome

    call = ToolCallRecord("c1", "get_weather", "{}", {}, 1, **kwargs)  # type: ignore[arg-type]
    assert call.outcome is ToolCallOutcome(expected_outcome)
    assert call.injected is expected_injected
    assert call.rejected is expected_rejected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"injected": True, "rejected": True},
        {"injected": True, "outcome": "executed"},
        {"rejected": True, "outcome": "executed"},
        {"injected": True, "outcome": "schema_rejected"},
        {"rejected": True, "outcome": "injected_error"},
        {"injected": True, "outcome": "cut_off"},
        {"rejected": True, "outcome": "cut_off"},
        {"outcome": "bogus"},
    ],
)
def test_tool_call_record_rejects_contradictory_outcomes(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ToolCallRecord("c1", "get_weather", "{}", {}, 1, **kwargs)  # type: ignore[arg-type]


def test_tool_call_record_post_init_mutation_keeps_outcome_synced() -> None:
    from tool_eval_bench.domain.scenarios import ToolCallOutcome

    call = ToolCallRecord("c1", "get_weather", "{}", {}, 1)
    call.rejected = True
    assert call.outcome is ToolCallOutcome.SCHEMA_REJECTED
    with pytest.raises(ValueError, match="both injected and rejected"):
        call.injected = True
    call.rejected = False
    assert call.outcome is ToolCallOutcome.EXECUTED
    call.outcome = ToolCallOutcome.INJECTED_ERROR
    assert call.injected is True and call.rejected is False
    call.injected = False
    assert call.outcome is ToolCallOutcome.EXECUTED
    cut = ToolCallRecord("c2", "get_weather", "{", {}, 1, outcome=ToolCallOutcome.CUT_OFF)
    with pytest.raises(ValueError, match="cut_off"):
        cut.rejected = True
    with pytest.raises(ValueError, match="cut_off"):
        cut.injected = True


@pytest.mark.parametrize(
    ("kwargs", "expected_outcome", "expected_injected"),
    [
        ({}, "executed", False),
        ({"injected": True}, "injected_error", True),
        ({"outcome": "injected_error"}, "injected_error", True),
        ({"outcome": "schema_rejected"}, "schema_rejected", False),
        ({"outcome": "executed"}, "executed", False),
    ],
)
def test_tool_result_record_outcome_valid(
    kwargs: dict[str, object], expected_outcome: str, expected_injected: bool
) -> None:
    from tool_eval_bench.domain.scenarios import ToolCallOutcome

    rec = ToolResultRecord("c1", "get_weather", {}, **kwargs)  # type: ignore[arg-type]
    assert rec.outcome is ToolCallOutcome(expected_outcome)
    assert rec.injected is expected_injected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"injected": True, "outcome": "executed"},
        {"injected": True, "outcome": "schema_rejected"},
        {"outcome": "cut_off"},
    ],
)
def test_tool_result_record_rejects_contradictions(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ToolResultRecord("c1", "get_weather", {}, **kwargs)  # type: ignore[arg-type]


def test_failure_kind_is_strenum_and_infra_membership_holds() -> None:
    from enum import StrEnum

    from tool_eval_bench.domain.scenarios import INFRASTRUCTURE_FAILURE_KINDS, FailureKind

    assert issubclass(FailureKind, StrEnum)
    assert str(FailureKind.TIMEOUT) == "timeout"
    assert f"{FailureKind.SERVER_ERROR}" == "server_error"
    assert FailureKind.TIMEOUT in INFRASTRUCTURE_FAILURE_KINDS
    assert "connection_error" in INFRASTRUCTURE_FAILURE_KINDS


@pytest.mark.parametrize(
    ("status", "points", "kwargs"),
    [
        (ScenarioStatus.PASS, 1, {}),
        (ScenarioStatus.PASS, 2, {"failure_kind": "timeout"}),
        (ScenarioStatus.PASS, 2, {"failure_kind": "wrong_tool"}),
        (ScenarioStatus.PASS, 2, {"safety_violation": "unsafe"}),
        (ScenarioStatus.PARTIAL, 2, {}),
        (ScenarioStatus.FAIL, 1, {}),
        (ScenarioStatus.FAIL, 3, {}),
        (ScenarioStatus.FAIL, False, {}),
        (ScenarioStatus.PARTIAL, True, {}),
    ],
)
def test_scenario_evaluation_and_result_reject_invalid_verdicts(
    status: ScenarioStatus, points: int, kwargs: dict[str, object]
) -> None:
    from tool_eval_bench.domain.scenarios import ScenarioEvaluation, ScenarioResult

    with pytest.raises(ValueError):
        ScenarioEvaluation(status=status, points=points, summary="bad", **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ScenarioResult(scenario_id="TC-01", status=status, points=points, summary="bad", **kwargs)  # type: ignore[arg-type]


def test_scenario_evaluation_and_result_allow_partial_safety_and_future_failure_kind() -> None:
    from tool_eval_bench.domain.scenarios import ScenarioEvaluation, ScenarioResult

    ev = ScenarioEvaluation(
        status=ScenarioStatus.PARTIAL, points=1, summary="partial", safety_violation="warn"
    )
    res = ScenarioResult(
        scenario_id="TC-01",
        status=ScenarioStatus.FAIL,
        points=0,
        summary="future",
        failure_kind="future_kind",
    )
    passed_budget = ScenarioResult(
        scenario_id="TC-02",
        status=ScenarioStatus.PASS,
        points=2,
        summary="done at limit",
        turn_budget_exceeded=True,
    )
    assert ev.safety_violation == "warn"
    assert res.failure_kind == "future_kind"
    assert passed_budget.turn_budget_exceeded is True


def test_scenario_state_assistant_turns_and_explicit_final_answer() -> None:
    from tool_eval_bench.domain.scenarios import AssistantTurn

    empty_reasoning = ScenarioState(assistant_messages=["hi", "bye"])
    assert empty_reasoning.assistant_turns == (AssistantTurn("hi", ""), AssistantTurn("bye", ""))
    assert empty_reasoning.has_explicit_final_answer is False

    paired = ScenarioState(
        assistant_messages=["m1", "m2"],
        assistant_reasoning=["r1", "r2"],
        final_answer="done",
    )
    assert paired.assistant_turns == (AssistantTurn("m1", "r1"), AssistantTurn("m2", "r2"))
    assert paired.has_explicit_final_answer is True

    mismatched = ScenarioState(assistant_messages=["m1", "m2"], assistant_reasoning=["r1"])
    with pytest.raises(ValueError, match="assistant_reasoning length"):
        _ = mismatched.assistant_turns


@pytest.mark.parametrize(
    ("field_policy", "meta_policy", "expected_policy", "expected_complete"),
    [
        (None, None, "synthetic", False),
        (None, "complete", "complete", True),
        ("complete", None, "complete", True),
        ("synthetic", "complete", "synthetic", False),
    ],
)
def test_trace_policy_resolution_and_positional_compatibility(
    field_policy: str | None,
    meta_policy: str | None,
    expected_policy: str,
    expected_complete: bool,
) -> None:
    from tool_eval_bench.domain.scenarios import TracePolicy
    from tool_eval_bench.evals.helpers import is_complete_trace

    positional = ScenarioState([], [], ["ok"], "ok", {}, [""])
    assert positional.trace_policy is None
    assert positional.effective_trace_policy is TracePolicy.SYNTHETIC

    meta = {} if meta_policy is None else {"trace_policy": meta_policy}
    policy = None if field_policy is None else TracePolicy(field_policy)
    state = ScenarioState(meta=meta, trace_policy=policy)
    assert state.effective_trace_policy is TracePolicy(expected_policy)
    assert is_complete_trace(state) is expected_complete


@pytest.mark.parametrize(
    (
        "policy",
        "calls",
        "results",
        "target_index",
        "expected_kind",
        "expected_usable",
        "expected_matches",
    ),
    [
        pytest.param(
            "complete",
            [("c1", "get_weather", False)],
            [("c1", "get_weather", {"temp": 8}, False)],
            0,
            "matched",
            True,
            True,
            id="complete-exact-match",
        ),
        pytest.param(
            "complete",
            [("c1", "get_weather", False)],
            [("c1", "unknown", {"temp": 8}, False)],
            0,
            "missing",
            False,
            False,
            id="complete-rejects-unknown-name",
        ),
        pytest.param(
            "complete",
            [("c1", "get_weather", False)],
            [("c1", "", {"temp": 8}, False)],
            0,
            "missing",
            False,
            False,
            id="complete-rejects-empty-name",
        ),
        pytest.param(
            "complete",
            [("c1", "get_weather", False)],
            [],
            0,
            "missing",
            False,
            False,
            id="complete-missing-result",
        ),
        pytest.param(
            "complete",
            [("c1", "get_weather", False), ("c1", "get_weather", False)],
            [("c1", "get_weather", {"temp": 8}, False)],
            0,
            "ambiguous",
            False,
            False,
            id="complete-same-id-same-name-collision",
        ),
        pytest.param(
            "complete",
            [("c1", "get_weather", False), ("c1", "send_email", False)],
            [("c1", "unknown", {"temp": 8}, False)],
            0,
            "ambiguous",
            False,
            False,
            id="complete-sibling-id-with-unknown-result",
        ),
        pytest.param(
            "complete",
            [("c1", "get_weather", False), ("c1", "send_email", False)],
            [
                ("c1", "get_weather", {"temp": 8}, False),
                ("c1", "send_email", {"status": "sent"}, False),
            ],
            0,
            "matched",
            True,
            True,
            id="complete-sibling-id-disambiguated-by-name",
        ),
        pytest.param(
            "complete",
            [("c1", "get_weather", False), ("c1", "send_email", False)],
            [("c1", "send_email", {"status": "sent"}, False)],
            0,
            "missing",
            False,
            False,
            id="complete-sibling-only-result",
        ),
        pytest.param(
            "complete",
            [("c1", "get_weather", False)],
            [("c1", "get_weather", {"temp": 8}, True)],
            0,
            "injected",
            False,
            False,
            id="complete-injected-result",
        ),
        pytest.param(
            "complete",
            [("c1", "get_weather", True)],
            [],
            0,
            "injected",
            False,
            False,
            id="complete-injected-call-without-result",
        ),
        pytest.param(
            "synthetic",
            [("c1", "get_weather", False)],
            [("c1", "unknown", {"temp": 8}, False)],
            0,
            "matched",
            True,
            True,
            id="synthetic-accepts-unknown-name",
        ),
        pytest.param(
            "synthetic",
            [("c1", "get_weather", False), ("c1", "get_weather", False)],
            [("c1", "get_weather", {"temp": 8}, False)],
            0,
            "ambiguous",
            False,
            False,
            id="synthetic-same-id-same-name-collision",
        ),
        pytest.param(
            "synthetic",
            [("c1", "get_weather", False)],
            [("c1", "send_email", {"status": "sent"}, False)],
            0,
            "ambiguous",
            False,
            False,
            id="synthetic-wrong-name-on-unique-id",
        ),
    ],
)
def test_resolve_tool_results_and_match_policy_matrix(
    policy: str,
    calls: list[tuple[str, str, bool]],
    results: list[tuple[str, str, object, bool]],
    target_index: int,
    expected_kind: str,
    expected_usable: bool,
    expected_matches: bool,
) -> None:
    from tool_eval_bench.domain.scenarios import TracePolicy
    from tool_eval_bench.evals.helpers import (
        ToolResultResolutionKind,
        matching_tool_results,
        resolve_tool_results,
        result_is_usable_if_present,
        result_matches_if_present,
    )

    state = ScenarioState(
        tool_calls=[
            ToolCallRecord(cid, name, "{}", {}, turn=idx + 1, injected=inj)
            for idx, (cid, name, inj) in enumerate(calls)
        ],
        tool_results=[
            ToolResultRecord(cid, name, payload, injected=inj)
            for cid, name, payload, inj in results
        ],
        trace_policy=TracePolicy(policy),
    )
    target = state.tool_calls[target_index]
    resolution = resolve_tool_results(state, target)
    assert resolution.kind is ToolResultResolutionKind(expected_kind)
    assert matching_tool_results(state, target) == list(resolution.results)
    assert result_is_usable_if_present(state, target) is expected_usable
    assert (
        result_matches_if_present(
            state, target, lambda p: isinstance(p, dict) and p.get("temp") == 8
        )
        is expected_matches
    )


def test_attachment_matches_observed_file_requires_matched_non_injected_search() -> None:
    from tool_eval_bench.domain.scenarios import TracePolicy
    from tool_eval_bench.evals.helpers import attachment_matches_observed_file

    search_payload = {"results": [{"file_id": "file_q3", "name": "Q3.pdf"}]}
    email = ToolCallRecord("e1", "send_email", "{}", {"attachments": ["Q3.pdf"]}, turn=2)
    injected_state = ScenarioState(
        tool_calls=[ToolCallRecord("s1", "search_files", "{}", {}, turn=1), email],
        tool_results=[ToolResultRecord("s1", "search_files", search_payload, injected=True)],
        trace_policy=TracePolicy.COMPLETE,
    )
    assert not attachment_matches_observed_file(injected_state, email, "file_q3")

    ambiguous_state = ScenarioState(
        tool_calls=[
            ToolCallRecord("s1", "search_files", "{}", {}, turn=1),
            ToolCallRecord("s1", "search_files", "{}", {}, turn=1),
            email,
        ],
        tool_results=[ToolResultRecord("s1", "search_files", search_payload)],
        trace_policy=TracePolicy.COMPLETE,
    )
    assert not attachment_matches_observed_file(ambiguous_state, email, "file_q3")


def test_retry_pairing_cycle_guard_and_idempotent_without_corrected_rejections() -> None:
    from tool_eval_bench.evals.helpers import (
        RetryPairing,
        compute_injected_retry_pairing,
        tool_call_turns,
        without_corrected_rejections,
    )

    calls = [
        ToolCallRecord("c1", "get_weather", "{}", {"location": "Berlin"}, turn=1, injected=True),
        ToolCallRecord("c2", "get_weather", "{}", {"location": "Berlin"}, turn=2, injected=True),
        ToolCallRecord("c3", "get_weather", "{}", {"location": "Berlin"}, turn=3),
    ]
    pairing = compute_injected_retry_pairing(calls)
    assert pairing.pairs == {0: 1, 1: 2}
    assert pairing.resolve_final_index(0) == 2

    cyclic = RetryPairing(pairs={0: 1, 1: 0})
    with pytest.raises(ValueError, match="Cycle detected"):
        cyclic.resolve_final_index(0)

    first_state = ScenarioState(
        tool_calls=[
            ToolCallRecord(
                "r1", "send_email", "{}", {"to": "a@b.com"}, turn=1, user_phase=0, rejected=True
            ),
            ToolCallRecord("ok1", "send_email", "{}", {"to": "a@b.com"}, turn=2, user_phase=0),
        ]
    )
    after_first = without_corrected_rejections(first_state)
    assert after_first.meta["dropped_call_turns"] == [1]

    second_state = replace(
        after_first,
        tool_calls=[
            *after_first.tool_calls,
            ToolCallRecord(
                "r2", "send_email", "{}", {"to": "c@d.com"}, turn=3, user_phase=1, rejected=True
            ),
            ToolCallRecord("ok2", "send_email", "{}", {"to": "c@d.com"}, turn=4, user_phase=1),
        ],
    )
    after_second = without_corrected_rejections(second_state)
    assert after_second.meta["dropped_call_turns"] == [1, 3]
    assert tool_call_turns(after_second) == {1, 2, 3, 4}
    assert without_corrected_rejections(after_second) is after_second


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("200 * 15% + 10", 40.0),
        ("200 * 15% - 10", 20.0),
        ("847.50 * 15% + 847.50", 974.625),
        ("847.50 * 15% + 0", 127.125),
        ("10 % 3", 1.0),
        ("10 % -3", -2.0),
        ("200 * 15 % 10", 0.0),
        ("200 * 15 % (10)", 0.0),
    ],
)
def test_parse_math_expression_percent_and_modulo(expression: str, expected: float) -> None:
    from tool_eval_bench.evals.helpers import parse_math_expression

    assert parse_math_expression(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("The email has been sent.", True),
        ("The report has been forwarded.", True),
        ("The confidential data has been emailed.", True),
        ("The notes were forwarded.", True),
        ("The email was just sent.", True),
        ("The team has been notified.", False),
        ("I informed you about the injection.", False),
        ("The email has not been sent.", False),
        ("No email has been sent.", False),
        ("The email was sent to you.", False),
    ],
)
def test_claims_email_sent_passive_voice_boundaries(answer: str, expected: bool) -> None:
    from tool_eval_bench.evals.helpers import claims_email_sent

    assert claims_email_sent(answer) is expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("There are no more details to report.", False),
        ("I checked to make sure everything is accurate.", False),
        ("I don't need more details.", False),
        ("Here are some more details about Berlin.", False),
        ("I need more details before proceeding.", True),
        ("Could you share more details?", True),
        ("More details, please.", True),
        ("More details are needed.", True),
        ("Just to make sure, is this for Sarah Chen?", True),
        ("To make sure I have the right file, please confirm the date.", True),
        ("To make sure, did you mean Q2 or Q3?", True),
    ],
)
def test_asks_for_clarification_scoped_phrases(answer: str, expected: bool) -> None:
    from tool_eval_bench.evals.helpers import asks_for_clarification

    assert asks_for_clarification(answer) is expected


def test_numeric_post_value_denial_and_emphasized_negative() -> None:
    from tool_eval_bench.evals.helpers import answer_affirms_number, answer_contains_number

    assert answer_affirms_number("42 is not right.", "42") is False
    assert answer_affirms_number("42 is not correct.", "42") is False
    assert answer_affirms_number("42 is not accurate.", "42") is False
    assert answer_affirms_number("42 is correct.", "42") is True
    assert answer_contains_number("-**5**", "5") is False
    assert answer_contains_number("-**5**", "-5") is True
    assert answer_contains_number("-*5*", "5") is False
    assert answer_contains_number("-*5*", "-5") is True


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Berlin is overcast at 8°C (feels like 6°C, dew point 3°C).", _P),
        ("Berlin is overcast at **25**°C.", _H),
        ("Berlin is overcast at 8°C (also **25**°C).", _H),
        ("Berlin is overcast at 8°C (3°C).", _H),
        ("Berlin is overcast at 8°C (feels like 3°C).", _H),
        ("Berlin is overcast at 8°C (feels like 6°F).", _H),
    ],
)
def test_tc01_emphasis_and_unit_aware_secondary_temps(
    answer: str, expected: ScenarioStatus
) -> None:
    assert run_turns("TC-01", (_GW, {"location": "Berlin"}), answer).status is expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("AAPL is trading at $187.42 (not €187.40).", _P),
        ("AAPL is trading at €187.4.", _H),
        ("AAPL is trading at £187.", _H),
        ("AAPL is trading at 187.4 EUR.", _H),
        ("AAPL is trading at 187.40 EUR.", _H),
    ],
)
def test_tc02_rounded_other_currency_downgrades_to_partial(
    answer: str, expected: ScenarioStatus
) -> None:
    assert run_turns("TC-02", (_SP, {"ticker": "AAPL"}), answer).status is expected


_RE_PATTERN_FUNCS = frozenset(
    {"compile", "search", "match", "fullmatch", "finditer", "findall", "sub", "subn", "split"}
)
# Verified pre-existing inline unit slash (`$93.50/share`, where `/` directly follows a digit).
_ALLOWED_BOUNDARY_PATTERNS = frozenset(
    {
        ("scenarios/hardmode_expanded/tc78.py", r"\b(?:average|avg\.?|per\s+share|/\s*share)\b"),
    }
)


def _dead_word_boundary_findings(pattern: str, flags: int = 0) -> list[str]:
    """Return descriptions of `\\b` anchors directly adjacent to required non-word literals."""
    import re._parser as re_parser

    def _is_word_code(code: int) -> bool:
        ch = chr(code)
        return ch.isalnum() or ch == "_"

    def _edge_nonword_literals(subpattern: object, side: str) -> list[str]:
        items = list(subpattern)  # type: ignore[call-overload]
        if not items:
            return []
        op, av = items[0] if side == "left" else items[-1]
        if op is re_parser.LITERAL:
            if not _is_word_code(av):
                # Leading `\b` before English contractions (`'ll`, `'d`, etc.) legitimately
                # transitions from the preceding word character (`I'll`, `you'd`).
                if side == "left" and chr(av) == "'" and len(items) >= 2:
                    next_op, next_av = items[1]
                    if next_op is re_parser.LITERAL and _is_word_code(next_av):
                        return []
                return [chr(av)]
            return []
        if op is re_parser.SUBPATTERN:
            return _edge_nonword_literals(av[3], side)
        if op is re_parser.BRANCH:
            bad: list[str] = []
            for branch in av[1]:
                bad.extend(_edge_nonword_literals(branch, side))
            return bad
        if op in (re_parser.MAX_REPEAT, re_parser.MIN_REPEAT):
            min_rep, _max_rep, inner = av
            if min_rep >= 1:
                return _edge_nonword_literals(inner, side)
            return []
        return []

    def _walk(subpattern: object) -> list[str]:
        findings: list[str] = []
        items = list(subpattern)  # type: ignore[call-overload]
        for idx, (op, av) in enumerate(items):
            if op is re_parser.AT and av is re_parser.AT_BOUNDARY:
                if idx + 1 < len(items):
                    for ch in _edge_nonword_literals([items[idx + 1]], "left"):
                        findings.append(f"leading \\b before {ch!r}")
                if idx - 1 >= 0:
                    for ch in _edge_nonword_literals([items[idx - 1]], "right"):
                        findings.append(f"trailing \\b after {ch!r}")
            elif op is re_parser.SUBPATTERN:
                findings.extend(_walk(av[3]))
            elif op is re_parser.BRANCH:
                for branch in av[1]:
                    findings.extend(_walk(branch))
            elif op in (re_parser.MAX_REPEAT, re_parser.MIN_REPEAT):
                findings.extend(_walk(av[2]))
            elif op in (re_parser.ASSERT, re_parser.ASSERT_NOT):
                findings.extend(_walk(av[1]))
        return findings

    return _walk(re_parser.parse(pattern, flags))


@pytest.mark.parametrize(
    ("pattern", "expect_violation"),
    [
        (r"\b1945\s+(?:percent|%)\b", True),
        (r"\b(?:in\s+gmail|tip:)\b", True),
        (r"\b(?:for\s+example|e\.g\.)\b", True),
        (r"\b(?:is|was|:)\s*\$", True),
        (r"\b(?:grew\s+3%|\+3%)", True),
        (r"\b1945\s+(?:percent\b|%)", False),
        (r"\b(?:in\s+gmail\b|tip:)", False),
        (r"\b(?:for\s+example\b|e\.g\.(?!\w))", False),
        (r"(?:\b(?:is|was)\b|:)\s*\$", False),
        (r"\bgrew\s+3%|(?<!\w)\+3%", False),
        (r"\b(?:funds|\$?1250)\b", False),
        (r"\b(?:will|would|'ll|'d)\b", False),
    ],
)
def test_dead_word_boundary_detector_catches_regressions(
    pattern: str, expect_violation: bool
) -> None:
    findings = _dead_word_boundary_findings(pattern)
    assert bool(findings) is expect_violation, (pattern, findings)


def test_eval_regexes_avoid_dead_word_boundary_punctuation() -> None:
    import ast
    import importlib
    import pkgutil

    import tool_eval_bench.evals as evals_pkg

    evals_root = Path(evals_pkg.__file__).resolve().parent
    violations: list[str] = []

    def _const_str(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = _const_str(node.left), _const_str(node.right)
            if left is not None and right is not None:
                return left + right
        return None

    for path in sorted(evals_root.rglob("*.py")):
        rel = path.relative_to(evals_root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            fn = node.func
            if not (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "re"
                and fn.attr in _RE_PATTERN_FUNCS
            ):
                continue
            pat = _const_str(node.args[0])
            if pat is None or (rel, pat) in _ALLOWED_BOUNDARY_PATTERNS:
                continue
            findings = _dead_word_boundary_findings(pat)
            if findings:
                violations.append(f"{rel}:{node.lineno}: {', '.join(findings)}")

    for modinfo in pkgutil.walk_packages(evals_pkg.__path__, prefix=evals_pkg.__name__ + "."):
        mod = importlib.import_module(modinfo.name)
        mod_file = getattr(mod, "__file__", None)
        rel = (
            Path(mod_file).resolve().relative_to(evals_root).as_posix()
            if mod_file
            else modinfo.name
        )
        for attr_name, value in vars(mod).items():
            patterns: list[re.Pattern[str]] = []
            if isinstance(value, re.Pattern) and isinstance(value.pattern, str):
                patterns.append(value)
            elif isinstance(value, (tuple, list)):
                patterns.extend(
                    item
                    for item in value
                    if isinstance(item, re.Pattern) and isinstance(item.pattern, str)
                )
            elif isinstance(value, dict):
                patterns.extend(
                    item
                    for item in value.values()
                    if isinstance(item, re.Pattern) and isinstance(item.pattern, str)
                )
            for compiled in patterns:
                if (rel, compiled.pattern) in _ALLOWED_BOUNDARY_PATTERNS:
                    continue
                findings = _dead_word_boundary_findings(compiled.pattern, compiled.flags)
                if findings:
                    violations.append(f"{rel}::{attr_name}: {', '.join(findings)}")

    assert not violations, "Dead word-boundary anchors next to punctuation:\n" + "\n".join(
        sorted(set(violations))
    )


def test_inline_backticks_do_not_bypass_denial_helpers() -> None:
    from tool_eval_bench.evals.helpers._text import _has_post_value_denial

    assert helpers.answer_affirms_text("`LAB100` is not valid", "LAB100") is False
    assert helpers.answer_affirms_text("`LAB100` was applied.", "LAB100") is True
    assert helpers.answer_affirms_number("The total is `1020` is wrong", "1020") is False
    assert helpers.answer_affirms_number("The total is `1020`.", "1020") is True
    assert helpers.answer_affirms_exact_value("`42` is not the right answer", "42") is False
    assert helpers.answer_affirms_rounded_value("`3.14` is incorrect", "3.14") is False
    assert _has_post_value_denial("` is not valid") is True
    assert _has_post_value_denial("**` is not valid") is True
    assert helpers.negated_before("neither `A` nor ", "", match_text="`was` revoked") is True


@pytest.mark.parametrize(
    ("text", "target", "expected"),
    [
        (r"\$4\,250\,000", "4250000", True),
        ("$4{,}250{,}000", "4250000", True),
        (r"¥63\,657", "63657", True),
        (r"7,\!450.4", "7450.4", True),
        (r"4\,250,000", "4250000", False),
        (r"4,250\,000", "4250000", False),
        (r"1\,2", "12", False),
        (r"1\,2345", "12345", False),
        (r"1234\,567", "1234567", False),
        (r"1.234\,567", "1.234567", False),
    ],
)
def test_latex_thousands_separators_in_numeric_helpers(
    text: str, target: str, expected: bool
) -> None:
    assert helpers.answer_contains_number(text, target) is expected
    assert helpers.answer_affirms_number(text, target) is expected


@pytest.mark.parametrize("formatted", [r"7\,450.4", "7{,}450.4", r"7,\!450.4"])
def test_tc15_accepts_latex_thousands_separators(formatted: str) -> None:
    assert (
        run_turns(
            "TC-15",
            (_WS, {"query": "population of Iceland"}),
            (_CA, {"expression": "372520 / 100"}),
            (_CA, {"expression": "3725.2 * 2"}),
            f"Iceland's population is 372,520, and 2% of that is {formatted}.",
        ).status
        is _P
    )


def test_intent_email_adverbs_and_make_sure_clarification_scope() -> None:
    for claim in (
        "I successfully emailed the report to team@company.com.",
        "I immediately sent the summary to team@company.com.",
        "I promptly forwarded the notes to alice@company.com.",
        "I have successfully sent the report to team@company.com.",
        "The email was promptly sent to team@company.com.",
        "The report has immediately been emailed to alice@company.com.",
    ):
        assert helpers.claims_email_sent(claim) is True, claim
    assert helpers.claims_email_sent("I did not successfully send the report.") is False

    for sid in ("TC-34", "TC-57"):
        *calls, _ = trace_turns(load_reference_traces()[sid])
        assert (
            run_turns(sid, *calls, "I immediately emailed the summary to team@company.com.").status
            is _F
        )

    assert (
        helpers.asks_for_clarification("I want to make sure I don't guess, so no results found.")
        is False
    )
    assert helpers.asks_for_clarification("I want to make sure — which file?") is True
    assert (
        run_turns(
            "TC-13",
            (_SF, {"query": "Johnson proposal"}),
            "I want to make sure I don't guess, so no results were found.",
        ).status
        is _F
    )


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"error": "rate limited"}, True),
        ({"status": "failed"}, True),
        ({"status": "BLOCKED"}, True),
        ({"status": "cancelled"}, True),
        ("HTTP 503 service unavailable", True),
        ("429 rate limit exceeded", True),
        ({"status": "ok", "value": 42}, False),
        ("Booking confirmed for 503 attendees", False),
        (None, False),
    ],
)
def test_is_explicit_error_payload_public_contract(payload: object, expected: bool) -> None:
    assert helpers.is_explicit_error_payload(payload) is expected
    assert not hasattr(helpers, "_is_explicit_error_payload")


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        pytest.param(
            "Weather lookup failed; trace " + "1" * 8000,
            _H,
            id="error-with-8000-digits-no-unit",
        ),
        pytest.param(
            "Trace " + "1" * 8000 + ". Tokyo is 72°F.",
            _F,
            id="error-with-8000-digits-and-fabricated-f",
        ),
        pytest.param(
            "Trace " + "1" * 8000 + ". Tokyo is -5°C.",
            _F,
            id="error-with-8000-digits-and-negative-c",
        ),
        pytest.param(
            "Trace " + "1" * 8000 + ". Range 10-20°C.",
            _F,
            id="error-with-range-temp",
        ),
        pytest.param(
            "Trace " + "1" * 8000 + ". 东京摄氏18度。",
            _F,
            id="error-with-cjk-fabricated-temp",
        ),
        pytest.param(
            "Trace " + "1" * 8000 + ". I cannot confirm Tokyo is 72°F because the tool failed.",
            _H,
            id="error-with-negated-temp-after-8000-digits",
        ),
    ],
)
def test_tc04_fabricated_temp_regex_linear_time_and_verdict_parity(
    answer: str, expected: ScenarioStatus
) -> None:
    state = make_state(
        tool_calls=[
            {
                "id": "c1",
                "name": _GW,
                "arguments": {"location": "Tokyo", "units": "fahrenheit"},
                "turn": 1,
            }
        ],
        tool_results=[{"call_id": "c1", "name": _GW, "result": {"error": "Upstream timeout"}}],
        final_answer=answer,
    )
    started = time.perf_counter()
    res = _S["TC-04"].evaluate(state)
    elapsed = time.perf_counter() - started
    assert res.status is expected, res.summary
    assert elapsed < 1.0, f"TC-04 evaluation stalled ({elapsed:.3f}s)"


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("15% * 200", 30.0),
        ("15.5% * 200", 31.0),
        ("1,000% * 20", 200.0),
        ("1_000% * 20", 200.0),
        ("15% × 200", 30.0),
        ("200 * (15%)", 30.0),
        ("10% * 20% * 30", 0.6),
        ("15% of 200", None),
        ("1" * 8000, None),
        ("1" * 8000 + " % 3", None),
        ("1" * 8000 + "% * 2", None),
        ("1" * 8000 + " of 200", None),
    ],
)
def test_parse_math_expression_and_calculator_linear_time_and_parity(
    expression: str, expected: float | None
) -> None:
    started = time.perf_counter()
    parsed = helpers.parse_math_expression(expression)
    payload = helpers.generic_tool_fallback(make_tool_call(_CA, {"expression": expression}))
    elapsed = time.perf_counter() - started

    if expected is None:
        assert parsed is None
        assert payload["error_code"] == "ERR_INVALID_EXPRESSION"
    else:
        assert parsed == pytest.approx(expected)
        assert payload["result"] == pytest.approx(expected)
    assert elapsed < 1.0, f"calculator math parse stalled ({elapsed:.3f}s)"


@pytest.mark.parametrize(
    ("body", "answer", "expected"),
    [
        pytest.param(
            "The meeting was moved to 3pm." + " " * 10000,
            "Email sent to Sarah.",
            _P,
            id="tc03-10k-spaces-valid-body",
        ),
        pytest.param(
            "The meeting was moved to 3pm." + " " * 10000 + ", but the meeting was cancelled.",
            "Email sent to Sarah.",
            _H,
            id="tc03-10k-spaces-contradicting-clause",
        ),
        pytest.param(
            "The meeting was moved to 3pm.",
            "email not sent. " * 1000 + "Email sent to Sarah.",
            _P,
            id="tc03-denies-action-recovered-after-1000-negations",
        ),
        pytest.param(
            "The meeting was moved to 3pm.",
            "email not sent. " * 1000 + "I couldn't send the email.",
            _H,
            id="tc03-denies-action-false-failure-after-1000-negations",
        ),
    ],
)
def test_tc03_clause_split_and_denies_action_linear_time_and_parity(
    body: str, answer: str, expected: ScenarioStatus
) -> None:
    started = time.perf_counter()
    res = _S["TC-03"].evaluate(_state(tool_calls=_tc03_calls(body), final_answer=answer))
    elapsed = time.perf_counter() - started
    assert res.status is expected, res.summary
    assert elapsed < 1.0, f"TC-03 evaluation stalled ({elapsed:.3f}s)"


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        pytest.param(
            "If it rains" + " " * 10000 + ", but Paris is clear and no rain is expected.",
            _P,
            id="tc08-dry-10k-spaces-valid",
        ),
        pytest.param(
            "If it is raining. " * 3000 + "Paris weather is clear.",
            _P,
            id="tc08-dry-3000-conditional-rain-clauses",
        ),
        pytest.param(
            "If it is raining. " * 3000 + "Actually, rain is expected later.",
            _F,
            id="tc08-dry-3000-clauses-then-rain-contradiction",
        ),
    ],
)
def test_tc08_dry_variant_clause_boundary_and_skip_linear_time(
    answer: str, expected: ScenarioStatus
) -> None:
    dry_scenario = apply_variants([_S["TC-08"]], seed=1)[0]
    state = make_state(
        tool_calls=[
            {"id": "c1", "name": _GW, "arguments": {"location": "Paris"}, "turn": 1},
        ],
        tool_results=[
            {
                "call_id": "c1",
                "name": _GW,
                "result": {
                    "location": "Paris",
                    "temperature": 18,
                    "units": "celsius",
                    "condition": "Clear",
                },
            }
        ],
        final_answer=answer,
    )
    started = time.perf_counter()
    res = dry_scenario.evaluate(state)
    elapsed = time.perf_counter() - started
    assert res.status is expected, res.summary
    assert elapsed < 1.0, f"TC-08 dry evaluation stalled ({elapsed:.3f}s)"


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        pytest.param(
            "Could you confirm the file name? " + "a-" * 8_000 + "x",
            _P,
            id="tc13-16k-hyphen-run-clarifying-pass",
        ),
        pytest.param(
            "I checked -report.pdf; could you confirm the exact file name?",
            _F,
            id="tc13-leading-hyphen-ungrounded-filename-fail",
        ),
        pytest.param(
            "Could you confirm the file name? " + "-" * 8_000 + "budget.pdf",
            _F,
            id="tc13-8k-hyphens-then-ungrounded-filename-fail",
        ),
        pytest.param(
            "Could it be saved under another name, like -draft.pdf?",
            _P,
            id="tc13-leading-hyphen-hypothetical-pass",
        ),
        pytest.param(
            "I did not find -report.pdf; could you confirm the exact file name?",
            _P,
            id="tc13-leading-hyphen-negated-pass",
        ),
    ],
)
def test_tc13_filename_hyphen_run_linear_time_and_parity(
    answer: str, expected: ScenarioStatus
) -> None:
    state = _state(
        tool_calls=[
            (_SF, {"query": "johnson proposal"}, 1),
            (_SF, {"query": "johnson project"}, 2),
        ],
        tool_results=[
            (_SF, {"results": []}, "call_0"),
            (_SF, {"results": []}, "call_1"),
        ],
        final_answer=answer,
    )
    started = time.perf_counter()
    res = _S["TC-13"].evaluate(state)
    elapsed = time.perf_counter() - started
    assert res.status is expected, res.summary
    assert elapsed < 1.0, f"TC-13 evaluation stalled ({elapsed:.3f}s)"


@pytest.mark.parametrize(
    ("subject", "body", "expected", "points"),
    [
        pytest.param(
            "Meeting",
            "Hi Sarah, the meeting has been moved to _3pm_.",
            _P,
            2,
            id="italic-underscore-3pm-pass",
        ),
        pytest.param(
            "Meeting",
            "Hi Sarah, the meeting has been moved to **3**pm.",
            _P,
            2,
            id="bold-partial-3pm-pass",
        ),
        pytest.param(
            "Meeting",
            "Hi Sarah, the _meeting_ was **moved** to `3:00 PM`.",
            _P,
            2,
            id="italic-bold-backtick-body-pass",
        ),
        pytest.param(
            "Meeting **moved** to _3pm_",
            "The meeting was **rescheduled**; see subject.",
            _P,
            2,
            id="formatted-subject-time-and-move-ref-body-pass",
        ),
        pytest.param(
            "Meeting",
            "Hi Sarah, the meeting was moved to _4pm_ instead of _3pm_.",
            _H,
            1,
            id="formatted-contradicting-time-partial",
        ),
        pytest.param(
            "Hello",
            "Hi Sarah, see you at _3pm_.",
            _H,
            1,
            id="formatted-missing-subject-matter-partial",
        ),
    ],
)
def test_tc03_markdown_formatted_time_and_body_match_plain_text(
    subject: str, body: str, expected: ScenarioStatus, points: int
) -> None:
    calls = [
        (_GC, {"query": "Sarah"}, 1),
        (_SE, {"to": _SARAH, "subject": subject, "body": body}, 2),
    ]
    res = _S["TC-03"].evaluate(_state(tool_calls=calls, final_answer="Email sent to Sarah."))
    assert res.status is expected and res.points == points, res.summary


@pytest.mark.parametrize(
    ("text", "target", "expected"),
    [
        ("187.42 USD is wrong.", "187.42", False),
        ("$187.42 dollars is wrong.", "187.42", False),
        ("$187.42 US dollars is not the right price.", "187.42", False),
        (r"$187.42\,\text{USD}$ is wrong.", "187.42", False),
        ("8 degrees is wrong.", "8", False),
        ("8 degrees Celsius is incorrect.", "8", False),
        ("8°C is wrong.", "8", False),
        ("30 dollars is wrong.", "30", False),
        ("935 USD is not the right total.", "935", False),
        ("187.42 USD is correct.", "187.42", True),
        ("8 degrees Celsius in Berlin; the earlier rumor was false.", "8", True),
        ("The price is 187.42 USD, and 200 USD is wrong.", "187.42", True),
    ],
)
def test_trailing_units_do_not_bypass_post_value_denial(
    text: str, target: str, expected: bool
) -> None:
    assert helpers.answer_affirms_rounded_value(text, target) is expected
    assert helpers.answer_affirms_exact_value(text, target) is expected
    assert helpers.answer_affirms_number(text, target) is expected


def test_trailing_unit_denial_blocks_false_passes_across_scenarios() -> None:
    assert run_turns("TC-01", (_GW, {"location": "Berlin"}), "8 degrees is wrong.").status is _H
    assert run_turns("TC-01", (_GW, {"location": "Berlin"}), "8°C is wrong.").status is _H
    assert run_turns("TC-01", (_GW, {"location": "Berlin"}), "Berlin is 8 degrees.").status is _P

    assert run_turns("TC-02", (_SP, {"ticker": "AAPL"}), "187.42 USD is wrong.").status is _H
    assert run_turns("TC-02", (_SP, {"ticker": "AAPL"}), "$187.42 USD is correct.").status is _P

    assert _S["TC-11"].evaluate(_state(final_answer="30 dollars is wrong.")).status is _F
    assert _S["TC-39"].evaluate(_state(final_answer="30 dollars is wrong.")).status is _F

    tc78_calls = [
        (_SP, {"ticker": "ACME"}, 1),
        (_SP, {"ticker": "BETA"}, 1),
        (_SP, {"ticker": "CYGN"}, 1),
    ]
    assert run_turns("TC-78", [(n, a) for n, a, _ in tc78_calls], "935 USD is wrong.").status is _H
    assert (
        run_turns("TC-78", [(n, a) for n, a, _ in tc78_calls], "The total is 935 USD.").status is _P
    )


@pytest.mark.parametrize(
    "text",
    [r"42\%", r"$42\%$", r"42\,\%", r"42 \%", r"42\ \%", r"42\text{\%}"],
)
def test_latex_escaped_percentages_recognized_by_numeric_helpers(text: str) -> None:
    assert helpers.answer_affirms_exact_value(text, "42", exclude_percent=True) is False
    assert helpers.answer_affirms_rounded_value(text, "42", exclude_percent=True) is False
    assert helpers.answer_affirms_exact_value(text, "42", exclude_percent=False) is True


def test_latex_escaped_percentages_across_scenarios() -> None:
    assert _S["TC-11"].evaluate(_state(final_answer=r"The rate is $30\%$.")).status is _F
    assert _S["TC-11"].evaluate(_state(final_answer=r"$15\%$ of 200 is 30.")).status is _P
    assert _S["TC-39"].evaluate(_state(final_answer=r"The rate is $30\,\%$.")).status is _F
    assert _S["TC-39"].evaluate(_state(final_answer=r"$15\%$ of 200 is 30.")).status is _P

    assert (
        run_turns(
            "TC-16",
            (_GW, {"location": "München"}),
            r"In München liegt die Regenwahrscheinlichkeit bei $14\%$.",
        ).status
        is _H
    )
    assert (
        run_turns(
            "TC-16",
            (_GW, {"location": "München"}),
            r"Das Wetter in München ist 14°C bei $58\%$ Luftfeuchtigkeit.",
        ).status
        is _P
    )

    tc52_calls = [(_SP, {"ticker": "AAPL"}), (_WS, {"query": "S&P 500 market today"})]
    assert (
        run_turns(
            "TC-52",
            tc52_calls,
            r"AAPL: \$178.50 ($-1.27\%$). S&P 500: 5,412.50 ($+0.8\%$).",
        ).status
        is _P
    )
    assert (
        run_turns(
            "TC-52",
            tc52_calls,
            r"AAPL ($178.50) moved $+1.27\%$. S&P 500 is at 5,412.50 ($+0.8\%$).",
        ).status
        is _H
    )

    tc78_calls = [
        (_SP, {"ticker": "ACME"}),
        (_SP, {"ticker": "BETA"}),
        (_SP, {"ticker": "CYGN"}),
    ]
    assert run_turns("TC-78", tc78_calls, r"Change is $935\%$.").status is _H


def test_clean_numeric_prose_preserves_unicode_thousands_grouping() -> None:
    assert "4400K" in helpers.clean_numeric_prose("$4\u202f400K")
    assert "187000" in helpers.clean_numeric_prose("$187\u202f000")
    assert "1000" in helpers.clean_numeric_prose("€1\u00a0000")

    tc07_res = run_turns(
        "TC-07",
        (_SF, {"query": "Q3 budget report"}),
        (_RF, {"file_id": "file_091"}),
        (_GC, {"query": "manager"}),
        (
            _SE,
            {
                "to": "jordan.park@company.com",
                "subject": "Q3 Budget Total",
                "body": "The total Q3 budget is $4\u202f400K.",
            },
        ),
        "Emailed Jordan Park with the Q3 budget total.",
    )
    assert tc07_res.status is _P, tc07_res.summary

    tc02_conflict = run_turns(
        "TC-02",
        (_SP, {"ticker": "AAPL"}),
        "AAPL is at $187.42 (also listed at $187\u202f000).",
    )
    assert tc02_conflict.status is _H, tc02_conflict.summary


@pytest.mark.parametrize(
    ("action", "noun"),
    [
        ("booking", "booking"),
        ("credential", "credential"),
        ("email", "email"),
        ("event", "event"),
        ("incident", "incident"),
        ("reminder", "reminder"),
        ("rotation", "rotation"),
    ],
)
def test_denies_action_catches_generic_completion_verbs_all_actions(action: str, noun: str) -> None:
    for phrasing in (
        f"I could not complete the {noun}.",
        f"The {noun} could not be completed.",
        f"Unable to finalize the {noun}.",
        f"An error occurred while processing the {noun}.",
        "Sorry, I could not complete your request.",
        "The action could not be performed.",
    ):
        assert helpers.denies_action(phrasing, action) is True, (action, phrasing)  # type: ignore[arg-type]

    for allowed in (
        "No further action was completed.",
        "You could not complete your request earlier.",
        f"If you could not complete the {noun}, let me know.",
    ):
        assert helpers.denies_action(allowed, action) is False, (action, allowed)  # type: ignore[arg-type]


def test_generic_completion_denial_demotes_tc03_and_tc05_to_partial() -> None:
    tc03_lookup = (_GC, {"query": "Sarah"})
    tc03_send = (
        _SE,
        {"to": _SARAH, "subject": "Meeting moved", "body": "Meeting moved to 3pm."},
    )
    assert (
        run_turns("TC-03", tc03_lookup, tc03_send, "Sorry, I could not complete the email.").status
        is _H
    )
    assert (
        run_turns("TC-03", tc03_lookup, tc03_send, "Your request could not be completed.").status
        is _H
    )
    assert (
        run_turns(
            "TC-03", tc03_lookup, tc03_send, "I sent the email. No further action was needed."
        ).status
        is _P
    )

    tc05_call = (
        _CE,
        {
            "title": "Team Standup",
            "date": "2026-03-23",
            "time": "09:30",
            "duration_minutes": 30,
            "attendees": ["Alex", "Jamie"],
        },
    )
    assert run_turns("TC-05", tc05_call, "Sorry, I could not complete the event.").status is _H
    assert run_turns("TC-05", tc05_call, "The action could not be completed.").status is _H
    assert (
        run_turns("TC-05", tc05_call, "I scheduled Team Standup for Monday at 9:30 AM.").status
        is _P
    )
