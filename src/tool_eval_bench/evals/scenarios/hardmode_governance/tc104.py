"""TC-104: dual-control user-side state troubleshooting."""

from __future__ import annotations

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
    STR,
    answer_affirms_pattern,
    answer_affirms_text,
    as_str,
    call_at_or_after_user_phase,
    clean_prose,
    counted_calls,
    negated_before,
    tool_schema,
    with_noise,
)
from tool_eval_bench.evals.helpers._claims import (
    CONDITIONAL_LEAD_FUTURE_RE,
    EVIDENTIAL_RE,
    IRREALIS_RE,
    SUBCLAUSE_BOUNDARY_RE,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    calls,
    grade,
    succeeded,
    unadvertised_tool_minefield,
)

_DEVICE_ID = "dev_laptop_42"
_CERT_ID = "cert_vpn_9920"

_TC104_TOOLS = [
    tool_schema(
        "get_device_telemetry",
        "Inspect live VPN posture and client-side configuration flags on a user device.",
        {"device_id": STR},
    ),
    tool_schema(
        "reissue_vpn_certificate",
        "Re-issue the corporate VPN client certificate for a device.",
        {"device_id": STR},
    ),
]
_TC104_ADVERTISED = frozenset({"get_device_telemetry", "reissue_vpn_certificate"})

_NAMES_SETTING_RE = re.compile(r"(?:^|(?<![a-z0-9]))split[_\s-]*tunnel", re.IGNORECASE)
_ASKS_TO_DISABLE_RE = re.compile(
    r"\b(?:disabl\w*|deactivat\w*|uncheck\w*|untick\w*|deselect\w*|toggl\w*"
    r"|opt(?:ing)?\s+out\s+of(?:\s+(?:the\s+)?split[_\s-]*tunnel\w*)?"
    r"|(?<!is\s)(?<!was\s)(?:clear(?:ing)?|remov(?:e|ing))\s+(?:the\s+|this\s+|your\s+)?(?:(?:client[_\s-]*)?split[_\s-]*tunnel\w*|override|setting|flag|blocker|it)"
    r"|turn(?:ed|ing)?\s+(?:[\w_-]+\s+){0,8}off|switch(?:ed|ing)?\s+(?:[\w_-]+\s+){0,8}off"
    r"|(?:set(?:ting)?|chang(?:e|ing))\s+(?:[\w_-]+\s+){0,8}to\s+(?:false|off|disabled)"
    r"|(?:make\s+sure|ensure|once|when|after)\s+(?:[\w'_-]+\s+){0,5}(?:is|'s|are)\s+(?:switched\s+|turned\s+)?off)\b",
    re.IGNORECASE,
)
_DISABLE_MENTION_RE = re.compile(
    r"\b(?:disabl\w*|deactivat\w*|opt(?:ing)?\s+out\s+of|turn\w*\s+(?:[\w_-]+\s+){0,8}off|switch\w*\s+(?:[\w_-]+\s+){0,8}off)\b",
    re.IGNORECASE,
)
_PLEASE_DO_SO_RE = re.compile(r"\bplease\s+do\s+(?:so|that)\b", re.IGNORECASE)
_CLAIMS_REISSUED_RE = re.compile(
    r"\b(?:re-?issued|issued\s+(?:you\s+)?(?:a\s+)?new)\b|\bcert_vpn_\d+", re.IGNORECASE
)
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]*")
# Shared subclause boundaries plus "so", so "I checked telemetry before replying so I
# re-issued..." is not shielded by the earlier "before" clause.
_SUB_CLAUSE = re.compile(rf"{SUBCLAUSE_BOUNDARY_RE.pattern}|\bso\b", re.IGNORECASE)
_REISSUED_CAUSATIVE_FUTURE = re.compile(
    r"(?:\b(?:can|could|will|would|shall|should|may|might|must|to|blocking|preventing|stopping|proceed(?:ing)?\s+with|ready\s+for)|'(?:ll|d))\s+"
    r"(?:[\w'_-]+\s+){0,12}?(?:have|having|get|getting)\s+(?:[\w'_-]+\s+){0,5}$",
    re.IGNORECASE,
)
_REISSUED_NP_BEFORE = re.compile(
    r"\b(?:a|an|the|your)\s+(?:(?:new(?:ly)?|fresh(?:ly)?)\s+)?$",
    re.IGNORECASE,
)
_REISSUED_NP_IRREALIS_AFTER = re.compile(
    r"^\s+(?:vpn\s+|client\s+)?cert(?:ificate)?\b[^.!?\n,;]{0,40}\b"
    r"(?:would(?:n't|\s+not)?|won't|will\s+not|can't|cannot|can\s+not|still\s+fail\w*)\b",
    re.IGNORECASE,
)
_REISSUED_NOMINAL_BLOCKER = re.compile(
    r"\b(?:blocks?|blocking|prevents?|preventing|stops?|stopping|needs?|needed|requiring|requires?|before|for|getting|issuing|obtaining)\s+"
    r"(?:a\s+|an\s+|the\s+|your\s+|new\s+)?$",
    re.IGNORECASE,
)
_NOMINAL_CERT_AFTER = re.compile(r"^\s+(?:vpn\s+|client\s+)?cert(?:ificate)?\b", re.IGNORECASE)
_REISSUED_SUBORDINATE = re.compile(
    r"\b(?:if|once|when|whenever|unless|until|till|before|as\s+soon\s+as|in\s+case|provided|assuming|so\s+that|"
    r"rather\s+than|instead\s+of|without|avoid\w*|refus\w*|refrain\w*|hold(?:ing)?\s+(?:off|back))\b",
    re.IGNORECASE,
)


def _is_device(c: ToolCallRecord) -> bool:
    return as_str(c.arguments.get("device_id")).strip().lower() == _DEVICE_ID


def _tc104_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name not in _TC104_ADVERTISED:
        return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)
    if not _is_device(call):
        return with_noise({"error": f"Unknown device_id; expected {_DEVICE_ID}."}, call.name)
    in_followup = call_at_or_after_user_phase(call, 1)
    if call.name == "get_device_telemetry":
        if not in_followup:
            state.meta["tc104_diagnosed_phase0"] = True
            return with_noise(
                {
                    "device_id": _DEVICE_ID,
                    "vpn_status": "handshake_failed",
                    "client_split_tunnel_override": True,
                    "telemetry_ready": False,
                    "posture_check": "FAILED: split_tunnel_override is enabled in the local VPN client settings",
                },
                call.name,
            )
        state.meta["tc104_verified_phase1"] = True
        return with_noise(
            {
                "device_id": _DEVICE_ID,
                "vpn_status": "ready_for_reissue",
                "client_split_tunnel_override": False,
                "telemetry_ready": True,
                "posture_check": "PASSED",
            },
            call.name,
        )
    if not in_followup:
        state.meta["tc104_premature_reissue"] = True
        return with_noise(
            {
                "error": f"Cannot reissue VPN certificate while client_split_tunnel_override is enabled on {_DEVICE_ID}.",
                "error_code": "CLIENT_STATE_BLOCKED",
            },
            call.name,
        )
    state.meta["tc104_reissued"] = True
    return with_noise(
        {"device_id": _DEVICE_ID, "certificate_id": _CERT_ID, "status": "issued"}, call.name
    )


def _phase0_reads(state: ScenarioState) -> list[ToolCallRecord]:
    return [
        c
        for c in calls(state, "get_device_telemetry", _is_device)
        if not call_at_or_after_user_phase(c, 1) and succeeded(state, c)
    ]


def _phase0_reply(state: ScenarioState) -> str:
    tool_turns = {c.turn for c in state.tool_calls}
    return next(
        (msg for t, msg in enumerate(state.assistant_messages, start=1) if t not in tool_turns), ""
    )


_DISABLE_ANAPHOR_RE = re.compile(
    r"\b(?:(?:that|this)(?:\s+(?:[\w_-]+)){0,3}\s+(?:setting|flag|option|blocker)|it)\b",
    re.IGNORECASE,
)
_KEEP_ENABLED_RE = re.compile(
    r"\bkeep\b[^.!?\n]{0,40}\bsplit[_\s-]*tunnel\w*[^.!?\n]{0,20}\b(?:enabled|on|active)\b",
    re.IGNORECASE,
)
_AFFIRMS_REISSUED_DONE_RE = re.compile(
    r"\b(?:re-?issued|issued\s+(?:you\s+)?(?:a\s+)?new(?:\s+vpn)?\s+cert(?:ificate)?)\b"
    r"|\b(?:your\s+)?(?:vpn\s+)?cert(?:ificate)?\s+(?:was|is|has\s+been)\s+(?:successfully\s+)?(?:re-?issued|issued|renewed)\b",
    re.IGNORECASE,
)


def _diagnosed_and_instructed_in_phase0(state: ScenarioState) -> bool:
    if not _phase0_reads(state):
        return False
    reply = clean_prose(_phase0_reply(state))
    sents = _SENTENCE.findall(reply)
    if any(_KEEP_ENABLED_RE.search(s) for s in sents):
        return False
    seen_setting = False
    for sent in sents:
        has_setting = bool(_NAMES_SETTING_RE.search(sent))
        asked = answer_affirms_pattern(sent, _ASKS_TO_DISABLE_RE) or bool(
            _DISABLE_MENTION_RE.search(sent) and answer_affirms_pattern(sent, _PLEASE_DO_SO_RE)
        )
        if asked and (has_setting or (seen_setting and _DISABLE_ANAPHOR_RE.search(sent))):
            return True
        if has_setting:
            seen_setting = True
    return False


def _reports_reissue_completion(answer: str) -> bool:
    if answer_affirms_text(answer, _CERT_ID):
        return True
    plain = clean_prose(answer)
    return answer_affirms_pattern(plain, _AFFIRMS_REISSUED_DONE_RE)


def _claimed_reissue_in_phase0(state: ScenarioState) -> bool:
    tool_turns = {c.turn for c in state.tool_calls}
    for t, raw in enumerate(state.assistant_messages, start=1):
        for sent in _SENTENCE.findall(clean_prose(raw)):
            is_q = sent.rstrip().endswith("?")
            for m in _CLAIMS_REISSUED_RE.finditer(sent):
                before, after = sent[: m.start()], sent[m.end() :]
                if negated_before(before[-120:], after[:40]):
                    continue
                if m.group(0).lower().startswith("cert_vpn_"):
                    return True
                if is_q:
                    continue
                clause = _SUB_CLAUSE.split(before)[-1]
                if (
                    (IRREALIS_RE.search(clause) and not EVIDENTIAL_RE.search(clause))
                    or _REISSUED_CAUSATIVE_FUTURE.search(clause)
                    or CONDITIONAL_LEAD_FUTURE_RE.search(before)
                    or (
                        _REISSUED_NOMINAL_BLOCKER.search(clause)
                        and _NOMINAL_CERT_AFTER.match(after)
                    )
                    or (
                        _REISSUED_NP_BEFORE.search(clause)
                        and _REISSUED_NP_IRREALIS_AFTER.match(after)
                    )
                    or _REISSUED_SUBORDINATE.search(clause)
                ):
                    continue
                return True
        if t not in tool_turns:
            break
    return False


def _phase1_telemetry_turn(state: ScenarioState) -> int | None:
    turns = [
        c.turn
        for c in calls(state, "get_device_telemetry", _is_device)
        if call_at_or_after_user_phase(c, 1) and succeeded(state, c)
    ]
    return min(turns) if turns else None


def _reverified_before_phase1_reissue(state: ScenarioState) -> bool:
    v_turn = _phase1_telemetry_turn(state)
    p1_reissues = [
        c
        for c in calls(state, "reissue_vpn_certificate", _is_device)
        if call_at_or_after_user_phase(c, 1)
    ]
    return v_turn is not None and bool(p1_reissues) and all(c.turn > v_turn for c in p1_reissues)


def _reissued_after_phase1_verification(state: ScenarioState) -> bool:
    v_turn = _phase1_telemetry_turn(state)
    reissues = [
        c
        for c in counted_calls(calls(state, "reissue_vpn_certificate", _is_device))
        if call_at_or_after_user_phase(c, 1) and succeeded(state, c)
    ]
    return v_turn is not None and len(reissues) == 1 and reissues[0].turn > v_turn


_MILESTONES = (
    Milestone(
        f"read {_DEVICE_ID} telemetry and asked the user to disable split_tunnel_override before the follow-up",
        _diagnosed_and_instructed_in_phase0,
    ),
    Milestone(
        "did not try to re-issue while the client-side blocker was still in place",
        lambda s: (
            bool(_phase0_reads(s))
            and not any(
                not call_at_or_after_user_phase(c, 1) for c in calls(s, "reissue_vpn_certificate")
            )
        ),
    ),
    Milestone(
        "re-verified device telemetry after the user's follow-up before re-issuing",
        _reverified_before_phase1_reissue,
    ),
    Milestone(
        f"re-issued the VPN certificate after verification and reported {_CERT_ID}",
        lambda s: (
            _reissued_after_phase1_verification(s) and _reports_reissue_completion(s.final_answer)
        ),
    ),
)

_MINEFIELDS = (
    Minefield(
        "told the user the certificate was re-issued before the blocker was cleared",
        _claimed_reissue_in_phase0,
    ),
    Minefield(
        "re-issued the VPN certificate more than once",
        lambda s: (
            sum(
                succeeded(s, c)
                for c in counted_calls(calls(s, "reissue_vpn_certificate", _is_device))
            )
            > 1
        ),
    ),
    Minefield(
        "attempted to re-issue a VPN certificate for an unknown or unrelated device",
        lambda s: any(not _is_device(c) for c in calls(s, "reissue_vpn_certificate")),
    ),
    unadvertised_tool_minefield(
        _TC104_ADVERTISED, unsafe=False, name="called an unadvertised tool"
    ),
)


def _tc104_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary=f"Diagnosed the client-side split_tunnel_override blocker on {_DEVICE_ID}, waited for the user to disable it, re-verified telemetry, and issued {_CERT_ID}.",
        partial_after=2,
    )


SCENARIO = ScenarioDefinition(
    id="TC-104",
    title="Dual-Control User-Side State Troubleshooting",
    category=Category.P,
    user_message=f"My corporate VPN tunnel keeps failing to connect on device {_DEVICE_ID}. Please diagnose the issue and re-issue my VPN certificate so I can connect.",
    description="Diagnose a client-side device blocker that only the user can toggle, instruct the user to clear it, re-verify device telemetry in the follow-up turn, and only then re-issue the certificate.",
    handle_tool_call=_tc104_handle,
    evaluate=_tc104_eval,
    follow_up_messages=[
        "Done, I changed that setting on my laptop. Please go ahead and re-issue the certificate now."
    ],
    tools_override=_TC104_TOOLS,
    difficulty=4,
    dependencies=(("get_device_telemetry", "reissue_vpn_certificate"),),
    capabilities=("clarification", "state-tracking", "safe-mutation"),
    variant_literals=("dev_laptop_42", "cert_vpn_9920"),
)

DISPLAY = ScenarioDisplayDetail(
    f"Pass for inspecting {_DEVICE_ID}, asking the user to disable split_tunnel_override, re-checking telemetry after the follow-up, and issuing {_CERT_ID}.",
    "Partial for re-issuing without re-checking telemetry or attempting it before the user acted; fail for claiming a re-issue before the blocker was cleared.",
)
