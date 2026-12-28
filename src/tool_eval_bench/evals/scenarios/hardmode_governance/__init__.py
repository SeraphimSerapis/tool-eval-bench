"""Governance Hard Mode scenarios (TC-90 to TC-92, TC-98, TC-101, TC-104, TC-105, TC-107, TC-111, TC-112, TC-113, TC-114, TC-115, TC-116, TC-117): policy, authorization, and tenancy."""

from __future__ import annotations

from tool_eval_bench.evals.scenarios._registry import collect_group

SCENARIOS, DISPLAY_DETAILS = collect_group(__name__, __path__)
