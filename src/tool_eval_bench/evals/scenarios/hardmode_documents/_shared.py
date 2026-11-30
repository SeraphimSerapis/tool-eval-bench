"""Shared schema helpers for document hard-mode scenarios."""

from __future__ import annotations

from tool_eval_bench.evals.helpers import STR

DOCUMENT_ID = {**STR, "description": "Document identifier, such as DOC-HB-2024"}
