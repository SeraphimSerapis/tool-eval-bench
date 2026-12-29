"""Compatibility exports for the application-owned benchmark service.

``BenchmarkService`` historically lived in this module. The import remains
supported while composition now belongs to :mod:`tool_eval_bench.application`.
"""

from tool_eval_bench.application.service import (
    BenchmarkService,
)

__all__ = ["BenchmarkService"]
