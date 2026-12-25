**Unified cycle-safe redaction and decoupled layer boundaries** moves recursive redaction and
held-out payload/warning helpers (`HELD_OUT`, `DEFAULT_URL_KEYS`, `redact_value`,
`redact_held_out_warnings`, `redact_result`, `redact_run`) into `domain/redaction.py`, adding
cycle protection, tuple traversal, and credential-key filtering across web sanitization, matrix
sweeps (preserving `"***"` masking), KL drift, `doctor` probe reports, and held-out warnings.
Shared local server discovery and typed scenario selection move to `utils/server_discovery.py`
and `application/scenarios.py`, report helpers export publicly from `storage/reports`, and
`tests/test_architecture_boundaries.py` removes unused web layer permissions and bars cross-layer
imports of private `storage.reports` and `cli` modules.
