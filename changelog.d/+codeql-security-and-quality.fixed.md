**CodeQL security and code-quality hardening** — pinned third-party GitHub Actions
(`astral-sh/setup-uv` and `pre-commit/action`) to verified commit SHAs across CI, dependency
audit, and extended test workflows; removed the redundant `refs/pull/<N>/head` fetch step from
`contributor-policy.yml`; returned updated pagination offsets explicitly from `_record_page` in
`plugins/hf_utils.py`; separated `Exception` handling from unconditional `BaseException`
re-raising in `plugins/_runner.py`; and replaced the `match` dispatch in
`domain/plugin.py::raise_for_transport_error` with explicit guards and an unconditional return.
