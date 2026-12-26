**Comparison card delta parity and mode-report wrapper cleanup** — SVG and terminal A/B comparison
cards now share a single delta-calculation helper (`storage/reports/card/_compare_data.py`), aligning
terminal cards with SVG deadbands (`0.05` pts/pp for tool calling, accuracy, and needle; `0.005`
relative change for decode, prefill, and TTFT; `< 0.5` for categories), single-sided `A only` /
`B only` hero labels, non-finite/zero-baseline dash guards, empty benchmark-name filtering, and
identical category swing ordering. Unused `MarkdownReporter` mode-report writer methods
(`write_pressure_sweep_report`, `write_throughput_report`, `write_spec_decode_report`,
`write_matrix_sweep_report`), module-level wrappers in `pressure.py`/`throughput.py`/`spec_decode.py`,
and the private `_default_reports_root` entry in `storage.reports.__all__` have been retired in favor
of the live `*_report()` builders, `write_mode_report`, `storage.reports.matrix.write_matrix_sweep_report`,
and public `default_reports_root`.
