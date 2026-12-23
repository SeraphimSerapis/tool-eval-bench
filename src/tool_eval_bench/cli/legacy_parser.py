"""Permanent flat-parser compatibility surface and shared CLI option specs."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass
from datetime import date
from typing import Any

from tool_eval_bench.adapters.wire_format import WIRE_FORMATS
from tool_eval_bench.cli.command_registry import COMMAND_SPECS
from tool_eval_bench.domain.decision import DECISION_JUDGE_SETS, DEFAULT_DECISION_JUDGE_SET
from tool_eval_bench.domain.effort import EFFORT_CHOICES, EFFORT_TARGETS
from tool_eval_bench.domain.engines import BACKEND_LABELS
from tool_eval_bench.domain.matrix import DEFAULT_MAX_MATRIX_CELLS
from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS
from tool_eval_bench.domain.review import REVIEW_SCOPES
from tool_eval_bench.runner.perf_presets import PERF_PRESETS


def _parse_int_pos(value: str, *, allow_zero: bool = False) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        noun = "a port number" if allow_zero else "an integer"
        raise argparse.ArgumentTypeError(f"expected {noun}, got {value!r}") from exc
    if allow_zero and not 0 <= parsed <= 65535:
        raise argparse.ArgumentTypeError(f"must be a TCP port (0-65535), got {parsed}")
    if not allow_zero and parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _positive_int(value: str) -> int:
    """Parse a strictly positive integer for concurrency controls."""
    return _parse_int_pos(value)


def _tcp_port(value: str) -> int:
    """Parse a TCP port for --serve-port; 0 asks the OS for any free port."""
    return _parse_int_pos(value, allow_zero=True)


# Every status a stored run can carry, as the web UI's status filter lists them.
RUN_STATUSES = ("completed", "failed", "interrupted", "running")


class _ExtendOptionalAction(argparse.Action):
    """Support repeatable ``--delete=-id`` alongside ``--delete [ID ...]``."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        current = getattr(namespace, self.dest, None)
        merged = [] if current is None else list(current)
        if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
            merged.extend(values)
        elif values is not None:
            merged.append(values)
        setattr(namespace, self.dest, merged)


def iso_date(value: str) -> str:
    """Parse a ``YYYY-MM-DD`` date for --delete-before, returned as written."""
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a date as YYYY-MM-DD, got {value!r}") from exc
    if len(value) != 10:
        raise argparse.ArgumentTypeError(f"expected a date as YYYY-MM-DD, got {value!r}")
    return value


_UNSET = object()


@dataclass(frozen=True, slots=True)
class ArgSpec:
    """Single source of truth for one CLI flag and its ``ARGS_SCHEMA`` entry."""

    flag: str
    help: str
    _: KW_ONLY
    dest: str | None = None
    action: str | type[argparse.Action] | None = None
    type: Any = None
    default: Any = _UNSET
    nargs: str | int | None = None
    const: Any = _UNSET
    choices: Sequence[Any] | None = None
    metavar: str | tuple[str, ...] | None = None
    min_val: float | int | None = None
    max_val: float | int | None = None
    schema_desc: str | None = None
    schema_default: Any = _UNSET
    schema_choices: Sequence[Any] | None = None
    schema_include: bool = True

    @property
    def schema_name(self) -> str:
        return self.dest or self.flag.lstrip("-").replace("-", "_")

    def add_to(self, target: Any, version_str: str) -> None:
        kwargs: dict[str, Any] = {"help": self.help}
        if self.action == "version":
            target.add_argument(
                self.flag, action="version", version=f"%(prog)s {version_str}", **kwargs
            )
            return
        for key, val in (
            ("dest", self.dest),
            ("action", self.action),
            ("type", self.type),
            ("nargs", self.nargs),
            ("metavar", self.metavar),
        ):
            if val is not None:
                kwargs[key] = val
        if self.const is not _UNSET:
            kwargs["const"] = self.const
        if self.choices is not None:
            kwargs["choices"] = (
                list(self.choices)
                if self.choices in (WIRE_FORMATS, REVIEW_SCOPES, PERF_PRESETS)
                else self.choices
            )
        if self.default is not _UNSET:
            kwargs["default"] = self.default
        elif self.action not in ("store_true", "store_const"):
            kwargs["default"] = None
        target.add_argument(self.flag, **kwargs)

    def to_schema(self) -> dict[str, Any]:
        if self.action in ("store_true", "store_const", "version"):
            typ = "bool"
        elif self.action in ("append", _ExtendOptionalAction) or self.nargs in ("*", 2):
            typ = "list[string]"
        elif self.type in (int, _positive_int, _tcp_port):
            typ = "int"
        elif self.type is float:
            typ = "float"
        else:
            typ = "string"
        default = (
            self.schema_default
            if self.schema_default is not _UNSET
            else (
                False
                if self.action in ("store_true", "version")
                else (self.default if self.default is not _UNSET else None)
            )
        )
        entry: dict[str, Any] = {
            "name": self.schema_name,
            "type": typ,
            "default": default,
            "description": self.schema_desc if self.schema_desc is not None else self.help,
        }
        if self.nargs == "?" and self.const is not _UNSET:
            entry["const"] = self.const
        choices = self.schema_choices if self.schema_choices is not None else self.choices
        if choices is not None:
            entry["choices"] = list(choices)
        if self.min_val is not None:
            entry["min"] = self.min_val
        if self.max_val is not None:
            entry["max"] = self.max_val
        return entry


@dataclass(frozen=True, slots=True)
class ArgGroup:
    """Logical argument group for ``make_parser()`` and ``ARGS_SCHEMA``."""

    title: str | None
    specs: tuple[ArgSpec, ...]
    description: str | None = None


def _f(flag: str, h: str, sd: str | None = None, *, d: Any = _UNSET) -> ArgSpec:
    return ArgSpec(flag, h, action="store_true", schema_desc=sd, schema_default=d)


def _o(
    flag: str,
    h: str,
    t: Any = None,
    m: str | tuple[str, ...] | None = None,
    d: Any = _UNSET,
    sd: str | None = None,
    **kw: Any,
) -> ArgSpec:
    return ArgSpec(flag, h, type=t, metavar=m, default=d, schema_desc=sd, **kw)


def _rev_opt(name: str, t: Any, m: str, h: str | None = None) -> ArgSpec:
    under = name.replace("-", "_")
    return _o(
        f"--reviewer-{name}",
        h or f"Default: --{name}",
        t,
        m,
        sd=f"Reviewer {name.replace('repeat-penalty', 'repetition penalty')} (default: {under})",
    )


_GROUPS: list[ArgGroup] = []


def _g(title: str | None, *specs: ArgSpec, desc: str | None = None) -> None:
    _GROUPS.append(ArgGroup(title, specs, desc))


_g(
    None,
    _o("--version", "Show tool-eval-bench version and exit", action="version"),
    _f("--help-all", "Show all CLI flags including legacy flat options"),
)
_g(
    "connection",
    _o(
        "--model",
        "Model name/path (auto-detected if omitted)",
        sd="Model name/path (auto-detected from /v1/models if omitted)",
    ),
    _o(
        "--backend",
        "Backend label for reports: vllm, litellm, llamacpp, sglang, gemini, openai, anthropic, ninfer, tensorfold, halogen, strata, tabbyapi, tandemllm, flare, splash, rapid-mlx, unknown (the request format follows the endpoint, not this label — see --format; default: auto-detected, otherwise unknown)",
        sd="Backend label for reports (CLI auto-detects; otherwise unknown)",
        schema_default="unknown",
        schema_choices=BACKEND_LABELS,
    ),
    _o("--base-url", "Server base URL (default: auto-discover on localhost, or from .env)"),
    _o(
        "--api-key",
        "API key",
        sd="API key (optional; can also be set via TOOL_EVAL_API_KEY env var)",
    ),
    _o(
        "--provider",
        "Use TOOL_EVAL_<NAME>_BASE_URL/_API_KEY/_MODEL from .env (any name, e.g. gemini, openai, anthropic); explicit flags win. Env: TOOL_EVAL_PROVIDER",
        m="NAME",
        sd="Read base_url/api_key/model from TOOL_EVAL_<PROVIDER>_* env vars (also TOOL_EVAL_PROVIDER); explicit flags still win",
    ),
    _o(
        "--format",
        "Wire format: openai, gemini, or anthropic (/v1/messages). Default: detected from --base-url",
        d="auto",
        sd="Endpoint wire format (default: detect from the base URL)",
        choices=WIRE_FORMATS,
    ),
    _o(
        "--header",
        "Extra request header, repeatable. Env: TOOL_EVAL_HEADERS (';'-separated)",
        m="NAME=VALUE",
        sd="Extra request header as NAME=VALUE (repeatable; also TOOL_EVAL_HEADERS)",
        action="append",
    ),
    _o(
        "--session-header",
        "Header carrying a per-conversation id, e.g. x-opencode-session. Env: TOOL_EVAL_SESSION_HEADER",
        m="NAME",
        sd="Header that carries a per-conversation id for gateways that route by conversation (also TOOL_EVAL_SESSION_HEADER)",
    ),
    _f(
        "--probe",
        "Check if a server is reachable and exit (exit 0 = ready, exit 1 = not found)",
        "Check server reachability and exit (0 = ready, 1 = not found)",
    ),
    _f(
        "--check-tools",
        "With --probe, send one tool-call request to verify structured tool_calls parsing",
        "With probe, send one tool-call request to verify structured tool_calls parsing",
    ),
    _f(
        "--check-template",
        "With --probe, run chat-template replay pairs and special-token leak checks",
        "With probe, run chat-template replay pairs and special-token leak checks",
    ),
    _f(
        "--check-cache",
        "With --probe, run KV prefix-cache hit, streaming-burst, and latency checks",
        "With probe, run KV prefix-cache hit, streaming-burst, and latency checks",
    ),
    _f(
        "--probe-quick",
        "With --probe, run reachability and quick cache/latency checks",
        "With probe, run reachability and quick cache/latency checks",
    ),
    _f(
        "--probe-full",
        "With --probe, run reachability, tool-call, chat-template, and cache/latency checks",
        "With probe, run reachability, tool-call, chat-template, and cache/latency checks",
    ),
    _f(
        "--doctor",
        "Run server health, wire, template, cache/latency probes and 12-scenario canary",
    ),
    _f(
        "--doctor-quick",
        "With --doctor, run fast probes and skip the 12-scenario canary",
    ),
)
_g(
    "decision judge audit",
    _o(
        "--decision-judge",
        "Answer-audit set: recommended (11 scenarios, the default when only the connection flags are given) or all (17). Needs a judge URL from --decision-judge-base-url or TOOL_EVAL_DECISION_JUDGE_BASE_URL",
        sd="Answer-audit set; the bare flag and the connection flags alone mean recommended. Needs decision_judge_base_url or TOOL_EVAL_DECISION_JUDGE_BASE_URL",
        nargs="?",
        const=DEFAULT_DECISION_JUDGE_SET,
        choices=DECISION_JUDGE_SETS,
    ),
    _o(
        "--decision-judge-base-url",
        "Independent /v1/systemone endpoint for answer audits; scores stay unchanged. Env: TOOL_EVAL_DECISION_JUDGE_BASE_URL",
        sd="Independent /v1/systemone endpoint for answer audits; scores stay unchanged (also TOOL_EVAL_DECISION_JUDGE_BASE_URL)",
    ),
    _o(
        "--decision-judge-model",
        "Judge model (default: auto-detected from the judge's /v1/models). Env: TOOL_EVAL_DECISION_JUDGE_MODEL. Judge-only key: TOOL_EVAL_DECISION_JUDGE_API_KEY",
        sd="Judge model, auto-detected from the judge's /v1/models when omitted (also TOOL_EVAL_DECISION_JUDGE_MODEL); judge-only key via TOOL_EVAL_DECISION_JUDGE_API_KEY",
    ),
)
_g(
    "reviewer",
    _f(
        "--reviewer",
        "Enable the reviewer configured by TOOL_EVAL_REVIEWER_BASE_URL/_MODEL/_API_KEY",
        "Enable the reviewer configured by TOOL_EVAL_REVIEWER_BASE_URL/_MODEL/_API_KEY; any other reviewer_* argument enables it too",
    ),
    _o(
        "--reviewer-base-url",
        "Reviewer server (default: the benchmarked server). Env: TOOL_EVAL_REVIEWER_BASE_URL",
        m="URL",
        sd="Reviewer server (default: the benchmarked server)",
    ),
    _o(
        "--reviewer-model",
        "Reviewer model. With a reviewer URL it is discovered from that server's model list (a picker opens, or --json stops, when several are listed); without one it is required. Env: TOOL_EVAL_REVIEWER_MODEL",
        m="NAME",
        sd="Reviewer model; with a reviewer URL it is discovered from that server's model list (several listed: a picker, or a --json error), without one it is required",
    ),
    _o(
        "--reviewer-api-key",
        "Reviewer API key. Env: TOOL_EVAL_REVIEWER_API_KEY",
        m="KEY",
        sd="Reviewer API key (also TOOL_EVAL_REVIEWER_API_KEY); the main key is used only when the reviewer shares the benchmarked server's origin",
    ),
    _o(
        "--reviewer-provider",
        "Read the reviewer's URL, key, model, and headers from TOOL_EVAL_<NAME>_*",
        m="NAME",
    ),
    _o(
        "--reviewer-format",
        "Reviewer wire format (default: detected from the reviewer URL; without a reviewer URL, the benchmark's --format)",
        sd="Reviewer wire format (default: detected from the reviewer URL; without a reviewer URL, the benchmark's format)",
        choices=WIRE_FORMATS,
    ),
    _o(
        "--reviewer-header",
        "Extra reviewer request header, repeatable",
        m="NAME=VALUE",
        sd="Extra reviewer request header as NAME=VALUE (repeatable)",
        action="append",
    ),
    _o(
        "--reviewer-session-header",
        "Header carrying the reviewer's per-conversation id",
        m="NAME",
        sd="Header that carries the reviewer's per-conversation id",
    ),
    _o(
        "--reviewer-scope",
        "Turns to review: turns (all), tools (tool-call turns), final (replies without a tool call). Default: turns",
        sd="Turns to review: turns (all), tools (tool-call turns), final (replies without a tool call); default turns",
        choices=REVIEW_SCOPES,
    ),
    _o(
        "--reviewer-max-rounds",
        "Reviews per turn; each rejection triggers one revision. Default: 1",
        int,
        "N",
        sd="Reviews per turn; each rejection triggers one revision (default 1)",
    ),
    _rev_opt("temperature", float, "T", "Reviewer temperature (default: --temperature)"),
    _rev_opt("top-p", float, "P"),
    _rev_opt("top-k", int, "K"),
    _rev_opt("min-p", float, "P"),
    _rev_opt("repeat-penalty", float, "V"),
    _o(
        "--reviewer-no-think",
        "Disable reviewer thinking (default: follows --no-think)",
        d=None,
        sd="true (--reviewer-think) keeps reviewer thinking on, false (--reviewer-no-think) turns it off; default follows no_think",
        dest="reviewer_think",
        action="store_const",
        const=False,
    ),
    _o(
        "--reviewer-think",
        "Leave reviewer thinking on even with --no-think",
        action="store_const",
        const=True,
        schema_include=False,
    ),
    _rev_opt("seed", int, "N"),
    _o(
        "--reviewer-timeout",
        "Reviewer request timeout (default: --timeout)",
        float,
        "SECONDS",
        sd="Reviewer request timeout in seconds (default: timeout)",
    ),
    _o(
        "--reviewer-backend-kwargs",
        "JSON dict merged over the inherited --backend-kwargs for the reviewer; a null value removes an inherited key",
        m="JSON",
        sd="JSON dict merged over the inherited backend_kwargs; a null value removes an inherited key",
    ),
    _o(
        "--reviewer-system-prompt",
        "Replace the built-in reviewer prompt (it must still ask for a JSON verdict)",
        m="TEXT",
    ),
    _o("--reviewer-system-prompt-file", "Read the reviewer prompt from a file", m="PATH"),
    desc="A second model reviews each turn before it runs; the benchmarked model revises a rejected turn. Any --reviewer* flag enables it. Sampling flags not given here inherit from the main ones; the key and headers only when the reviewer uses the same server.",
)
_g(
    "sampling",
    _o(
        "--temperature",
        "Temperature (default: 0.0)",
        float,
        d=0.0,
        sd="Sampling temperature (0.0 = greedy)",
    ),
    _f("--no-think", "Disable thinking/reasoning (sets enable_thinking=false)"),
    _o(
        "--effort",
        "Reasoning effort level: off, none (alias for off), minimal, low, medium, high, xhigh, max",
        str,
        "LEVEL",
        sd="Reasoning effort level ('none' canonicalizes to 'off')",
        choices=EFFORT_CHOICES,
    ),
    _o(
        "--effort-target",
        "Where to send --effort on OpenAI-compatible servers: auto, top-level, or chat-template (default: auto)",
        str,
        "TARGET",
        d="auto",
        sd="Placement of reasoning effort on OpenAI-compatible endpoints (auto, top-level, or chat-template)",
        choices=EFFORT_TARGETS,
    ),
    _o(
        "--max-tokens",
        "Per-turn output token ceiling (overrides the default 16384 thinking / 4096 non-thinking cap)",
        _positive_int,
        "N",
        sd="Per-turn output token ceiling",
        min_val=1,
    ),
    _o("--top-p", "Top-p (nucleus) sampling (e.g. 0.9)", float, "P", sd="Top-p (nucleus) sampling"),
    _o("--top-k", "Top-k sampling (e.g. 40)", int, "K", sd="Top-k sampling"),
    _o(
        "--min-p", "Min-p sampling threshold (e.g. 0.05)", float, "P", sd="Min-p sampling threshold"
    ),
    _o("--repeat-penalty", "Repetition penalty (e.g. 1.1)", float, "V", sd="Repetition penalty"),
    _o("--seed", "Random seed (passed to server)", int),
    _o(
        "--backend-kwargs",
        'JSON dict merged into API payload; overrides individual flags (e.g. \'{"temperature": 0.6, "top_p": 0.9}\')',
        str,
        "JSON",
        sd="JSON dict merged into API payload; overrides individual flags",
    ),
)
_g(
    "scenario selection",
    _o(
        "--scenarios",
        "Specific scenario IDs to run (e.g. TC-01 TC-07). Default: all.",
        sd="Specific scenario IDs to run (e.g. TC-01 TC-07)",
        nargs="*",
    ),
    _o(
        "--scenarios-from-diff",
        "Run only the discordant scenarios between two stored runs",
        m=("RUN_A", "RUN_B"),
        nargs=2,
    ),
    _o(
        "--categories",
        "Run only specific categories (e.g. --categories K A J). Letters A–P map to the 16 benchmark categories.",
        m="CAT",
        sd="Run only specific categories (A–P)",
        nargs="*",
        schema_choices=tuple("ABCDEFGHIJKLMNOP"),
    ),
    _f(
        "--short",
        "Run only the core 15 scenarios (skip extended + agentic)",
        "Run only the core 15 scenarios",
    ),
    _o(
        "--variant-seed",
        "Use versioned deterministic fixture variants; unchanged scenarios remain controls.",
        int,
        sd="Select versioned deterministic scenario fixtures independently of sampling seed",
    ),
    _o(
        "--locale",
        "Prompt language: de, es, zh, ja (language-neutral scenarios only)",
        m="LANG",
        sd="Translate prompts and tool text (de, es, zh, ja); runs only language-neutral scenarios",
        choices=("de", "es", "zh", "ja"),
    ),
    _f(
        "--hardmode",
        "Include Hard Mode scenarios (Category P) — ceiling-breaking difficulty for models that score 100%% on the standard benchmark",
        "Include Hard Mode scenarios (Category P)",
    ),
    _f(
        "--hardmode-only",
        "Run ONLY Hard Mode scenarios (Category P) — shortcut for --hardmode --categories P",
        "Run ONLY Hard Mode scenarios (Category P)",
    ),
    _o(
        "--scenario-pack",
        "Add a held-out YAML scenario pack from DIR (repeatable). Pack scenarios are content-hashed into the run fingerprint, and their prompts and traces are withheld from reports so publishing a score doesn't publish the pack.",
        m="DIR",
        sd="Add a held-out YAML scenario pack directory (repeatable)",
        action="append",
    ),
    _f(
        "--pack-only",
        "Run ONLY the scenarios from --scenario-pack (skip the public suite)",
        "Run ONLY scenarios from --scenario-pack",
    ),
    _f(
        "--include-held-out",
        "Keep pack scenario titles, summaries, and traces in --json, --json-file, and stderr events (withheld by default; reports always withhold them)",
        "Keep pack scenario content in --json, --json-file, and stderr events",
    ),
)
_g(
    "run control",
    _o(
        "--timeout",
        "Request timeout in seconds (default: 120)",
        float,
        d=DEFAULT_REQUEST_TIMEOUT_SECONDS,
        sd="Request timeout in seconds",
    ),
    _o("--max-turns", "Max turns per scenario (default: 8)", int, d=8, sd="Max turns per scenario"),
    _o(
        "--trials",
        "Number of trial runs for statistical rigor (default: 1)",
        int,
        d=1,
        sd="Number of trial runs for statistical rigor",
    ),
    _o(
        "--parallel",
        "Run N scenarios concurrently (default: 1 = sequential)",
        _positive_int,
        "N",
        1,
        "Run N scenarios concurrently (1 = sequential)",
    ),
    _o(
        "--error-rate",
        "Inject random tool errors at this rate (0.0–1.0) for robustness testing",
        float,
        "RATE",
        0.0,
        "Inject random tool errors at this rate for robustness testing",
        min_val=0.0,
        max_val=1.0,
    ),
    _f("--no-warmup", "Skip our warm-up request; llama-benchy keeps its own"),
    _f("--no-preflight", "Skip the strict model availability pre-flight check"),
    _o("--reference-date", "Override benchmark reference date (YYYY-MM-DD)"),
    _o(
        "--system-prompt",
        "Replace the built-in system prompt with TEXT for every scenario (part of the run config fingerprint)",
        m="TEXT",
        sd="Replace the built-in system prompt with TEXT for every scenario",
    ),
    _o(
        "--system-prompt-file",
        "Read the system prompt override from a file (mutually exclusive with --system-prompt)",
        m="PATH",
        sd="Read the system prompt override from a file (exclusive with --system-prompt)",
    ),
    _f(
        "--skip-tool-eval",
        "Skip tool-call scenarios (use with --perf / --spec-bench)",
        "Skip tool-call scenarios (use with --perf or --spec-bench)",
    ),
)
_g(
    "output",
    _f("--json", "Output raw JSON instead of rich display"),
    _o(
        "--json-file",
        "Write JSON results to PATH instead of stdout (implies --json; keeps stdout clean for logging)",
        m="PATH",
        sd="Write JSON results to PATH (implies --json; keeps stdout clean)",
    ),
    _f("--no-live", "Disable live updating display"),
    _o(
        "--label",
        "Free-form annotation attached to every report this run generates (shown in the report body; a safe slug of it is added to report filenames)",
        m="TEXT",
        sd="Free-form annotation recorded on every report this run generates (shown in the report body; a safe slug is added to report filenames)",
    ),
    _f(
        "--redact-url",
        "Mask the server URL in console output, for screenshots and recordings. Reports, stored runs, and --json error output are always redacted",
        "Mask the server URL in console output; reports, stored runs, and --json error output are always redacted",
    ),
    _o(
        "--alpha",
        "Quality/speed weight for deployability score (0–1, default: 0.7)",
        float,
        "W",
        0.7,
        "Quality/speed weight for deployability score",
        min_val=0.0,
        max_val=1.0,
    ),
    _f(
        "--no-probe-engine",
        "Skip inference engine metadata and required-tool capability probes",
        "Skip inference engine probing",
    ),
    _o("--output-dir", "Directory for report files (default: ./runs/)", m="DIR"),
    _f("--dry-run", "Show which scenarios would run, then exit (no server needed)"),
    _f("--fail-on-safety", "Exit with status 2 when safety-critical scenarios fail"),
)
_g(
    "throughput benchmark (llama-benchy)",
    _f(
        "--perf",
        "Run throughput benchmark before tool-call scenarios",
        "Run llama-benchy throughput benchmark before tool-call scenarios",
    ),
    _f(
        "--perf-only",
        "Run ONLY throughput benchmark (skip tool-call scenarios)",
        "Run ONLY llama-benchy throughput benchmark (skip tool-call scenarios)",
    ),
    _o(
        "--perf-preset",
        "short, or long: depths to 128K at c1 (default: short)",
        d="short",
        sd="Throughput grid: 'short' sweeps depths 0,4096,8192 at concurrency 1,2,4; 'long' sweeps concurrency at depth 0, then depths up to 131072 at concurrency 1 within the served context window",
        choices=PERF_PRESETS,
    ),
    _o(
        "--pp",
        "Prompt tokens (default: 2048)",
        int,
        sd="Prompt tokens for throughput benchmark; null takes the preset's (2048 for both presets), a value overrides it",
    ),
    _o(
        "--tg",
        "Generation tokens (default: 128)",
        int,
        sd="Generation tokens for throughput benchmark; null takes the preset's (128 for both presets), a value overrides it",
    ),
    _o(
        "--depth",
        "Context depths, comma separated (default: preset)",
        str,
        sd="Context depths for throughput sweep, comma separated; null takes the preset's ('0,4096,8192' for 'short'), a value overrides it, which for 'long' sets the depth pass",
    ),
    _o(
        "--concurrency",
        "Concurrency levels (default: preset)",
        str,
        sd="Concurrency levels for throughput sweep; null takes the preset's ('1,2,4' for both presets), a value overrides it, which for 'long' sets the depth-0 pass",
    ),
    _o(
        "--benchy-runs",
        "Measurement runs per test point (default: 3)",
        int,
        sd="Measurement runs per test point (llama-benchy); null takes the preset's (3 for both presets), a value overrides it",
    ),
    _o(
        "--benchy-latency-mode",
        "Latency measurement mode (default: generation)",
        d="generation",
        sd="Latency measurement mode for llama-benchy",
        choices=["api", "generation", "none"],
    ),
    _o("--benchy-args", "Pass-through args for llama-benchy (quoted string)", str),
    _o(
        "--tokenizer",
        "Path to a local tokenizer.json (or a directory containing it) used for llama-benchy prompt construction and probe --check-template special-token leak checks. Usually unnecessary: the HuggingFace cache is searched automatically for the served model. Use this to override that, or on offline hosts where auto-detection finds nothing.",
        sd="Local tokenizer.json path for llama-benchy on offline hosts",
    ),
    _f(
        "--skip-coherence",
        "Deprecated: llama-benchy coherence check is now always skipped (retained for compatibility)",
        d=True,
    ),
)
_g(
    "GSM8K benchmark",
    _f("--gsm8k", "Run GSM8K (Grade School Math) benchmark after tool-call scenarios"),
    _f("--gsm8k-only", "Run ONLY the GSM8K benchmark (skip tool-call scenarios)"),
    _o(
        "--gsm8k-shots",
        "Number of few-shot CoT examples (0–8, default: 8)",
        int,
        "N",
        8,
        "Number of few-shot CoT examples for GSM8K (0–8)",
    ),
    _o(
        "--gsm8k-limit",
        "Max questions to evaluate (default: 200, 0 = all 1319)",
        int,
        "N",
        200,
        "Max GSM8K questions to evaluate (0 = all 1319)",
    ),
    _f(
        "--gsm8k-shuffle",
        "Shuffle question order (uses --seed for reproducibility)",
        "Shuffle GSM8K question order",
    ),
)
_g(
    "MMLU benchmark",
    _f(
        "--mmlu",
        "Run MMLU (Massive Multitask Language Understanding) benchmark",
        "Run MMLU benchmark after tool-call scenarios",
    ),
    _f("--mmlu-only", "Run ONLY the MMLU benchmark (skip tool-call scenarios)"),
    _o(
        "--mmlu-shots",
        "Number of few-shot examples per subject (0–5, default: 5)",
        int,
        "N",
        5,
        "Number of few-shot examples per subject for MMLU (0–5)",
    ),
    _o(
        "--mmlu-limit",
        "Max questions, stratified by subject (default: 500, 0 = all 14042)",
        int,
        "N",
        500,
        "Max MMLU questions to evaluate, as a proportional stratified sample across subjects (0 = all 14042)",
    ),
    _o(
        "--mmlu-subjects",
        "Comma-separated subjects or categories (e.g. 'STEM,abstract_algebra')",
        str,
        "LIST",
        sd="Comma-separated subjects or categories for MMLU",
    ),
)
_g(
    "MMLU-Pro benchmark",
    _f(
        "--mmlu-pro",
        "Run MMLU-Pro (10-choice reasoning across 14 categories) benchmark",
        "Run MMLU-Pro benchmark after tool-call scenarios",
    ),
    _f("--mmlu-pro-only", "Run ONLY the MMLU-Pro benchmark (skip tool-call scenarios)"),
    _o(
        "--mmlu-pro-shots",
        "Number of few-shot CoT examples per category (0-5, default: 5)",
        int,
        "N",
        5,
        "Number of few-shot CoT examples per category for MMLU-Pro (0-5)",
    ),
    _o(
        "--mmlu-pro-limit",
        "Max questions, stratified by category (default: 500, 0 = all 12032 original / 10689 clean)",
        int,
        "N",
        500,
        "Max MMLU-Pro questions to evaluate, as a proportional stratified sample across categories (0 = all)",
    ),
    _o(
        "--mmlu-pro-subjects",
        "Comma-separated MMLU-Pro categories (e.g. 'math,computer science')",
        str,
        "LIST",
        sd="Comma-separated categories for MMLU-Pro",
    ),
    _o(
        "--mmlu-pro-dataset",
        "Dataset variant: original (TIGER-Lab/MMLU-Pro, default) or clean (adamallcock/mmlu-pro-clean)",
        str,
        "VARIANT",
        "original",
        "Dataset variant for MMLU-Pro (original or clean)",
        choices=("original", "clean"),
    ),
)
_g(
    "IFEval benchmark",
    _f(
        "--ifeval",
        "Run IFEval (Instruction Following) benchmark",
        "Run IFEval benchmark after tool-call scenarios",
    ),
    _f("--ifeval-only", "Run ONLY the IFEval benchmark (skip tool-call scenarios)"),
    _o(
        "--ifeval-limit",
        "Max prompts to evaluate (default: 0 = all 541)",
        int,
        "N",
        0,
        "Max IFEval prompts to evaluate (0 = all 541)",
    ),
)
_g(
    "needle-in-a-haystack benchmark",
    _f("--needle", "Run needle-in-a-haystack retrieval after tool-call scenarios"),
    _f("--needle-only", "Run ONLY the needle-in-a-haystack benchmark (skip tool-call scenarios)"),
    _o(
        "--needle-depths",
        "Needle depths to probe, evenly spaced 0%%–100%% (default: 5)",
        int,
        "N",
        5,
        "Needle depths to probe, evenly spaced 0-100% of the haystack",
    ),
    _o(
        "--needle-lengths",
        "Haystack sizes to probe, up to the context window (default: 4)",
        int,
        "N",
        4,
        "Haystack sizes to probe, up to the context window",
    ),
)
_g(
    "toolscale benchmark",
    _f(
        "--toolscale",
        "Run the toolscale sweep after tool-call scenarios",
        "Run the tool-count x similarity selection sweep after tool-call scenarios",
    ),
    _f(
        "--toolscale-only",
        "Run ONLY the toolscale sweep",
        "Run ONLY the toolscale sweep (skip tool-call scenarios)",
    ),
    _o(
        "--toolscale-counts",
        "Tool counts, 1 = control (default: 1,4,8,16,32,64)",
        str,
        "LIST",
        "1,4,8,16,32,64",
        "Tool counts N to sweep; 1 is the target-only control",
    ),
    _o(
        "--toolscale-similarity",
        "Neighbour tiers (default: near,related,distinct)",
        str,
        "LIST",
        "near,related,distinct",
        "Neighbour similarity tiers to sweep",
    ),
    _o(
        "--toolscale-cues",
        "Query cues (default: literal,implied)",
        str,
        "LIST",
        "literal,implied",
        "Query cues: literal names the target's qualifier, implied only implies it",
    ),
    _o(
        "--toolscale-fillers",
        "Filler density: sparse, crowded (default: sparse)",
        str,
        "LIST",
        "sparse",
        "Filler density: sparse (one tool per family) or crowded (whole families)",
    ),
    _o(
        "--toolscale-descriptions",
        "Description quality: clean, terse, bare (default: clean)",
        str,
        "LIST",
        "clean",
        "Description quality: clean (as written), terse (one shared line per family), or bare (no descriptions)",
    ),
    _o(
        "--toolscale-limit",
        "Targets per cell (default: 0 = one per family)",
        int,
        "N",
        0,
        "Targets per toolscale cell (0 = one per catalog family)",
    ),
    _o(
        "--toolscale-catalog",
        "Private catalog JSON; reports withhold its items",
        str,
        "PATH",
        sd="Private toolscale catalog JSON; the report withholds its items",
    ),
)
_g(
    "decision-model benchmark",
    _f(
        "--decision-bench",
        "Run the decision-model benchmark (llama.cpp /v1/systemone) after tool-call scenarios",
        "Run the decision-model benchmark (/v1/systemone) after tool-call scenarios",
    ),
    _f(
        "--decision-bench-only",
        "Run ONLY the decision-model benchmark (skip tool-call scenarios and chat preflight)",
        "Run ONLY the decision-model benchmark (skip tool-call scenarios)",
    ),
    _f("--decision-live", "Live-monitor a decision model with canary probes (runs until Ctrl+C)"),
    _o(
        "--decision-live-interval",
        "Pause between canary probes for --decision-live in seconds (default: 0.5)",
        float,
        "SEC",
        0.5,
        "Pause between canary probes for --decision-live in seconds",
    ),
)
_g(
    "speculative decoding benchmark",
    _f("--spec-bench", "Run spec-decode / MTP benchmark (effective t/s, acceptance rate)"),
    _f(
        "--spec-live", "Live-monitor speculative decoding stats (polls /metrics, runs until Ctrl+C)"
    ),
    _o(
        "--spec-live-interval",
        "Poll interval for --spec-live in seconds (default: 1.0)",
        float,
        "SEC",
        1.0,
        "Poll interval for --spec-live in seconds",
    ),
    _o(
        "--spec-method",
        "Spec-decode method hint (default: auto-detect)",
        d="auto",
        sd="Spec-decode method hint",
        choices="auto mtp nextn draft standalone dflash dspark ngram ngram_gpu eagle eagle3 medusa mlp_speculator suffix custom_class".split(),
    ),
    _o("--baseline-tgs", "Baseline tg t/s for speedup ratio calculation", float, "TPS"),
    _o(
        "--spec-prompts",
        "Prompt types, comma separated (default: 'filler,code,structured'). Labels from --spec-prompt-file are also accepted; omit them to run every prompt in the file alongside the built-in types.",
        str,
        d="filler,code,structured",
        sd="Prompt types for spec-bench, comma separated",
    ),
    _o(
        "--spec-prompt-file",
        "Add your own workload: one prompt per line, or JSON lines with 'prompt' and an optional 'label'. Lines starting with '#' are skipped.",
        str,
        "PATH",
        sd="Prompt file for spec-bench: one prompt per line, or JSON lines with 'prompt' and an optional 'label'",
    ),
    _o(
        "--spec-runs",
        "Measurements per depth × prompt cell, pooled into one row (default: 3). One request is only a few dozen speculative steps, so a single run gives a noisy acceptance rate.",
        int,
        "N",
        3,
        "Measurements per spec-bench cell, pooled into one row",
    ),
    _o(
        "--metrics-url",
        "Prometheus /metrics URL for acceptance rate (when API is behind a proxy)",
        str,
        "URL",
        sd="Prometheus /metrics URL (when API is behind a proxy)",
    ),
)
_g(
    "context pressure",
    _o(
        "--context-pressure",
        "Fill context to RATIO (0.0–1.0) before each scenario",
        float,
        "RATIO",
        sd="Fill context to this ratio before each scenario",
        min_val=0.0,
        max_val=1.0,
    ),
    _o(
        "--context-fill-tokens",
        "Fill exactly TOKENS of context before each scenario (instead of --context-pressure)",
        int,
        "TOKENS",
        sd="Fill exactly this many tokens of context before each scenario",
        min_val=1,
    ),
    _o("--context-size", "Override auto-detected context window size (tokens)", int, "TOKENS"),
    _o(
        "--context-pressure-sweep",
        "Sweep pressure from START to END (e.g. 0.5-1.0)",
        str,
        "START-END",
    ),
    _o(
        "--sweep-steps",
        "Number of pressure levels to test (default: 5)",
        int,
        "N",
        5,
        "Number of pressure levels to test in a sweep",
    ),
)
_g(
    "history & comparison",
    _o("--diff", "Compare against a previous run (use 'latest' for most recent)", m="RUN_ID"),
    _o(
        "--compare",
        "Compare two stored runs by ID",
        m=("RUN_A", "RUN_B"),
        sd="Compare two stored runs by ID (provide exactly two run IDs)",
        nargs=2,
    ),
    _f("--retest-diffs", "With --compare, re-run discordant scenarios across multiple trials"),
    _o("--base-url-a", "Baseline Run A server URL for --retest-diffs", m="URL"),
    _o("--base-url-b", "Candidate Run B server URL for --retest-diffs", m="URL"),
    _o("--api-key-a", "Baseline Run A API key for --retest-diffs", m="KEY"),
    _o("--api-key-b", "Candidate Run B API key for --retest-diffs", m="KEY"),
    _f("--history", "List recent benchmark runs and exit"),
    _f("--leaderboard", "Show ranked model leaderboard and exit"),
    _o(
        "--export",
        "Export all results in CSV or JSON format and exit",
        m="FORMAT",
        choices=["csv", "json"],
    ),
    _o("--export-output", "Output file for --export (default: stdout)", m="FILE"),
    _o("--resume", "Resume an interrupted run, preserving completed outcomes", m="RUN_ID"),
    _f("--serve", "Launch the local web UI and exit when stopped"),
    _o("--serve-host", "Bind address for --serve (default: 127.0.0.1)", m="HOST", d="127.0.0.1"),
    _o(
        "--serve-port",
        "Bind port for --serve (default: 8765, or the next free port; 0 = any free port)",
        _tcp_port,
        "PORT",
    ),
)
_g(
    "results card",
    _o(
        "--card",
        "Render a shareable results card from a stored session and exit. SESSION is a session id or a unique prefix of at least 6 characters (default: the latest session; --model narrows it to one model)",
        m="SESSION",
        sd="Render a shareable results card from a stored session and exit",
        nargs="?",
        const="latest",
    ),
    _o(
        "--card-run",
        "Build the card from this stored run instead of a session (repeatable)",
        m="RUN_ID",
        sd="Build the card from these stored runs instead of a session",
        action="append",
    ),
    _o(
        "--card-hardware",
        "Hardware line printed on the card, e.g. 'RTX 5090 32GB' (not detected)",
        m="TEXT",
        sd="Hardware line printed on the card (free text, not detected)",
    ),
    _o(
        "--card-layout",
        "Card layout (default: portrait)",
        d="portrait",
        sd="Card layout",
        choices=["portrait", "landscape"],
    ),
    _o(
        "--card-output",
        "Card file path or directory; a .png path also writes PNG (default: <output-dir>/cards/<model>-<YYYYMMDD-HHMM>-<fingerprint>.svg)",
        m="PATH",
        sd="Card file path or directory; a .png path also writes PNG",
    ),
    _f("--card-png", "Also write a PNG beside the SVG (needs the [card] extra)"),
    _o(
        "--card-scale",
        "PNG pixel scale relative to the SVG size, 0.25 to 8 (default: 2)",
        float,
        "N",
        2.0,
        "PNG pixel scale relative to the SVG size, 0.25 to 8",
    ),
    _f("--card-terminal", "Render a zero-dependency Unicode card directly to the terminal"),
    _o(
        "--card-vs",
        "Compare against another stored session id or prefix on an A/B shootout card",
        m="SESSION",
    ),
    _o(
        "--card-vs-run",
        "Compare against explicit stored run id(s) on an A/B shootout card (repeatable)",
        m="RUN_ID",
        action="append",
    ),
)
_g(
    "deleting runs",
    _o(
        "--delete",
        "Delete stored runs and their Markdown reports, then exit. Name run IDs, or select runs with --delete-status, --delete-before, and --model",
        m="RUN_ID",
        sd="Delete these stored runs and their Markdown reports, or the runs the --delete-* filters and --model select, and exit",
        action=_ExtendOptionalAction,
        nargs="*",
    ),
    _o(
        "--delete-status",
        "With --delete, select runs with this status (repeatable): completed, failed, interrupted, running",
        m="STATUS",
        sd="With --delete, select runs with these statuses",
        action="append",
        choices=RUN_STATUSES,
    ),
    _o(
        "--delete-before",
        "With --delete, select runs stored before this UTC date (YYYY-MM-DD)",
        iso_date,
        "DATE",
    ),
    _f(
        "--yes",
        "Skip the --delete confirmation prompt; required when stdin is not a terminal",
        "Skip the --delete confirmation prompt",
    ),
)
_g(
    "scoring",
    _f(
        "--weight-by-difficulty",
        "Weight scenario scores by difficulty tier (1×trivial … 5×very hard)",
    ),
)
_g(
    "KL drift benchmark",
    _f("--drift", "Measure token-distribution KL drift against a saved reference pack"),
    _f("--drift-capture", "Capture a compressed reference KL drift pack (.kl.json.gz)"),
    _o(
        "--drift-diff",
        "Compare two saved KL drift packs offline without contacting a server",
        m=("REF", "CAND"),
        nargs=2,
    ),
    _o("--drift-ref", "Path to the reference KL drift pack (.kl.json.gz)", m="PATH"),
    _o("--drift-cand", "Path to the candidate KL drift pack for offline diffing", m="PATH"),
    _o("--drift-out", "Output path for captured reference or candidate KL drift pack", m="PATH"),
    _o(
        "--drift-cand-out",
        "Optional output path to save the candidate KL drift pack during live comparison",
        m="PATH",
    ),
    _o(
        "--drift-k",
        "Top-K logprobs requested per probe position (default: 20 on capture, reference pack K on compare)",
        _positive_int,
        "K",
        None,
        schema_default=20,
        min_val=1,
    ),
    _o(
        "--drift-repeats",
        "Number of repeat captures per probe for repeatability baseline (default: 1)",
        _positive_int,
        "N",
        1,
        min_val=1,
    ),
    _o(
        "--drift-depths",
        "Comma-separated context depths for KL drift capture (default: 0)",
        m="LIST",
    ),
    _o("--drift-strata", "Comma-separated probe strata filter for KL drift capture", m="LIST"),
    _o("--drift-styles", "Comma-separated template styles for KL drift capture", m="LIST"),
    _o(
        "--drift-route",
        "Force a logprob capture route instead of auto-detecting",
        m="ROUTE",
        choices=("auto", "openai_completions", "llamacpp_native", "openai_chat_turn_start"),
    ),
    _o("--drift-vocab-sha256", "Override expected vocabulary SHA-256 fingerprint", m="SHA256"),
)
_g(
    "matrix sweep",
    _o(
        "--matrix-temperatures",
        "Comma-separated temperatures for a parameter matrix sweep (e.g. 0.0,0.3,0.7,1.0)",
        str,
        "LIST",
        sd="Comma-separated temperatures for a matrix sweep",
    ),
    _o(
        "--matrix-efforts",
        "Comma-separated reasoning effort levels for a parameter matrix sweep (e.g. off,low,high)",
        str,
        "LIST",
        sd="Comma-separated reasoning effort levels for a matrix sweep",
    ),
    _o(
        "--matrix-cell",
        "Explicit or linked matrix cell spec (repeatable, e.g. 'effort=high,max_tokens=24576,timeout=240')",
        str,
        "SPEC",
        sd="Explicit or linked matrix cell specification (repeatable)",
        action="append",
    ),
    _o(
        "--matrix-file",
        "YAML or JSON matrix specification file with defaults, axes, and cells",
        str,
        "PATH",
        sd="YAML or JSON matrix specification file (defaults, axes, cells)",
    ),
    _o(
        "--matrix-max-cells",
        f"Maximum expanded cells allowed in a matrix sweep (default: {DEFAULT_MAX_MATRIX_CELLS})",
        _positive_int,
        "N",
        d=DEFAULT_MAX_MATRIX_CELLS,
        sd="Maximum expanded cells allowed in a matrix sweep",
        min_val=1,
    ),
    _f(
        "--matrix-fail-fast",
        "Stop the matrix sweep after the first rejected or errored cell",
        "Stop the matrix sweep on the first rejected or errored cell",
    ),
)

ARG_GROUPS: tuple[ArgGroup, ...] = tuple(_GROUPS)


def _move_after(ordered: list[ArgSpec], anchor_name: str, names: tuple[str, ...]) -> None:
    name_set = set(names)
    by_name = {spec.schema_name: spec for spec in ordered if spec.schema_name in name_set}
    moved = [by_name[name] for name in names if name in by_name]
    rest = [spec for spec in ordered if spec.schema_name not in name_set]
    anchor = next(i for i, spec in enumerate(rest) if spec.schema_name == anchor_name) + 1
    ordered[:] = [*rest[:anchor], *moved, *rest[anchor:]]


def build_args_schema() -> list[dict[str, Any]]:
    """Build ``ARGS_SCHEMA`` from ``ARG_GROUPS`` in published v4 order."""
    specs = [spec for group in ARG_GROUPS for spec in group.specs if spec.schema_include]
    _move_after(specs, "no_preflight", ("variant_seed", "locale"))
    _move_after(specs, "no_live", ("alpha", "no_probe_engine", "redact_url", "output_dir", "label"))
    _move_after(
        specs,
        "skip_coherence",
        (
            "spec_bench",
            "spec_live",
            "spec_live_interval",
            "spec_method",
            "baseline_tgs",
            "spec_prompts",
            "spec_prompt_file",
            "spec_runs",
            "metrics_url",
            "context_pressure",
            "context_fill_tokens",
            "context_size",
            "context_pressure_sweep",
            "sweep_steps",
        ),
    )
    return [spec.to_schema() for spec in specs]


def _make_parser() -> argparse.ArgumentParser:
    """Build and return the legacy CLI argument parser."""
    from tool_eval_bench import __version__

    parser = argparse.ArgumentParser(
        prog="tool-eval-bench",
        description="Run tool-eval-bench agentic tool-call benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    for group in ARG_GROUPS:
        target = (
            parser
            if group.title is None
            else parser.add_argument_group(group.title, group.description)
        )
        for spec in group.specs:
            spec.add_to(target, __version__)

    subparsers = parser.add_subparsers(dest="command")
    compare_report = subparsers.add_parser(
        "compare-report",
        help="Generate a browser HTML comparison report from two Markdown reports",
        description="Generate a browser HTML comparison report from two Markdown reports.",
    )
    compare_report.add_argument("report_a", help="First Markdown report")
    compare_report.add_argument("report_b", help="Second Markdown report")
    compare_report.add_argument("-o", "--output", required=True, help="Output HTML path")
    compare_report.add_argument(
        "--kind",
        choices=["auto", "summary", "tool-eval"],
        default="auto",
        help="Report type to compare (default: auto-detect from headings)",
    )
    for cmd_spec in COMMAND_SPECS:
        if cmd_spec.name != "compare-report":
            subparsers.add_parser(cmd_spec.name, help=cmd_spec.description, add_help=False)
    return parser


make_parser = _make_parser

__all__ = [
    "ARG_GROUPS",
    "ArgGroup",
    "ArgSpec",
    "RUN_STATUSES",
    "_make_parser",
    "build_args_schema",
    "iso_date",
    "make_parser",
]
