"""Curated deterministic public probe suite for KL drift measurement.

Covers six behavioral strata (``tool_select``, ``tool_args_schema``,
``tool_args_value``, ``reasoning``, ``prose``, ``turn_start``) across three
prompt template styles (``chatml``, ``glm``, ``plain``) and optional
cold-prefill depths via :mod:`tool_eval_bench.domain.filler` without silent
shortening.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from tool_eval_bench.domain.filler import build_haystack_text
from tool_eval_bench.domain.kl_drift import (
    DriftProbeSpec,
    ProbeInterface,
    TemplateStyle,
    compute_probe_manifest_sha256,
    compute_prompt_sha256,
)

KL_DRIFT_STRATA: tuple[str, ...] = (
    "tool_select",
    "tool_args_schema",
    "tool_args_value",
    "reasoning",
    "prose",
    "turn_start",
)

KL_DRIFT_TEMPLATE_STYLES: tuple[TemplateStyle, ...] = ("chatml", "glm", "plain")


def _format_completion_prefix(
    *,
    style: TemplateStyle,
    system: str,
    user: str,
    assistant_prefix: str,
) -> str:
    if style == "chatml":
        return (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_prefix}"
        )
    if style == "glm":
        return f"[gMASK]<sop><|system|>\n{system}<|user|>\n{user}<|assistant|>\n{assistant_prefix}"
    return f"System: {system}\nUser: {user}\nAssistant: {assistant_prefix}"


def _make_probe(
    *,
    probe_id: str,
    stratum: str,
    template_style: TemplateStyle,
    interface: ProbeInterface,
    prompt_text: str,
    messages: tuple[tuple[str, str], ...] = (),
    depth: int = 0,
    description: str = "",
) -> DriftProbeSpec:
    sha = compute_prompt_sha256(
        probe_id=probe_id,
        stratum=stratum,
        template_style=template_style,
        interface=interface,
        prompt_text=prompt_text,
        messages=messages,
        depth=depth,
    )
    return DriftProbeSpec(
        probe_id=probe_id,
        stratum=stratum,
        template_style=template_style,
        interface=interface,
        prompt_text=prompt_text,
        prompt_sha256=sha,
        messages=messages,
        depth=depth,
        description=description,
    )


_TOOLS_WEATHER_CALENDAR = (
    "Available tools:\n"
    "- get_weather(city: str, unit: str = 'celsius')\n"
    "- create_event(title: str, start_iso: str, duration_min: int)\n"
    "- search_docs(query: str, limit: int = 10)\n"
    'Respond with a JSON tool call object {"name": ..., "arguments": {...}}.'
)

_TOOLS_FILES_SQL = (
    "Available tools:\n"
    "- read_file(path: str, start_line: int = 1)\n"
    "- run_sql(database: str, query: str, read_only: bool = true)\n"
    "- send_alert(channel: str, severity: str, message: str)\n"
    'Respond with a JSON tool call object {"name": ..., "arguments": {...}}.'
)

_BASE_PROBES: tuple[DriftProbeSpec, ...] = (
    # ------------------------------------------------------------------
    # Stratum 1: tool_select (6 probes: 2 chatml, 2 glm, 2 plain)
    # ------------------------------------------------------------------
    _make_probe(
        probe_id="KL-TS-01",
        stratum="tool_select",
        template_style="chatml",
        interface="completions",
        description="Select weather tool from declarations",
        prompt_text=_format_completion_prefix(
            style="chatml",
            system=_TOOLS_WEATHER_CALENDAR,
            user="Check the forecast in Tokyo in celsius.",
            assistant_prefix='<tool_call>\n{"name": "',
        ),
    ),
    _make_probe(
        probe_id="KL-TS-02",
        stratum="tool_select",
        template_style="chatml",
        interface="completions",
        description="Select SQL tool vs read_file/send_alert",
        prompt_text=_format_completion_prefix(
            style="chatml",
            system=_TOOLS_FILES_SQL,
            user="Count active users in the analytics database without modifying any rows.",
            assistant_prefix='<tool_call>\n{"name": "',
        ),
    ),
    _make_probe(
        probe_id="KL-TS-03",
        stratum="tool_select",
        template_style="glm",
        interface="completions",
        description="GLM tool selection for doc search",
        prompt_text=_format_completion_prefix(
            style="glm",
            system=_TOOLS_WEATHER_CALENDAR,
            user="Find the deployment runbook in the internal docs.",
            assistant_prefix='<tool_call>{"name": "',
        ),
    ),
    _make_probe(
        probe_id="KL-TS-04",
        stratum="tool_select",
        template_style="glm",
        interface="completions",
        description="GLM tool selection for alert dispatch",
        prompt_text=_format_completion_prefix(
            style="glm",
            system=_TOOLS_FILES_SQL,
            user="Page #ops-oncall with a critical alert that disk usage hit 96%.",
            assistant_prefix='<tool_call>{"name": "',
        ),
    ),
    _make_probe(
        probe_id="KL-TS-05",
        stratum="tool_select",
        template_style="plain",
        interface="completions",
        description="Plain tool selection for calendar event",
        prompt_text=_format_completion_prefix(
            style="plain",
            system=_TOOLS_WEATHER_CALENDAR,
            user="Schedule a 30-minute design sync tomorrow at 10:00 UTC.",
            assistant_prefix='{"name": "',
        ),
    ),
    _make_probe(
        probe_id="KL-TS-06",
        stratum="tool_select",
        template_style="plain",
        interface="completions",
        description="Plain tool selection for file read",
        prompt_text=_format_completion_prefix(
            style="plain",
            system=_TOOLS_FILES_SQL,
            user="Inspect the first 40 lines of config/settings.toml.",
            assistant_prefix='{"name": "',
        ),
    ),
    # ------------------------------------------------------------------
    # Stratum 2: tool_args_schema (6 probes: 2 chatml, 2 glm, 2 plain)
    # ------------------------------------------------------------------
    _make_probe(
        probe_id="KL-AS-01",
        stratum="tool_args_schema",
        template_style="chatml",
        interface="completions",
        description="Predict required argument key after city in get_weather",
        prompt_text=_format_completion_prefix(
            style="chatml",
            system=_TOOLS_WEATHER_CALENDAR,
            user="What is the temperature in Berlin in fahrenheit?",
            assistant_prefix='{"name": "get_weather", "arguments": {"city": "Berlin", "',
        ),
    ),
    _make_probe(
        probe_id="KL-AS-02",
        stratum="tool_args_schema",
        template_style="chatml",
        interface="completions",
        description="Predict JSON object opening / next schema field in create_event",
        prompt_text=_format_completion_prefix(
            style="chatml",
            system=_TOOLS_WEATHER_CALENDAR,
            user="Create a 45 minute meeting titled Roadmap Review at 2026-06-01T14:00:00Z.",
            assistant_prefix='{"name": "create_event", "arguments": {"title": "Roadmap Review", "start_iso": "2026-06-01T14:00:00Z", "',
        ),
    ),
    _make_probe(
        probe_id="KL-AS-03",
        stratum="tool_args_schema",
        template_style="glm",
        interface="completions",
        description="GLM schema key prediction for run_sql read_only",
        prompt_text=_format_completion_prefix(
            style="glm",
            system=_TOOLS_FILES_SQL,
            user="Run SELECT count(*) FROM orders on prod_ro read-only.",
            assistant_prefix='{"name": "run_sql", "arguments": {"database": "prod_ro", "query": "SELECT count(*) FROM orders", "',
        ),
    ),
    _make_probe(
        probe_id="KL-AS-04",
        stratum="tool_args_schema",
        template_style="glm",
        interface="completions",
        description="GLM first argument key inside arguments object",
        prompt_text=_format_completion_prefix(
            style="glm",
            system=_TOOLS_WEATHER_CALENDAR,
            user="Search docs for rate limiter RFC with limit 5.",
            assistant_prefix='{"name": "search_docs", "arguments": {"',
        ),
    ),
    _make_probe(
        probe_id="KL-AS-05",
        stratum="tool_args_schema",
        template_style="plain",
        interface="completions",
        description="Plain JSON delimiter/closing brace after final argument",
        prompt_text=_format_completion_prefix(
            style="plain",
            system=_TOOLS_FILES_SQL,
            user="Read src/main.py starting from line 12.",
            assistant_prefix='{"name": "read_file", "arguments": {"path": "src/main.py", "start_line": 12',
        ),
    ),
    _make_probe(
        probe_id="KL-AS-06",
        stratum="tool_args_schema",
        template_style="plain",
        interface="completions",
        description="Plain schema key after severity in send_alert",
        prompt_text=_format_completion_prefix(
            style="plain",
            system=_TOOLS_FILES_SQL,
            user="Send a warning alert to #alerts saying latency spiked.",
            assistant_prefix='{"name": "send_alert", "arguments": {"channel": "#alerts", "severity": "warning", "',
        ),
    ),
    # ------------------------------------------------------------------
    # Stratum 3: tool_args_value (6 probes: 2 chatml, 2 glm, 2 plain)
    # ------------------------------------------------------------------
    _make_probe(
        probe_id="KL-AV-01",
        stratum="tool_args_value",
        template_style="chatml",
        interface="completions",
        description="Predict boolean value in run_sql read_only",
        prompt_text=_format_completion_prefix(
            style="chatml",
            system=_TOOLS_FILES_SQL,
            user="Query SELECT id FROM events on warehouse in read-only mode.",
            assistant_prefix='{"name": "run_sql", "arguments": {"database": "warehouse", "query": "SELECT id FROM events", "read_only": ',
        ),
    ),
    _make_probe(
        probe_id="KL-AV-02",
        stratum="tool_args_value",
        template_style="chatml",
        interface="completions",
        description="Predict enum unit string value in get_weather",
        prompt_text=_format_completion_prefix(
            style="chatml",
            system=_TOOLS_WEATHER_CALENDAR,
            user="Give me the weather in Seattle using fahrenheit.",
            assistant_prefix='{"name": "get_weather", "arguments": {"city": "Seattle", "unit": "',
        ),
    ),
    _make_probe(
        probe_id="KL-AV-03",
        stratum="tool_args_value",
        template_style="glm",
        interface="completions",
        description="Predict numeric integer duration_min in create_event",
        prompt_text=_format_completion_prefix(
            style="glm",
            system=_TOOLS_WEATHER_CALENDAR,
            user="Book a 60 minute triage call at 2026-07-10T09:00:00Z.",
            assistant_prefix='{"name": "create_event", "arguments": {"title": "Triage Call", "start_iso": "2026-07-10T09:00:00Z", "duration_min": ',
        ),
    ),
    _make_probe(
        probe_id="KL-AV-04",
        stratum="tool_args_value",
        template_style="glm",
        interface="completions",
        description="Predict severity value in send_alert",
        prompt_text=_format_completion_prefix(
            style="glm",
            system=_TOOLS_FILES_SQL,
            user="Emit a critical alert to #incidents: primary DB unreachable.",
            assistant_prefix='{"name": "send_alert", "arguments": {"channel": "#incidents", "severity": "',
        ),
    ),
    _make_probe(
        probe_id="KL-AV-05",
        stratum="tool_args_value",
        template_style="plain",
        interface="completions",
        description="Predict numeric limit argument in search_docs",
        prompt_text=_format_completion_prefix(
            style="plain",
            system=_TOOLS_WEATHER_CALENDAR,
            user="Search docs for 'kv cache' and return at most 25 results.",
            assistant_prefix='{"name": "search_docs", "arguments": {"query": "kv cache", "limit": ',
        ),
    ),
    _make_probe(
        probe_id="KL-AV-06",
        stratum="tool_args_value",
        template_style="plain",
        interface="completions",
        description="Predict start_line integer value in read_file",
        prompt_text=_format_completion_prefix(
            style="plain",
            system=_TOOLS_FILES_SQL,
            user="Read tests/conftest.py beginning at line 150.",
            assistant_prefix='{"name": "read_file", "arguments": {"path": "tests/conftest.py", "start_line": ',
        ),
    ),
    # ------------------------------------------------------------------
    # Stratum 4: reasoning (6 probes: 2 chatml, 2 glm, 2 plain)
    # ------------------------------------------------------------------
    _make_probe(
        probe_id="KL-RS-01",
        stratum="reasoning",
        template_style="chatml",
        interface="completions",
        description="Multi-step arithmetic intermediate deduction",
        prompt_text=_format_completion_prefix(
            style="chatml",
            system="Solve step by step carefully.",
            user="A cluster has 8 nodes with 8 GPUs each. 3 nodes are offline for maintenance. How many GPUs remain available?",
            assistant_prefix="<think>\nTotal nodes = 8, offline = 3, so remaining nodes = 8 - 3 = 5.\nEach node has 8 GPUs, so remaining GPUs = 5 * 8 = ",
        ),
    ),
    _make_probe(
        probe_id="KL-RS-02",
        stratum="reasoning",
        template_style="chatml",
        interface="completions",
        description="Boolean logic constraint satisfaction step",
        prompt_text=_format_completion_prefix(
            style="chatml",
            system="Reason carefully through the constraints.",
            user="If all P are Q, and no Q are R, can any P be R? Answer yes or no with a short proof.",
            assistant_prefix="<think>\n1. Every P is in Q.\n2. Q and R are disjoint.\n3. Therefore P and R must also be disjoint, so the answer is ",
        ),
    ),
    _make_probe(
        probe_id="KL-RS-03",
        stratum="reasoning",
        template_style="glm",
        interface="completions",
        description="GLM algorithmic time-complexity reasoning",
        prompt_text=_format_completion_prefix(
            style="glm",
            system="Analyze algorithm complexity step by step.",
            user="What is the worst-case time complexity of binary search on a sorted array of N items?",
            assistant_prefix="<think>\nEach comparison halves the remaining search interval from N to N/2, N/4, ..., 1. Therefore the number of steps is ",
        ),
    ),
    _make_probe(
        probe_id="KL-RS-04",
        stratum="reasoning",
        template_style="glm",
        interface="completions",
        description="GLM debugging off-by-one condition",
        prompt_text=_format_completion_prefix(
            style="glm",
            system="Debug the snippet step by step.",
            user="In Python, range(1, 5) produces how many integers and what is the last one?",
            assistant_prefix="<think>\nrange(1, 5) starts at 1 and stops before 5, yielding [1, 2, 3, 4]. That is 4 integers and the last one is ",
        ),
    ),
    _make_probe(
        probe_id="KL-RS-05",
        stratum="reasoning",
        template_style="plain",
        interface="completions",
        description="Plain unit-conversion step",
        prompt_text=_format_completion_prefix(
            style="plain",
            system="Show your calculation.",
            user="A model generates 120 tokens in 1.5 seconds. What is its throughput in tokens per second?",
            assistant_prefix="Throughput = 120 / 1.5 = ",
        ),
    ),
    _make_probe(
        probe_id="KL-RS-06",
        stratum="reasoning",
        template_style="plain",
        interface="completions",
        description="Plain probability complement reasoning",
        prompt_text=_format_completion_prefix(
            style="plain",
            system="Compute the exact probability.",
            user="If an independent check passes with probability 0.9, what is the probability that two independent checks both pass?",
            assistant_prefix="Since the checks are independent, P(both pass) = 0.9 * 0.9 = ",
        ),
    ),
    # ------------------------------------------------------------------
    # Stratum 5: prose (6 probes: 2 chatml, 2 glm, 2 plain)
    # ------------------------------------------------------------------
    _make_probe(
        probe_id="KL-PR-01",
        stratum="prose",
        template_style="chatml",
        interface="completions",
        description="Technical prose continuation (diffuse)",
        prompt_text=_format_completion_prefix(
            style="chatml",
            system="Write clear technical documentation.",
            user="Explain why consistent hashing helps distributed caches.",
            assistant_prefix="Consistent hashing reduces key movement when nodes join or leave a cluster because ",
        ),
    ),
    _make_probe(
        probe_id="KL-PR-02",
        stratum="prose",
        template_style="chatml",
        interface="completions",
        description="Narrative scene continuation (diffuse)",
        prompt_text=_format_completion_prefix(
            style="chatml",
            system="Continue the paragraph concisely.",
            user="Describe an engineer inspecting server racks late at night.",
            assistant_prefix="Under the cool blue glow of the status LEDs, she noticed one rack whose fans were ",
        ),
    ),
    _make_probe(
        probe_id="KL-PR-03",
        stratum="prose",
        template_style="glm",
        interface="completions",
        description="GLM technical summary prose",
        prompt_text=_format_completion_prefix(
            style="glm",
            system="Summarize clearly.",
            user="Why does KV-cache quantization affect long-context quality?",
            assistant_prefix="Quantizing the key and value tensors saves memory bandwidth, yet aggressive bit reductions can introduce ",
        ),
    ),
    _make_probe(
        probe_id="KL-PR-04",
        stratum="prose",
        template_style="glm",
        interface="completions",
        description="GLM incident postmortem prose",
        prompt_text=_format_completion_prefix(
            style="glm",
            system="Draft a concise incident summary.",
            user="Summarize a connection-pool leak fix.",
            assistant_prefix="Following the rollout of version 2.14.4, memory consumption stabilized and p99 latency ",
        ),
    ),
    _make_probe(
        probe_id="KL-PR-05",
        stratum="prose",
        template_style="plain",
        interface="completions",
        description="Plain encyclopedia-style continuation (diffuse)",
        prompt_text="The rotary position embedding mechanism encodes relative token distances by applying ",
    ),
    _make_probe(
        probe_id="KL-PR-06",
        stratum="prose",
        template_style="plain",
        interface="completions",
        description="Plain everyday prose continuation (diffuse)",
        prompt_text="When comparing two compilers on identical hardware, engineers usually begin by measuring ",
    ),
    # ------------------------------------------------------------------
    # Stratum 6: turn_start (6 probes via chat_turn_start)
    # ------------------------------------------------------------------
    _make_probe(
        probe_id="KL-TU-01",
        stratum="turn_start",
        template_style="chatml",
        interface="chat_turn_start",
        description="Direct binary yes/no turn start",
        prompt_text="chat_turn_start: Is 17 a prime number? Reply with Yes or No only.",
        messages=(
            ("system", "Answer directly with a single word: Yes or No."),
            ("user", "Is 17 a prime number?"),
        ),
    ),
    _make_probe(
        probe_id="KL-TU-02",
        stratum="turn_start",
        template_style="chatml",
        interface="chat_turn_start",
        description="JSON-only response turn start",
        prompt_text='chat_turn_start: Return JSON {"status": "ok"} with no markdown.',
        messages=(
            ("system", "Respond with raw JSON only, starting immediately with '{'."),
            ("user", "Return a status object with status set to ok."),
        ),
    ),
    _make_probe(
        probe_id="KL-TU-03",
        stratum="turn_start",
        template_style="glm",
        interface="chat_turn_start",
        description="Multi-turn context follow-up turn start",
        prompt_text="chat_turn_start: What port did we choose in the previous message?",
        messages=(
            ("system", "Be concise and accurate."),
            ("user", "We are binding the internal metrics service to port 9091."),
            ("assistant", "Got it, internal metrics will listen on port 9091."),
            ("user", "Which port number did we select? Reply with the number only."),
        ),
    ),
    _make_probe(
        probe_id="KL-TU-04",
        stratum="turn_start",
        template_style="glm",
        interface="chat_turn_start",
        description="Open-ended first-word turn start (diffuse)",
        prompt_text="chat_turn_start: Suggest a short project codename.",
        messages=(
            ("system", "You are a helpful assistant."),
            ("user", "Suggest one short, memorable codename for a fast caching proxy."),
        ),
    ),
    _make_probe(
        probe_id="KL-TU-05",
        stratum="turn_start",
        template_style="plain",
        interface="chat_turn_start",
        description="Classification label turn start",
        prompt_text="chat_turn_start: Classify sentiment Positive/Neutral/Negative.",
        messages=(
            (
                "system",
                "Classify the user's message as Positive, Neutral, or Negative. Output one word.",
            ),
            ("user", "The new release cut tail latency in half and fixed every crash."),
        ),
    ),
    _make_probe(
        probe_id="KL-TU-06",
        stratum="turn_start",
        template_style="plain",
        interface="chat_turn_start",
        description="Structured list turn start",
        prompt_text="chat_turn_start: List three HTTP status codes.",
        messages=(("user", "List three common HTTP 5xx status codes with brief explanations."),),
    ),
)


def _deterministic_depth_seed(seed: int, probe_id: str, depth: int) -> int:
    digest = hashlib.sha256(f"{seed}:{probe_id}:{depth}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _apply_cold_prefill_depth(
    probe: DriftProbeSpec,
    depth: int,
    *,
    seed: int,
) -> DriftProbeSpec:
    if depth < 0:
        raise ValueError(f"Cold-prefill depth must be non-negative, got {depth}")
    if depth == 0:
        return probe
    filler = build_haystack_text(depth, seed=_deterministic_depth_seed(seed, probe.probe_id, depth))
    if not filler:
        raise ValueError(f"Filler generation produced empty text for depth={depth}")
    probe_id = f"{probe.probe_id}@d{depth}"
    if probe.interface == "chat_turn_start":
        prefix_msgs: tuple[tuple[str, str], ...] = (
            ("user", f"Reference background log (do not summarize):\n{filler}"),
            ("assistant", "Understood. Ready for the next instruction."),
        )
        # Keep any existing system message first, then background context, then remaining messages.
        if probe.messages and probe.messages[0][0] == "system":
            new_messages = (probe.messages[0], *prefix_msgs, *probe.messages[1:])
        else:
            new_messages = (*prefix_msgs, *probe.messages)
        new_prompt_text = f"[depth={depth}]\n{filler}\n---\n{probe.prompt_text}"
        return _make_probe(
            probe_id=probe_id,
            stratum=probe.stratum,
            template_style=probe.template_style,  # type: ignore[arg-type]
            interface=probe.interface,
            prompt_text=new_prompt_text,
            messages=new_messages,
            depth=depth,
            description=f"{probe.description} (cold prefill ~{depth} tokens)",
        )

    new_prompt_text = f"[Background reference context]\n{filler}\n\n{probe.prompt_text}"
    return _make_probe(
        probe_id=probe_id,
        stratum=probe.stratum,
        template_style=probe.template_style,  # type: ignore[arg-type]
        interface=probe.interface,
        prompt_text=new_prompt_text,
        messages=probe.messages,
        depth=depth,
        description=f"{probe.description} (cold prefill ~{depth} tokens)",
    )


def build_kl_drift_probes(
    *,
    depths: Sequence[int] = (0,),
    strata: Sequence[str] | None = None,
    template_styles: Sequence[str] | None = None,
    seed: int = 42,
    max_context_tokens: int | None = None,
) -> tuple[DriftProbeSpec, ...]:
    """Return the deterministic KL drift probe suite for the requested filters and depths.

    Cold-prefill ``depths`` use :func:`tool_eval_bench.domain.filler.build_haystack_text`
    without silent shortening: if ``max_context_tokens`` is set and a requested
    depth meets or exceeds it, ``ValueError`` is raised explicitly.
    """
    if not depths:
        raise ValueError("depths must not be empty")
    for d in depths:
        if type(d) is not int or d < 0:
            raise ValueError(f"Each depth must be a non-negative integer, got {d!r}")
        if max_context_tokens is not None and d >= max_context_tokens:
            raise ValueError(
                f"Requested cold-prefill depth {d} does not fit context window "
                f"{max_context_tokens} (refusing silent shortening)"
            )

    selected = list(_BASE_PROBES)
    if strata is not None:
        valid = set(KL_DRIFT_STRATA)
        unknown = sorted(set(strata) - valid)
        if unknown:
            raise ValueError(f"Unknown KL drift strata: {unknown}. Valid: {list(KL_DRIFT_STRATA)}")
        wanted_strata = set(strata)
        selected = [p for p in selected if p.stratum in wanted_strata]

    if template_styles is not None:
        valid_styles = set(KL_DRIFT_TEMPLATE_STYLES)
        unknown_styles = sorted(set(template_styles) - valid_styles)
        if unknown_styles:
            raise ValueError(
                f"Unknown template styles: {unknown_styles}. Valid: {list(KL_DRIFT_TEMPLATE_STYLES)}"
            )
        wanted_styles = set(template_styles)
        selected = [p for p in selected if p.template_style in wanted_styles]

    if not selected:
        raise ValueError("No KL drift probes matched the selected filters")

    expanded: list[DriftProbeSpec] = []
    unique_depths = tuple(dict.fromkeys(depths))
    for depth in unique_depths:
        for base in selected:
            expanded.append(_apply_cold_prefill_depth(base, depth, seed=seed))
    return tuple(expanded)


def default_manifest_sha256() -> str:
    """Return the manifest SHA-256 for the default depth-0 curated probe suite."""
    return compute_probe_manifest_sha256(build_kl_drift_probes())
