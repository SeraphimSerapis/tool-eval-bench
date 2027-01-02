"""Tests for utils.tokenizers — offline tokenizer auto-detection."""

from __future__ import annotations

from pathlib import Path

import pytest

from tool_eval_bench.utils.tokenizers import (
    format_candidates,
    hf_cache_roots,
    iter_cached_repos,
    resolve_tokenizer,
    tokenizer_in_repo,
    tokenizer_near_path,
)

_USE_SHA = "<use-sha>"


def _make_repo(
    cache: Path,
    repo_id: str,
    *,
    sha: str = "abc123",
    ref: str | None = _USE_SHA,
    tokenizer: bool = True,
) -> Path:
    """Create a fake HF cache entry for ``repo_id``.

    ``ref`` defaults to ``sha``; pass None for no refs/main, or another value
    to simulate a dangling ref.
    """
    if ref is _USE_SHA:
        ref = sha
    repo_dir = cache / f"models--{repo_id.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / sha
    snapshot.mkdir(parents=True)
    if tokenizer:
        (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
    if ref is not None:
        (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
        (repo_dir / "refs" / "main").write_text(ref, encoding="utf-8")
    return repo_dir


@pytest.fixture
def hf_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated HF hub cache, with all other cache locations neutralised.

    HOME is redirected too, otherwise the developer's real
    ``~/.cache/huggingface/hub`` leaks into the scan.
    """
    cache = tmp_path / "hub"
    cache.mkdir()
    for var in ("HF_HOME", "TRANSFORMERS_CACHE", "HF_HUB_CACHE", "XDG_CACHE_HOME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(cache))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    return cache


# -- cache discovery --------------------------------------------------------


def test_hf_cache_roots_prefers_env(hf_cache: Path) -> None:
    assert hf_cache_roots()[0] == hf_cache


def test_hf_cache_roots_skips_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "nope"))
    assert all(root.is_dir() for root in hf_cache_roots())


def test_hf_cache_roots_deduplicates(hf_cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(hf_cache))
    assert hf_cache_roots().count(hf_cache) == 1


def test_iter_cached_repos_maps_repo_ids(hf_cache: Path) -> None:
    _make_repo(hf_cache, "Qwen/Qwen3.6-35B-A3B-FP8")
    _make_repo(hf_cache, "gpt2")
    (hf_cache / "not-a-repo").mkdir()

    repos = iter_cached_repos()

    assert set(repos) == {"Qwen/Qwen3.6-35B-A3B-FP8", "gpt2"}


# -- snapshot selection -----------------------------------------------------


def test_tokenizer_in_repo_follows_refs_main(hf_cache: Path) -> None:
    repo = _make_repo(hf_cache, "org/model", sha="pinned")
    other = repo / "snapshots" / "stale"
    other.mkdir()
    (other / "tokenizer.json").write_text("{}", encoding="utf-8")

    found = tokenizer_in_repo(repo)

    assert found is not None
    assert found.parent.name == "pinned"


def test_tokenizer_in_repo_falls_back_when_ref_missing(hf_cache: Path) -> None:
    repo = _make_repo(hf_cache, "org/model", sha="only", ref=None)
    assert tokenizer_in_repo(repo) == repo / "snapshots" / "only" / "tokenizer.json"


def test_tokenizer_in_repo_ignores_snapshot_without_tokenizer(hf_cache: Path) -> None:
    repo = _make_repo(hf_cache, "org/model", tokenizer=False)
    assert tokenizer_in_repo(repo) is None


def test_tokenizer_in_repo_handles_dangling_ref(hf_cache: Path) -> None:
    """A refs/main pointing at a snapshot without tokenizer.json still resolves."""
    repo = _make_repo(hf_cache, "org/model", sha="good", ref="gone")
    assert tokenizer_in_repo(repo) == repo / "snapshots" / "good" / "tokenizer.json"


# -- local paths ------------------------------------------------------------


def test_tokenizer_near_path_directory(tmp_path: Path) -> None:
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert tokenizer_near_path(str(tmp_path)) == tmp_path / "tokenizer.json"


def test_tokenizer_near_path_file_itself(tmp_path: Path) -> None:
    target = tmp_path / "tokenizer.json"
    target.write_text("{}", encoding="utf-8")
    assert tokenizer_near_path(str(target)) == target


def test_tokenizer_near_path_gguf_sibling(tmp_path: Path) -> None:
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    gguf = tmp_path / "model-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF")
    assert tokenizer_near_path(str(gguf)) == tmp_path / "tokenizer.json"


def test_tokenizer_near_path_missing(tmp_path: Path) -> None:
    assert tokenizer_near_path(str(tmp_path)) is None
    assert tokenizer_near_path("") is None


# -- resolution order -------------------------------------------------------


def test_explicit_wins(hf_cache: Path) -> None:
    _make_repo(hf_cache, "org/model")
    resolution = resolve_tokenizer("org/model", explicit="/custom/tokenizer.json")

    assert resolution.path == "/custom/tokenizer.json"
    assert resolution.source == "explicit"
    assert bool(resolution) is True


def test_exact_repo_id_from_hf_cache(hf_cache: Path) -> None:
    _make_repo(hf_cache, "Qwen/Qwen3.6-35B-A3B-FP8")

    resolution = resolve_tokenizer("Qwen/Qwen3.6-35B-A3B-FP8")

    assert resolution.source == "hf-cache"
    assert resolution.path is not None
    assert resolution.path.endswith("tokenizer.json")


def test_vllm_root_resolves_alias(hf_cache: Path) -> None:
    """The served alias is meaningless; /v1/models root carries the real id."""
    _make_repo(hf_cache, "Qwen/Qwen3.6-35B-A3B-FP8")

    resolution = resolve_tokenizer("my-model", model_root="Qwen/Qwen3.6-35B-A3B-FP8")

    assert resolution.source == "hf-cache"
    assert resolution.detail == "Qwen/Qwen3.6-35B-A3B-FP8"


def test_local_model_directory(tmp_path: Path, hf_cache: Path) -> None:
    model_dir = tmp_path / "models" / "Qwen3.6"
    model_dir.mkdir(parents=True)
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    resolution = resolve_tokenizer("qwen", model_root=str(model_dir))

    assert resolution.source == "model-path"
    assert resolution.path == str(model_dir / "tokenizer.json")


def test_alias_matches_single_cached_repo(hf_cache: Path) -> None:
    _make_repo(hf_cache, "Qwen/Qwen3.6-35B-A3B-FP8")
    _make_repo(hf_cache, "gpt2")

    resolution = resolve_tokenizer("qwen3.6-35b-a3b-fp8")

    assert resolution.source == "hf-cache-alias"
    assert resolution.detail == "Qwen/Qwen3.6-35B-A3B-FP8"


def test_ambiguous_alias_is_refused(hf_cache: Path) -> None:
    """A wrong-family tokenizer silently skews token counts — never guess."""
    _make_repo(hf_cache, "Intel/Qwen3.6-27B-int4-AutoRound")
    _make_repo(hf_cache, "unsloth/Qwen3.6-27B-int4-AutoRound")

    resolution = resolve_tokenizer("Qwen3.6-27B-int4-AutoRound")

    assert resolution.path is None


def test_llamacpp_model_path_fallback(tmp_path: Path, hf_cache: Path) -> None:
    gguf_dir = tmp_path / "gguf"
    gguf_dir.mkdir()
    (gguf_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    gguf = gguf_dir / "model.gguf"
    gguf.write_bytes(b"GGUF")

    resolution = resolve_tokenizer("unknown-alias", model_path=str(gguf))

    assert resolution.source == "model-path"
    assert resolution.path == str(gguf_dir / "tokenizer.json")


def test_unresolved_reports_candidates(hf_cache: Path) -> None:
    _make_repo(hf_cache, "gpt2")
    _make_repo(hf_cache, "deepseek-ai/DeepSeek-V4-Flash")

    resolution = resolve_tokenizer("totally-unrelated-name")

    assert resolution.path is None
    assert resolution.source == "none"
    assert bool(resolution) is False
    assert resolution.candidates == ["deepseek-ai/DeepSeek-V4-Flash", "gpt2"]


def test_empty_cache_resolves_to_nothing(hf_cache: Path) -> None:
    resolution = resolve_tokenizer("any-model")
    assert resolution.path is None
    assert resolution.candidates == []


# -- error-message rendering ------------------------------------------------


def test_format_candidates_lists_entries() -> None:
    assert format_candidates(["a/b", "c/d"]) == "  - a/b\n  - c/d"


def test_format_candidates_truncates() -> None:
    rendered = format_candidates([f"org/m{i}" for i in range(12)], limit=3)
    assert rendered.endswith("… and 9 more")


def test_format_candidates_empty() -> None:
    assert format_candidates([]) == ""


# -- CLI wiring -------------------------------------------------------------


def test_perf_helper_prefers_explicit_and_skips_probe(
    hf_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit --tokenizer short-circuits both the cache scan and /props."""
    from rich.console import Console

    from tool_eval_bench.cli import perf

    def _boom(*_a: object, **_kw: object) -> str | None:
        raise AssertionError("/props must not be probed when --tokenizer is given")

    monkeypatch.setattr(perf, "_probe_llamacpp_model_path", _boom)

    result = perf._resolve_benchy_tokenizer(
        Console(), "m", "m", "http://localhost:8000/v1", "/explicit/tokenizer.json"
    )

    assert result == "/explicit/tokenizer.json"


def test_perf_helper_finds_cached_tokenizer(
    hf_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    from tool_eval_bench.cli import perf

    _make_repo(hf_cache, "Qwen/Qwen3.6-35B-A3B-FP8")
    monkeypatch.setattr(perf, "_probe_llamacpp_model_path", lambda *_a, **_kw: None)
    console = Console(record=True, width=100)

    result = perf._resolve_benchy_tokenizer(
        console, "alias", "Qwen/Qwen3.6-35B-A3B-FP8", "http://localhost:8000/v1", None
    )

    assert result is not None
    assert result.endswith("tokenizer.json")
    assert "Qwen/Qwen3.6-35B-A3B-FP8" in console.export_text()


def test_perf_helper_falls_back_to_llamacpp_props(
    tmp_path: Path, hf_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing in the cache, /props.model_path is the last resort."""
    from rich.console import Console

    from tool_eval_bench.cli import perf
    from tool_eval_bench.utils.engine_probe import ProbeOutcomeCache

    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    seen: list[tuple[str, str | None, ProbeOutcomeCache | None]] = []
    cache = ProbeOutcomeCache()

    def _fake_probe(
        base_url: str,
        api_key: str | None = None,
        *,
        probe_cache: ProbeOutcomeCache | None = None,
    ) -> str | None:
        seen.append((base_url, api_key, probe_cache))
        return str(gguf)

    monkeypatch.setattr(perf, "_probe_llamacpp_model_path", _fake_probe)

    result = perf._resolve_benchy_tokenizer(
        Console(),
        "alias",
        "alias",
        "http://localhost:8080/v1",
        None,
        api_key="sk-secret",
        probe_cache=cache,
    )

    assert result == str(tmp_path / "tokenizer.json")
    assert seen == [("http://localhost:8080/v1", "sk-secret", cache)]


def test_perf_helper_returns_none_when_unresolved(
    hf_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    from tool_eval_bench.cli import perf

    monkeypatch.setattr(perf, "_probe_llamacpp_model_path", lambda *_a, **_kw: None)

    assert (
        perf._resolve_benchy_tokenizer(Console(), "m", "m", "http://localhost:8000/v1", None)
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "payload", "api_key", "expected"),
    [
        (200, {"model_path": "/models/m.gguf"}, "sk-test", "/models/m.gguf"),
        (
            200,
            {"default_generation_settings": {"model": "/models/m.gguf"}},
            None,
            "/models/m.gguf",
        ),
        (200, {}, None, None),
        (200, [], None, None),
        (401, {"error": "unauthorized"}, None, None),
    ],
)
async def test_probe_llamacpp_model_path(
    status_code: int,
    payload: object,
    api_key: str | None,
    expected: str | None,
) -> None:
    import httpx

    from tool_eval_bench.utils.engine_probe import (
        ProbeOutcomeCache,
        ProbeSession,
        probe_llamacpp_model_path,
    )

    seen: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("Authorization")))
        return httpx.Response(status_code, json=payload)

    cache = ProbeOutcomeCache()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        session = ProbeSession(client, "metadata", timeout=3.0, cache=cache)
        first = await probe_llamacpp_model_path(
            "http://localhost:8080/v1", api_key, session=session
        )
        # Second call with the same cache must reuse the cached outcome without another HTTP hit.
        second = await probe_llamacpp_model_path(
            "http://localhost:8080/v1", api_key, probe_cache=cache
        )

    assert first == expected
    assert second == expected
    expected_auth = f"Bearer {api_key}" if api_key else None
    assert seen == [("http://localhost:8080/props", expected_auth)]


@pytest.mark.asyncio
async def test_probe_llamacpp_model_path_swallows_errors_and_deep_json() -> None:
    import httpx

    from tool_eval_bench.utils.engine_probe import ProbeSession, probe_llamacpp_model_path

    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_handler)) as client:
        session = ProbeSession(client, "metadata", timeout=3.0)
        assert await probe_llamacpp_model_path("http://localhost:8080/v1", session=session) is None

    deep_json = "[" * 2000 + "]" * 2000

    def deep_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=deep_json)

    async with httpx.AsyncClient(transport=httpx.MockTransport(deep_handler)) as client:
        session = ProbeSession(client, "metadata", timeout=3.0)
        assert await probe_llamacpp_model_path("http://localhost:8080/v1", session=session) is None


def test_cli_probe_llamacpp_model_path_delegates(monkeypatch: pytest.MonkeyPatch) -> None:
    from tool_eval_bench.cli import perf
    from tool_eval_bench.utils.engine_probe import ProbeOutcomeCache

    captured: list[tuple[str, str | None, ProbeOutcomeCache | None]] = []

    async def fake_probe(
        base_url: str,
        api_key: str | None = None,
        *,
        probe_cache: ProbeOutcomeCache | None = None,
    ) -> str | None:
        captured.append((base_url, api_key, probe_cache))
        return "/models/auth.gguf"

    monkeypatch.setattr(perf, "probe_llamacpp_model_path", fake_probe)
    cache = ProbeOutcomeCache()
    assert (
        perf._probe_llamacpp_model_path("http://localhost:8080/v1", "sk-1", probe_cache=cache)
        == "/models/auth.gguf"
    )
    assert captured == [("http://localhost:8080/v1", "sk-1", cache)]


def test_tokenizer_helpers_handle_unknown_tilde_corrupt_ref_and_deep_json(tmp_path: Path) -> None:
    from tool_eval_bench.utils.tokenizers import extract_special_tokens

    assert tokenizer_near_path("~nonexistent_user_xyz_99999") is None
    assert extract_special_tokens("~nonexistent_user_xyz_99999") == frozenset()

    repo = tmp_path / "models--org--corrupt-ref"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_bytes(b"\xff\xfe\x00\x80")
    snap = repo / "snapshots" / "fallback"
    snap.mkdir(parents=True)
    (snap / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert tokenizer_in_repo(repo) == snap / "tokenizer.json"

    deep_dir = tmp_path / "deep"
    deep_dir.mkdir()
    (deep_dir / "tokenizer.json").write_text("[" * 10000 + "]" * 10000, encoding="utf-8")
    nested_list = "[" * 950 + '"<|im_end|>"' + "]" * 950
    (deep_dir / "special_tokens_map.json").write_text(
        '{"eos_token": ' + nested_list + "}", encoding="utf-8"
    )
    assert extract_special_tokens(deep_dir) == frozenset({"<|im_end|>"})


def test_iter_special_map_strings_handles_shared_dag_and_breaks_cycles() -> None:
    from tool_eval_bench.utils.tokenizers import _iter_special_map_strings

    shared = ["<|bos|>", {"content": "<|eos|>"}]
    assert _iter_special_map_strings([shared, shared]) == [
        "<|bos|>",
        "<|eos|>",
        "<|bos|>",
        "<|eos|>",
    ]

    cyclic: list[object] = ["<|im_start|>"]
    cyclic.append(cyclic)
    cyclic.append("<|im_end|>")
    assert _iter_special_map_strings(cyclic) == ["<|im_start|>", "<|im_end|>"]


@pytest.mark.parametrize(
    ("path", "source"),
    [
        ("/custom/tokenizer.json", "none"),
        (None, "explicit"),
        (None, "model-path"),
        (None, "hf-cache"),
        (None, "hf-cache-alias"),
    ],
)
def test_tokenizer_resolution_rejects_contradictory_path_and_source(
    path: str | None, source: str
) -> None:
    from tool_eval_bench.utils.tokenizers import TokenizerResolution

    with pytest.raises(ValueError, match="contradicts"):
        TokenizerResolution(path=path, source=source)  # type: ignore[arg-type]


def test_resolved_tokenizer_omits_candidates(tmp_path: Path, hf_cache: Path) -> None:
    _make_repo(hf_cache, "Qwen/Qwen3.6-35B-A3B-FP8")
    _make_repo(hf_cache, "gpt2")
    local_dir = tmp_path / "local"
    local_dir.mkdir()
    (local_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    assert resolve_tokenizer("m", model_root=str(local_dir)).candidates == []
    assert resolve_tokenizer("Qwen/Qwen3.6-35B-A3B-FP8").candidates == []
    assert resolve_tokenizer("qwen3.6-35b-a3b-fp8").candidates == []
    assert resolve_tokenizer("unknown", model_path=str(local_dir)).candidates == []


# -- streaming added_tokens extraction --------------------------------------


def test_extract_special_tokens_streams_multi_mb_tokenizer_without_full_parse(
    tmp_path: Path,
) -> None:
    import json
    import time

    from tool_eval_bench.utils.tokenizers import extract_special_tokens

    vocab = {f"tok_{i}": i for i in range(60_000)}
    vocab["added_tokens"] = 60_000
    vocab['"added_tokens": [{"id": 9, "content": "<|decoy|>", "special": true}]'] = 60_001
    vocab["{"] = 60_002
    vocab["}"] = 60_003
    vocab["\\"] = 60_004
    vocab['"'] = 60_005
    merges = [f"tok_{i} tok_{i + 1}" for i in range(60_000)]
    added = [
        {"id": 1, "content": "<|im_start|>", "special": True},
        {"id": 2, "content": "<|im_end|>", "special": True},
        {"id": 3, "content": '<|"|>', "special": True},
        {"id": 4, "content": "[TOOL_CALLS]", "special": True},
        {"id": 5, "content": "<|ignored_non_special|>", "special": False},
    ]
    expected = frozenset({"<|im_start|>", "<|im_end|>", '<|"|>', "[TOOL_CALLS]"})

    # Standard HuggingFace layout: added_tokens near prefix before multi-MB model.
    early_file = tmp_path / "early_tokenizer.json"
    early_file.write_text(
        json.dumps(
            {
                "version": "1.0",
                "truncation": None,
                "padding": None,
                "added_tokens": added,
                "normalizer": {"type": "Sequence", "normalizers": []},
                "model": {"type": "BPE", "vocab": vocab, "merges": merges},
            }
        ),
        encoding="utf-8",
    )
    assert early_file.stat().st_size > 2_000_000

    started = time.perf_counter()
    assert extract_special_tokens(early_file) == expected
    assert time.perf_counter() - started < 1.5

    # Reordered layout: multi-MB model containing decoy keys/strings comes BEFORE added_tokens.
    late_file = tmp_path / "late_tokenizer.json"
    late_file.write_text(
        json.dumps(
            {
                "version": "1.0",
                "model": {"type": "BPE", "vocab": vocab, "merges": merges},
                "added_tokens": added,
            }
        ),
        encoding="utf-8",
    )
    started = time.perf_counter()
    assert extract_special_tokens(late_file) == expected
    assert time.perf_counter() - started < 1.5


@pytest.mark.parametrize("chunk_size", [1, 7, 13, 65_536])
def test_load_added_tokens_handles_chunk_boundaries_escapes_and_nested_decoys(
    tmp_path: Path, chunk_size: int
) -> None:
    from tool_eval_bench.utils.tokenizers import _load_added_tokens

    payload = (
        '{\n\t"version": "1.0", '
        '"flag": true, '
        '"count": 12.5, '
        '"skip_str": "quote \\" and slash \\\\ and \\"added_tokens\\": []", '
        '"model": {"vocab": {"added_tokens": [{"content": "<|decoy|>", "special": true}], '
        '"braces": "{[}]", "esc": "a\\"b\\\\"}, "merges": ["a b", "c\\"d"]}, '
        '"\\u0061dded_tokens": ['
        '{"id": 1, "content": "<|\\"|>", "special": true}, '
        '{"id": 2, "content": "[TOOL_CALLS]", "special": true}'
        "]}"
    )
    tok = tmp_path / "tokenizer.json"
    tok.write_text(payload, encoding="utf-8")

    parsed = _load_added_tokens(tok, chunk_size=chunk_size)
    assert parsed == [
        {"id": 1, "content": '<|"|>', "special": True},
        {"id": 2, "content": "[TOOL_CALLS]", "special": True},
    ]


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"",
        b"   \n\t ",
        b"{}",
        b'{"version": "1.0"}',
        b'{"added_tokens": null}',
        b'{"added_tokens": {}}',
        b'{"added_tokens": [{"content": "<|im_end|>", "special": true}]} trailing',
        b'{"added_tokens": [{"content": "<|im_end|>", "special": true}]',
        b'{"added_tokens": [{"content": "<|im_end|>", "special": true}',
        b'{"added_tokens": ["unterminated',
        b'{"added_tokens": ["dangling\\',
        b'{"added_tokens": [bad]}',
        b'{"added_tokens": ' + b"[" * 10_000 + b"]" * 10_000 + b"}",
        b'{"unterminated_key',
        b'{"bad\\xescape": 1, "added_tokens": []}',
        b'{"version" "1.0", "added_tokens": []}',
        b'{"version":',
        b'{"version": "unterminated',
        b'{"version": "dangling\\',
        b'{"model": [1, 2}, "added_tokens": []}',
        b'{"model": [1, 2',
        b'{"model": ["unterminated',
        b'{"version": garbage, "added_tokens": []}',
        b'{"version": , "added_tokens": []}',
        b'{"version": 123',
        b'{"version": "1.0" "added_tokens": []}',
        b"\xff\xfe\x00\x80",
    ],
)
def test_load_added_tokens_rejects_malformed_or_missing_payloads_safely(
    tmp_path: Path, raw_bytes: bytes
) -> None:
    from tool_eval_bench.utils.tokenizers import _load_added_tokens

    tok = tmp_path / "bad_tokenizer.json"
    tok.write_bytes(raw_bytes)
    assert _load_added_tokens(tok, chunk_size=11) is None
