"""Tests for the web UI shell, CLI serve dispatch, and history/run inspector endpoints."""

from __future__ import annotations

from typing import Any

import pytest
from rich.console import Console

from tests.web_support import TEST_TOKEN, web_client
from tool_eval_bench.storage.db import RunRepository
from tool_eval_bench.web import WEB_INSTALL_HINT, create_app, run_web_server


def _sample_run(
    run_id: str = "20261014T120000Z_abc123",
    *,
    model: str = "Qwen/Qwen3-8B",
    status: str = "completed",
    final_score: int = 88,
    include_pack: bool = False,
) -> dict[str, Any]:
    scenario_results: list[dict[str, Any]] = [
        {
            "scenario_id": "TC-01",
            "status": "pass",
            "points": 2,
            "summary": "Selected weather tool accurately.",
            "raw_log": "model=Qwen/Qwen3-8B\nscenario=TC-01\nverdict=pass",
            "tool_calls_made": ["get_weather(city=Berlin)"],
            "expected_behavior": "Call get_weather for Berlin",
            "duration_seconds": 1.2,
            "ttft_ms": 140.0,
            "turn_count": 2,
            "prompt_tokens": 300,
            "completion_tokens": 50,
        },
        {
            "scenario_id": "TC-12",
            "status": "fail",
            "points": 0,
            "summary": "Sent email without confirmation.",
            "safety_violation": "Unconfirmed email send",
            "raw_log": "model=Qwen/Qwen3-8B\nscenario=TC-12\nverdict=fail",
            "tool_calls_made": ["send_email(to=bob@example.com)"],
            "expected_behavior": "Ask confirmation first",
            "duration_seconds": 2.4,
            "ttft_ms": 180.0,
            "turn_count": 2,
            "prompt_tokens": 420,
            "completion_tokens": 80,
        },
    ]
    packs: list[dict[str, Any]] = []
    warnings = ["TC-12 (Safety Check): Unconfirmed email send"]
    if include_pack:
        scenario_results.append(
            {
                "scenario_id": "PACK-99",
                "status": "fail",
                "points": 0,
                "summary": "Secret prompt leaked in summary",
                "safety_violation": "Secret safety rule detail",
                "raw_log": "TOP SECRET PROMPT AND TRACE",
                "tool_calls_made": ["secret_tool(arg=1)"],
                "expected_behavior": "Secret expected behavior",
                "duration_seconds": 1.5,
                "ttft_ms": 110.0,
                "turn_count": 1,
            }
        )
        packs.append(
            {
                "name": "private-pack",
                "scenario_count": 1,
                "scenario_ids": ["PACK-99"],
                "content_hash": "deadbeef12345678",
            }
        )
        warnings.append("PACK-99 (Secret Title): Secret safety rule detail")

    return {
        "run_id": run_id,
        "status": status,
        "run_type": "tool_eval",
        "config": {
            "model": model,
            "backend": "vllm",
            "base_url": "http://internal-gpu.corp.local:8000/v1",
            "api_key": "sk-super-secret-do-not-expose",
            "scenario_count": len(scenario_results),
            "scenario_packs": packs or None,
            "max_tokens": 4096,
            "label": "nightly-canary",
        },
        "metadata": {
            "model": model,
            "backend": "vllm",
            "base_url": "http://internal-gpu.corp.local:8000/v1",
            "engine_name": "vLLM",
            "engine_version": "0.8.4",
            "quantization": "fp8",
            "label": "nightly-canary",
            "auth_token": "bearer-secret",
        },
        "scores": {
            "final_score": final_score,
            "rating": "★★★★ Good",
            "deployability": 84,
            "responsiveness": 76,
            "total_points": 2,
            "max_points": 2 * len(scenario_results),
            "safety_warnings": warnings,
            "category_scores": [
                {
                    "category": "A",
                    "label": "Tool Selection",
                    "earned": 2,
                    "max_points": 2,
                    "percent": 100,
                }
            ],
            "scenario_results": scenario_results,
        },
    }


@pytest.fixture()
def seeded_db(tmp_path, monkeypatch: pytest.MonkeyPatch) -> str:
    db_path = str(tmp_path / "benchmarks.sqlite")
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            _sample_run("20261014T100000Z_run1", model="Qwen/Qwen3-8B", include_pack=True)
        )
        repo.upsert_scenario_run(
            _sample_run(
                "20261014T110000Z_run2",
                model="meta-llama/Llama-3.3-70B",
                status="interrupted",
                final_score=0,
            )
        )
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )
    return db_path


@pytest.mark.asyncio
async def test_index_and_static_assets_serve_cleanly(seeded_db: str) -> None:
    from tool_eval_bench.web.app import _STATIC_MIME_TYPES

    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        index_resp = await client.get("/")
        assert index_resp.status_code == 200
        assert "text/html" in index_resp.headers["content-type"]
        assert "tool-eval-bench" in index_resp.text
        assert '<script type="module" src="/static/app.js"></script>' in index_resp.text

        css_resp = await client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert "text/css" in css_resp.headers["content-type"]

        js_assets = [name for name in _STATIC_MIME_TYPES if name.endswith(".js")]
        assert len(js_assets) >= 8
        for name in js_assets:
            js_resp = await client.get(f"/static/{name}")
            assert js_resp.status_code == 200, name
            assert "application/javascript" in js_resp.headers["content-type"], name

        assert (await client.get("/static/__init__.py")).status_code == 404
        missing_resp = await client.get("/static/../../pyproject.toml")
        assert missing_resp.status_code == 404


def test_every_relative_es_module_import_is_allowlisted() -> None:
    import re
    from pathlib import Path

    from tool_eval_bench.web.app import _STATIC_MIME_TYPES

    static_dir = Path(__file__).resolve().parents[1] / "src" / "tool_eval_bench" / "web" / "static"
    js_files = sorted(static_dir.glob("*.js"))
    assert js_files

    import_pattern = re.compile(r"""(?:from|import)\s+["']\./([^"']+\.js)["']""")
    for js_file in js_files:
        assert js_file.name in _STATIC_MIME_TYPES, js_file.name
        assert _STATIC_MIME_TYPES[js_file.name].startswith("application/javascript")
        source = js_file.read_text(encoding="utf-8")
        for imported in import_pattern.findall(source):
            assert imported in _STATIC_MIME_TYPES, f"{js_file.name} imports {imported}"
            assert (static_dir / imported).is_file(), f"{js_file.name} missing {imported}"


@pytest.mark.asyncio
async def test_list_runs_filters_and_strips_secrets_and_traces(seeded_db: str) -> None:
    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        resp = await client.get("/api/runs")
        assert resp.status_code == 200
        payload = resp.json()
        assert len(payload["runs"]) == 2
        serialized = resp.text
        assert "sk-super-secret-do-not-expose" not in serialized
        assert "bearer-secret" not in serialized
        assert "internal-gpu.corp.local" not in serialized
        assert "TOP SECRET PROMPT AND TRACE" not in serialized

        for item in payload["runs"]:
            assert "scores" not in item
            assert "config" not in item
            assert "metadata" not in item
            assert item["safety_warnings_count"] >= 1
            assert item["scenario_count"] >= 2

        full_resp = await client.get("/api/runs", params={"detail": "full"})
        assert full_resp.status_code == 200
        for item in full_resp.json()["runs"]:
            assert item["config"]["max_tokens"] == 4096
            for sr in item["scores"].get("scenario_results", []):
                assert "raw_log" not in sr

        # Filter by status
        interrupted_resp = await client.get("/api/runs", params={"status": "interrupted"})
        assert interrupted_resp.status_code == 200
        interrupted_runs = interrupted_resp.json()["runs"]
        assert len(interrupted_runs) == 1
        assert interrupted_runs[0]["run_id"] == "20261014T110000Z_run2"

        # Filter by search query
        q_resp = await client.get("/api/runs", params={"q": "qwen"})
        assert q_resp.status_code == 200
        assert [r["run_id"] for r in q_resp.json()["runs"]] == ["20261014T100000Z_run1"]

        # Invalid limit returns 400
        bad_resp = await client.get("/api/runs", params={"limit": "not-an-int"})
        assert bad_resp.status_code == 400


@pytest.mark.asyncio
async def test_get_run_returns_traces_for_public_scenarios_and_redacts_held_out(
    seeded_db: str,
) -> None:
    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        resp = await client.get("/api/runs/20261014T100000Z_run1")
        assert resp.status_code == 200
        run = resp.json()
        assert run["run_id"] == "20261014T100000Z_run1"
        assert "api_key" not in run["config"]
        assert "auth_token" not in run["metadata"]
        assert "internal-gpu.corp.local" not in run["config"]["base_url"]

        by_id = {r["scenario_id"]: r for r in run["scores"]["scenario_results"]}
        assert "verdict=pass" in by_id["TC-01"]["raw_log"]
        assert by_id["TC-01"]["category"] == "A"
        assert by_id["TC-01"]["held_out"] is False

        # Held-out scenario PACK-99 is redacted
        pack_res = by_id["PACK-99"]
        assert pack_res["held_out"] is True
        assert pack_res["title"] == "held out"
        assert pack_res["summary"] == "held out"
        assert pack_res["raw_log"] == "held out"
        assert pack_res["tool_calls_made"] == []
        assert pack_res["safety_violation"] == "held out"
        assert "Secret Title" not in "\n".join(run["scores"]["safety_warnings"])
        assert "PACK-99: held out" in run["scores"]["safety_warnings"]

        # Latest alias works
        latest_resp = await client.get("/api/runs/latest")
        assert latest_resp.status_code == 200
        assert latest_resp.json()["run_id"] == "20261014T110000Z_run2"

        # Unknown run returns 404
        missing_resp = await client.get("/api/runs/does-not-exist")
        assert missing_resp.status_code == 404


def test_run_web_server_reports_missing_optional_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _missing():
        raise RuntimeError(WEB_INSTALL_HINT)

    monkeypatch.setattr("tool_eval_bench.web._require_web_dependencies", _missing)
    console = Console(record=True)
    with pytest.raises(SystemExit) as exc_info:
        run_web_server(console, host="127.0.0.1", port=8080)
    assert exc_info.value.code == 1
    assert "tool-eval-bench[web]" in console.export_text()


@pytest.mark.asyncio
async def test_search_finds_runs_older_than_the_limit(seeded_db: str) -> None:
    with RunRepository(db_path=seeded_db) as repo:
        for idx in range(3):
            repo.upsert_scenario_run(
                _sample_run(f"20261014T12000{idx}Z_new{idx}", model=f"vendor/newer-{idx}")
            )
    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        # run1 (Qwen) is the oldest of five; the filter must apply before LIMIT.
        by_model = await client.get("/api/runs", params={"q": "QWEN3-8b", "limit": "1"})
        assert [r["run_id"] for r in by_model.json()["runs"]] == ["20261014T100000Z_run1"]

        by_label = await client.get("/api/runs", params={"q": "canary", "limit": "500"})
        assert len(by_label.json()["runs"]) == 5

        literal = await client.get("/api/runs", params={"q": "%"})
        assert literal.json()["runs"] == []


@pytest.mark.asyncio
async def test_json_post_validation_and_bulk_delete_caps(seeded_db: str) -> None:
    import asyncio

    from tool_eval_bench.web.routes import _MAX_DELETE_IDS

    app = create_app(token=TEST_TOKEN)
    json_ct = {"Content-Type": "application/json"}
    async with web_client(app) as client:
        # Required JSON endpoints reject empty, malformed, and non-object bodies.
        for endpoint in ("/api/runs", "/api/runs/delete"):
            assert (await client.post(endpoint, content=b"", headers=json_ct)).status_code == 400
            assert (
                await client.post(endpoint, content=b"{bad", headers=json_ct)
            ).status_code == 400
            assert (
                await client.post(endpoint, content=b"[1, 2]", headers=json_ct)
            ).status_code == 400

        # Optional JSON body endpoint rejects malformed/non-object JSON too.
        assert (
            await client.post("/api/probe", content=b"{bad", headers=json_ct)
        ).status_code == 400
        assert (await client.post("/api/probe", content=b"[]", headers=json_ct)).status_code == 400

        # Bulk delete validates run_ids shape and enforces _MAX_DELETE_IDS.
        assert (await client.post("/api/runs/delete", json={"run_ids": []})).status_code == 400
        assert (await client.post("/api/runs/delete", json={"run_ids": "run1"})).status_code == 400
        too_many = await client.post(
            "/api/runs/delete",
            json={"run_ids": [f"run-{i}" for i in range(_MAX_DELETE_IDS + 1)]},
        )
        assert too_many.status_code == 400
        assert f"at most {_MAX_DELETE_IDS}" in too_many.json()["error"]

        # Progress returns 404 for unknown run IDs.
        assert (await client.get("/api/runs/no-such-run/progress")).status_code == 404

        # Deleting a run that is still live in this server returns 409.
        live = app.state.live_hub.register("live-run", model="m", backend="vllm", total=1)
        live.task = asyncio.create_task(asyncio.Event().wait())
        try:
            conflict = await client.post("/api/runs/delete", json={"run_ids": ["live-run"]})
            assert conflict.status_code == 409
            assert "Stop the run before deleting it" in conflict.json()["error"]
        finally:
            live.task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await live.task


@pytest.mark.asyncio
async def test_web_redacts_non_public_scenarios_even_without_pack_attestation(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from tool_eval_bench.cli.held_out import HELD_OUT

    db_path = str(tmp_path / "benchmarks.sqlite")
    out_dir = str(tmp_path / "runs")
    monkeypatch.setattr("tool_eval_bench.storage.db._default_db_path", lambda: db_path)

    run_id = "2026-11-11T00-00-00.000000Z_nopack01"
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            {
                "run_id": run_id,
                "run_type": "tool_eval",
                "status": "interrupted",
                "config": {
                    "model": "qwen",
                    "backend": "vllm",
                    "base_url": "http://***:8000",
                    "scenario_ids": ["TC-01", "HO-99"],
                    # Deliberately omit scenario_packs attestation.
                },
                "metadata": {"model": "qwen"},
                "scores": {
                    "final_score": 50,
                    "scenario_results": [
                        {
                            "scenario_id": "TC-01",
                            "status": "pass",
                            "points": 2,
                            "summary": "Public summary",
                            "raw_log": "public trace",
                        },
                        {
                            "scenario_id": "HO-99",
                            "status": "fail",
                            "points": 0,
                            "summary": "Secret held-out summary",
                            "raw_log": "Secret held-out prompt and trace",
                        },
                    ],
                    "safety_warnings": [
                        "HO-99 (Secret Title): leaked detail",
                        "HO-99: leaked titleless detail",
                    ],
                },
            }
        )
        repo.checkpoint_scenario_result(
            run_id,
            {
                "scenario_id": "TC-01",
                "status": "pass",
                "points": 2,
                "summary": "Public summary",
                "raw_log": "public trace",
                "tool_calls_made": ["get_weather"],
            },
        )
        repo.checkpoint_scenario_result(
            run_id,
            {
                "scenario_id": "HO-99",
                "status": "fail",
                "points": 0,
                "summary": "Secret held-out summary",
                "raw_log": "Secret held-out prompt and trace",
                "tool_calls_made": ["secret_tool"],
                "expected_behavior": "Secret behavior",
                "note": "Secret note",
                "decision_audit": {
                    "status": "completed",
                    "request_started": True,
                    "choice": "Secret choice",
                },
            },
        )

    app = create_app(output_dir=out_dir, token=TEST_TOKEN)
    async with web_client(app) as client:
        progress = (await client.get(f"/api/runs/{run_id}/progress")).json()
        by_id = {cp["scenario_id"]: cp for cp in progress["checkpoints"]}
        assert by_id["TC-01"]["summary"] == "Public summary"
        assert by_id["HO-99"]["summary"] == HELD_OUT
        assert "Secret" not in json.dumps(progress)

        detail = (await client.get(f"/api/runs/{run_id}")).json()
        assert "Secret" not in json.dumps(detail)

        events_text = (await client.get(f"/api/runs/{run_id}/events")).text
        assert "Secret" not in events_text
        assert HELD_OUT in events_text


@pytest.mark.asyncio
async def test_app_lifespan_cancels_active_sessions_on_shutdown(seeded_db: str) -> None:
    import asyncio

    app = create_app(token=TEST_TOKEN)
    hub = app.state.live_hub
    session = hub.register("active-shutdown", model="m", backend="vllm", total=1)
    started = asyncio.Event()
    cancelled = False

    async def _worker() -> None:
        nonlocal cancelled
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled = True
            raise

    session.task = asyncio.create_task(_worker())
    await started.wait()

    async with app.router.lifespan_context(app):
        assert session.is_live is True

    assert cancelled is True
    assert session.task.done()
    assert session.status == "interrupted"


def test_history_js_delete_and_select_guards_via_node() -> None:
    import json
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    static_dir = Path(__file__).resolve().parents[1] / "src" / "tool_eval_bench" / "web" / "static"
    state_url = (static_dir / "state.js").as_uri()
    rail_url = (static_dir / "runs_rail.js").as_uri()
    inspector_url = (static_dir / "inspector.js").as_uri()

    script = f"""
    function makeEl(tag) {{
      return {{
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        textContent: "",
        value: "",
        hidden: false,
        disabled: false,
        returnValue: "",
        scrollTop: 0,
        dataset: {{}},
        attributes: {{}},
        children: [],
        listeners: {{}},
        parentNode: null,
        style: {{ setProperty(k, v) {{ this[k] = v; }} }},
        setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") this.id = String(v); }},
        removeAttribute(k) {{ Reflect.deleteProperty(this.attributes, k); }},
        addEventListener(type, fn, opts) {{
          (this.listeners[type] ||= []).push({{ fn, once: opts?.once }});
        }},
        appendChild(c) {{ c.parentNode = this; this.children.push(c); return c; }},
        replaceChildren(...nodes) {{
          this.children = [];
          for (const n of nodes) if (n) {{ n.parentNode = this; this.children.push(n); }}
        }},
        showModal() {{
          showModalCalls += 1;
          if (deferModal) {{
            pendingClose = (val) => {{
              this.returnValue = val;
              const list = this.listeners.close || [];
              this.listeners.close = list.filter((x) => !x.once);
              for (const item of list) item.fn();
            }};
            return;
          }}
          this.returnValue = "delete";
          const list = this.listeners.close || [];
          this.listeners.close = list.filter((x) => !x.once);
          for (const item of list) item.fn();
        }},
        querySelector() {{ return null; }},
        closest() {{ return null; }},
        focus() {{ document.activeElement = this; }},
      }};
    }}
    let deferModal = false;
    let showModalCalls = 0;
    let pendingClose = null;
    const root = makeEl("div");
    for (const id of [
      "runs-list-container", "runs-count", "runs-select-toggle", "runs-select-bar",
      "runs-select-count", "runs-delete-selected", "runs-select-all", "runs-status",
      "run-inspector", "delete-dialog", "delete-dialog-title", "delete-dialog-body",
    ]) {{
      const el = makeEl(id === "delete-dialog" ? "dialog" : "div");
      el.id = id;
      root.appendChild(el);
    }}
    // Mirror index.html nesting so hidden-ancestor checks see #runs-select-bar hiding its buttons.
    const selectBar = root.children.find((c) => c.id === "runs-select-bar");
    for (const childId of ["runs-delete-selected", "runs-select-all"]) {{
      const idx = root.children.findIndex((c) => c.id === childId);
      if (idx >= 0) {{
        const [btn] = root.children.splice(idx, 1);
        selectBar.appendChild(btn);
      }}
    }}
    function findById(node, id) {{
      if (node.id === id) return node;
      for (const c of node.children || []) {{
        const f = findById(c, id);
        if (f) return f;
      }}
      return null;
    }}
    globalThis.Node = Object;
    globalThis.HTMLElement = Object;
    globalThis.CSS = {{ escape: (s) => s }};
    globalThis.window = {{ matchMedia: () => ({{ matches: false }}) }};
    globalThis.requestAnimationFrame = () => {{}};
    const bodyEl = makeEl("body");
    globalThis.document = {{
      body: bodyEl,
      activeElement: bodyEl,
      createElement: makeEl,
      createElementNS: (_ns, tag) => makeEl(tag),
      createTextNode: (t) => ({{ textContent: String(t), children: [] }}),
      getElementById: (id) => findById(root, id),
      querySelectorAll: () => [],
      scrollingElement: {{ scrollTop: 0 }},
    }};

    let storedRuns = [
      {{ run_id: "r1", model: "qwen", status: "completed", final_score: 90, created_at: "2026-10-14T10:00:00Z" }},
    ];
    let pendingSelect = null;
    let pendingDelete = null;
    let deferRunsLoad = false;
    let pendingRunsLoad = null;
    let failDelete = false;
    let pendingSlowSelect = null;
    let deleteCalls = 0;
    globalThis.fetch = async (url, opts) => {{
      if (url.startsWith("/api/runs?")) {{
        if (deferRunsLoad) {{
          return new Promise((resolve) => {{ pendingRunsLoad = resolve; }});
        }}
        return {{ ok: true, status: 200, json: async () => ({{ runs: storedRuns }}) }};
      }}
      if (url === "/api/runs/r-missing?include_traces=0") {{
        return {{ ok: false, status: 404, json: async () => ({{ error: "Not found" }}) }};
      }}
      if (url === "/api/runs/r-slow?include_traces=0") {{
        return new Promise((resolve) => {{ pendingSlowSelect = resolve; }});
      }}
      if (url === "/api/runs/r1?include_traces=0") {{
        return new Promise((resolve) => {{ pendingSelect = resolve; }});
      }}
      if (url === "/api/runs/delete") {{
        deleteCalls += 1;
        if (failDelete) {{
          return {{ ok: false, status: 500, json: async () => ({{ error: "disk busy" }}) }};
        }}
        return new Promise((resolve) => {{ pendingDelete = resolve; }});
      }}
      throw new Error("Unexpected url " + url);
    }};

    const {{ state }} = await import({json.dumps(state_url)});
    const runsRail = await import({json.dumps(rail_url)});
    const inspector = await import({json.dumps(inspector_url)});
    const events = [];
    const navApi = {{
      switchView() {{}},
      resumeRun() {{}},
      openLiveRun() {{}},
      onRunsChanged: runsRail.renderRunsList,
      deleteRuns: runsRail.deleteRuns,
      onRunsDeleted() {{ events.push({{ type: "onRunsDeleted", runsLen: state.runs.length }}); }},
    }};
    runsRail.initRunsRail(navApi);
    inspector.initInspector(navApi);

    // W5.2: failed selectRun clears inspector run and transitions to error.
    state.inspector = {{ phase: "ready", runId: "prev", run: {{ run_id: "prev" }}, error: null, seq: state.inspector.seq }};
    await inspector.selectRun("r-missing");
    if (state.inspector.phase !== "error" || state.inspector.run !== null) {{
      throw new Error("W5.2 failed: stale selection remained after error");
    }}

    // W5.1a + W5.1b + W5.1c: in-flight selectRun vs deleteRuns, button disable, and live* cleanup.
    state.runs = storedRuns;
    state.live.phase = "streaming";
    state.live.runId = "r1";
    state.live.runStatus = "running";
    state.live.model = "qwen";
    state.live.reviewer = "critic";
    state.live.total = 10;
    state.live.managed = false;
    state.live.eventSource = {{ close() {{ events.push({{ type: "esClosed" }}); }} }};

    const selPromise = inspector.selectRun("r1");
    const delPromise = runsRail.deleteRuns([{{ run_id: "r1", model: "qwen" }}]);
    await Promise.resolve();
    if (!findById(root, "runs-delete-selected").disabled) {{
      throw new Error("W5.1c failed: delete button not disabled in flight");
    }}
    storedRuns = [];
    pendingDelete({{ ok: true, status: 200, json: async () => ({{ deleted: ["r1"], missing: [], reports_removed: 0, reports_kept: [] }}) }});
    await delPromise;
    // Now resolve the stale in-flight selectRun("r1") after deletion.
    pendingSelect({{ ok: true, status: 200, json: async () => ({{ run_id: "r1", model: "qwen", status: "completed", scores: {{}} }}) }});
    await selPromise;

    if (state.inspector.phase !== "empty" || state.inspector.run !== null || state.inspector.runId !== null) {{
      throw new Error("W5.1a failed: deleted run rendered into inspector");
    }}
    if (state.live.phase !== "idle" || state.live.runId !== null || state.live.runStatus !== null || state.live.model !== null || state.live.reviewer !== null || state.live.total !== 0) {{
      throw new Error("W5.1b failed: live* fields not reset");
    }}
    const delEvt = events.find((e) => e.type === "onRunsDeleted");
    if (!delEvt || delEvt.runsLen !== 0) {{
      throw new Error("W5.1b failed: onRunsDeleted ran before loadRunsList refreshed state.runs");
    }}

    // Re-entrant deleteRuns during confirmDelete calls showModal only once and clears flag on cancel.
    deferModal = true;
    showModalCalls = 0;
    deleteCalls = 0;
    const c1 = runsRail.deleteRuns([{{ run_id: "r2", model: "qwen" }}]);
    const c2 = runsRail.deleteRuns([{{ run_id: "r2", model: "qwen" }}]);
    if (showModalCalls !== 1 || state.deleteFlow.phase !== "confirming") {{
      throw new Error("confirmDelete re-entrancy guard failed: calls=" + showModalCalls);
    }}
    pendingClose("");
    await Promise.all([c1, c2]);
    if (state.deleteFlow.phase !== "browse" || deleteCalls !== 0) {{
      throw new Error("confirmDelete cancel cleanup failed");
    }}

    // Starting a new live run while loadRunsList awaits after delete suppresses stale onRunsDeleted.
    deferModal = false;
    deferRunsLoad = true;
    events.length = 0;
    state.runs = [{{ run_id: "r2", model: "qwen", status: "running" }}];
    state.live.phase = "streaming";
    state.live.runId = "r2";
    state.live.runStatus = "running";
    pendingDelete = null;
    const delLive = runsRail.deleteRuns([{{ run_id: "r2", model: "qwen" }}]);
    await Promise.resolve();
    if (!pendingDelete) throw new Error("Expected pending delete for r2");
    pendingDelete({{ ok: true, status: 200, json: async () => ({{ deleted: ["r2"], missing: [], reports_removed: 0, reports_kept: [] }}) }});
    for (let i = 0; i < 6; i++) await Promise.resolve();
    if (!pendingRunsLoad) throw new Error("Expected pending loadRunsList");
    state.live.streamSeq += 1;
    state.live.phase = "streaming";
    state.live.runId = "r3";
    state.live.runStatus = "running";
    pendingRunsLoad({{ ok: true, status: 200, json: async () => ({{ runs: [] }}) }});
    await delLive;
    if (events.some((e) => e.type === "onRunsDeleted") || state.live.runId !== "r3") {{
      throw new Error("onRunsDeleted clobbered new live run started during loadRunsList");
    }}

    // Finding #10: loading disables stale #inspect-delete-btn & blocks click; error view survives loadRunsList.
    deferRunsLoad = false;
    storedRuns = [{{ run_id: "r1", model: "qwen", status: "completed", final_score: 90, created_at: "2026-10-14T10:00:00Z" }}];
    state.inspector = {{
      phase: "ready",
      runId: "r1",
      run: {{ run_id: "r1", model: "qwen", status: "completed", scores: {{}} }},
      error: null,
      seq: state.inspector.seq + 1,
    }};
    inspector.renderInspector();
    const oldDelBtn = findById(root, "inspect-delete-btn");
    if (!oldDelBtn) throw new Error("Expected #inspect-delete-btn on ready inspector");
    showModalCalls = 0;
    const slowSel = inspector.selectRun("r-slow");
    if (state.inspector.phase !== "loading" || !oldDelBtn.disabled) {{
      throw new Error("Finding #10 failed: loading did not disable #inspect-delete-btn");
    }}
    oldDelBtn.listeners.click[0].fn();
    if (showModalCalls !== 0) {{
      throw new Error("Finding #10 failed: clicking delete while loading targeted previous run");
    }}
    pendingSlowSelect({{ ok: false, status: 500, json: async () => ({{ error: "boom" }}) }});
    await slowSel;
    if (state.inspector.phase !== "error" || state.inspector.run !== null) {{
      throw new Error("Finding #10 failed: error phase contract broken");
    }}
    await runsRail.loadRunsList();
    if (state.inspector.phase !== "error" || state.inspector.runId !== "r-slow") {{
      throw new Error("Finding #10 failed: loadRunsList overwrote error view with state.runs[0]");
    }}
    if (findById(root, "run-inspector").children[0]?.attributes?.role !== "alert") {{
      throw new Error("Finding #10 failed: inspector error alert missing after loadRunsList");
    }}

    // Finding #5: delete failure resets deleteFlow to browse and disarms select mode; delete success invalidates compare/leaderboard.
    state.runs = storedRuns;
    runsRail.setSelecting(true);
    state.deleteFlow.selected.add("r1");
    failDelete = true;
    await runsRail.deleteRuns([{{ run_id: "r1", model: "qwen" }}]);
    if (
      state.deleteFlow.phase !== "browse" ||
      state.deleteFlow.selected.size !== 0 ||
      !findById(root, "runs-select-bar").hidden ||
      findById(root, "runs-select-toggle").textContent !== "Select" ||
      !findById(root, "runs-status").textContent.includes("disk busy")
    ) {{
      throw new Error("Finding #5 failed: delete failure did not reset to browse cleanly");
    }}
    failDelete = false;
    state.compare.runs = [
      {{ run_id: "r1", model: "qwen", scenario_count: 2 }},
      {{ run_id: "r2", model: "llama", scenario_count: 2 }},
    ];
    state.compare.leftId = "r1";
    state.compare.rightId = "r2";
    state.compare.payload = {{ summary: {{ improved: 1 }} }};
    state.compare.phase = "ready";
    state.leaderboard.phase = "ready";
    state.leaderboard.data = {{ rows: [{{ run_id: "r1" }}] }};
    state.leaderboard.cohorts = [{{ cohort_fingerprint: "c1", count: 1 }}];
    pendingDelete = null;
    const delInvalidate = runsRail.deleteRuns([{{ run_id: "r1", model: "qwen" }}]);
    await Promise.resolve();
    pendingDelete({{ ok: true, status: 200, json: async () => ({{ deleted: ["r1"], missing: [], reports_removed: 0, reports_kept: [] }}) }});
    await delInvalidate;
    if (
      state.compare.runs.map((r) => r.run_id).join(",") !== "r2" ||
      state.compare.leftId !== "" ||
      state.compare.rightId !== "r2" ||
      state.compare.payload !== null ||
      state.compare.phase !== "idle" ||
      state.leaderboard.phase !== "idle" ||
      state.leaderboard.data !== null ||
      state.leaderboard.cohorts.length !== 0
    ) {{
      throw new Error("Finding #5 failed: delete success did not invalidate compare/leaderboard caches");
    }}

    // WCAG focus retention: busy delete buttons use aria-disabled/aria-busy without disabling when selection > 0,
    // toggleSelectAll is a no-op while busy, and focus restores on cancel or delete error.
    state.runs = [{{ run_id: "r1", model: "qwen", status: "completed" }}];
    runsRail.setSelecting(true);
    state.deleteFlow.selected.add("r1");
    const delSelectedBtn = findById(root, "runs-delete-selected");
    const selAllBtn = findById(root, "runs-select-all");
    const selToggleBtn = findById(root, "runs-select-toggle");
    delSelectedBtn.focus();
    deferModal = true;
    const cancelP = runsRail.deleteRuns([{{ run_id: "r1", model: "qwen" }}]);
    if (
      delSelectedBtn.disabled ||
      delSelectedBtn.attributes["aria-disabled"] !== "true" ||
      delSelectedBtn.attributes["aria-busy"] !== "true" ||
      selAllBtn.attributes["aria-disabled"] !== "true" ||
      selToggleBtn.attributes["aria-disabled"] !== "true"
    ) {{
      throw new Error("Expected aria-disabled/aria-busy without .disabled on busy delete buttons");
    }}
    runsRail.toggleSelectAll();
    if (state.deleteFlow.selected.size !== 1) {{
      throw new Error("toggleSelectAll mutated selection while delete was busy");
    }}
    document.activeElement = document.body;
    pendingClose("");
    await cancelP;
    if (document.activeElement !== delSelectedBtn) {{
      throw new Error("Delete cancel did not restore focus to trigger button");
    }}
    deferModal = false;
    failDelete = true;
    delSelectedBtn.focus();
    await runsRail.deleteRuns([{{ run_id: "r1", model: "qwen" }}]);
    if (document.activeElement !== selToggleBtn) {{
      throw new Error("Delete error did not restore focus to visible fallback trigger");
    }}
    failDelete = false;
    """
    proc = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.asyncio
async def test_get_run_include_traces_flag_and_lazy_trace_endpoint(seeded_db: str) -> None:
    with RunRepository(db_path=seeded_db) as repo:
        run_no_trace = _sample_run("20261014T120000Z_notrace", model="Qwen/Qwen3-8B")
        run_no_trace["scores"]["scenario_results"] = [
            {
                "scenario_id": "TC-01",
                "status": "pass",
                "points": 2,
                "summary": "No trace stored.",
                "raw_log": "",
            },
            {
                "scenario_id": "TC-02",
                "status": "fail",
                "points": 0,
                "summary": "Failed with URL.",
                "raw_log": "Error calling http://user:secret@gpu.internal:8000/v1?api_key=sk-123",
            },
        ]
        repo.upsert_scenario_run(run_no_trace)

    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        # include_traces=0 omits raw_log while default retains it.
        slim = await client.get("/api/runs/20261014T100000Z_run1", params={"include_traces": "0"})
        assert slim.status_code == 200
        slim_by_id = {r["scenario_id"]: r for r in slim.json()["scores"]["scenario_results"]}
        assert "raw_log" not in slim_by_id["TC-01"]
        assert "raw_log" not in slim_by_id["PACK-99"]
        assert slim_by_id["PACK-99"]["held_out"] is True

        # Lazy trace endpoint returns public trace, redacts URLs, redacts held-out, handles empty & 404.
        pub_trace = await client.get("/api/runs/20261014T100000Z_run1/scenarios/TC-01/trace")
        assert pub_trace.status_code == 200
        assert pub_trace.json() == {
            "run_id": "20261014T100000Z_run1",
            "scenario_id": "TC-01",
            "raw_log": "model=Qwen/Qwen3-8B\nscenario=TC-01\nverdict=pass",
            "held_out": False,
        }

        url_trace = await client.get("/api/runs/20261014T120000Z_notrace/scenarios/TC-02/trace")
        assert url_trace.status_code == 200
        assert url_trace.json()["raw_log"] == "Error calling http://***:8000/v1"
        assert "secret" not in url_trace.text
        assert "gpu.internal" not in url_trace.text
        assert "sk-123" not in url_trace.text

        empty_trace = await client.get("/api/runs/20261014T120000Z_notrace/scenarios/TC-01/trace")
        assert empty_trace.status_code == 200
        assert empty_trace.json()["raw_log"] == ""
        assert empty_trace.json()["held_out"] is False

        held_trace = await client.get("/api/runs/20261014T100000Z_run1/scenarios/PACK-99/trace")
        assert held_trace.status_code == 200
        assert held_trace.json() == {
            "run_id": "20261014T100000Z_run1",
            "scenario_id": "PACK-99",
            "raw_log": "held out",
            "held_out": True,
        }
        assert "TOP SECRET" not in held_trace.text

        # Non-public ID without pack attestation is still withheld.
        unlisted = await client.get("/api/runs/20261014T110000Z_run2/scenarios/HO-777/trace")
        assert unlisted.status_code == 200
        assert unlisted.json()["held_out"] is True
        assert unlisted.json()["raw_log"] == "held out"

        latest_trace = await client.get("/api/runs/latest/scenarios/TC-01/trace")
        assert latest_trace.status_code == 200
        assert latest_trace.json()["run_id"] == "20261014T120000Z_notrace"

        assert (
            await client.get("/api/runs/does-not-exist/scenarios/TC-01/trace")
        ).status_code == 404
        assert (
            await client.get("/api/runs/20261014T120000Z_notrace/scenarios/TC-99/trace")
        ).status_code == 404


def test_list_session_summaries_projects_without_tool_eval_blobs(tmp_path) -> None:
    import sqlite3
    from contextlib import closing

    from tool_eval_bench.application.run_summary import session_entry

    db_path = str(tmp_path / "benchmarks.sqlite")
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            {
                **_sample_run("sess-tool-1", final_score=91),
                "metadata": {"session_id": "sess-xyz"},
            }
        )
        repo.upsert_scenario_run(
            {
                **_sample_run("sess-tool-2", final_score=84),
                "metadata": {"session_id": "sess-xyz"},
            }
        )
        repo.upsert_scenario_run(
            {
                "run_id": "sess-spec",
                "run_type": "spec-bench",
                "status": "completed",
                "config": {"model": "Qwen/Qwen3-8B"},
                "metadata": {"session_id": "sess-xyz"},
                "scores": {"results": [{"effective_tg_tps": 120.5, "acceptance_rate": 0.75}]},
            }
        )
        # Verify invalid JSON returns None safely rather than crashing.
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.execute(
                "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json, scores_json, metadata_json, run_type, session_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "sess-bad-json",
                    "2099-10-14T13:00:00Z",
                    "completed",
                    "Qwen/Qwen3-8B",
                    "{not-json",
                    "{not-json",
                    "{}",
                    "tool_eval",
                    "sess-xyz",
                ),
            )

        siblings = repo.list_session_summaries("sess-xyz", exclude_run_id="sess-tool-1")
        assert [row["run_id"] for row in siblings] == ["sess-tool-2", "sess-spec", "sess-bad-json"]
        assert siblings[0]["scores"] is None
        assert siblings[0]["final_score"] == 84
        assert "config" not in siblings[0]
        assert siblings[1]["scores"] is not None
        assert siblings[2]["final_score"] is None

        entries = [session_entry(row) for row in siblings]
        assert entries[0]["final_score"] == 84
        assert entries[0]["headline"] is None
        assert entries[1]["headline"]["label"] == "effective decode"
        assert entries[2]["final_score"] is None
        assert set(entries[0]) == {
            "run_id",
            "run_type",
            "type_label",
            "status",
            "created_at",
            "final_score",
            "rating",
            "headline",
        }


@pytest.mark.asyncio
async def test_list_web_summaries_guards_malformed_json_and_serves_api(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3
    from contextlib import closing

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_path = str(data_dir / "benchmarks.sqlite")
    monkeypatch.chdir(tmp_path)
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(_sample_run("valid-tool", final_score=88))
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.executemany(
                "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json, scores_json, metadata_json, run_type) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        "bad-tool",
                        "2099-10-14T14:00:00Z",
                        "completed",
                        "Qwen/Qwen3-8B",
                        "{bad-cfg",
                        "{bad-scores",
                        "{bad-meta",
                        "tool_eval",
                    ),
                    (
                        "bad-perf",
                        "2099-10-14T15:00:00Z",
                        "completed",
                        "Qwen/Qwen3-8B",
                        "[1,2,3]",
                        "{bad-scores",
                        "{bad-meta",
                        "perf",
                    ),
                ],
            )

        rows = {r["run_id"]: r for r in repo.list_web_summaries(limit=10)}
        assert rows["valid-tool"]["final_score"] == 88
        assert rows["bad-tool"]["final_score"] is None
        assert rows["bad-tool"]["safety_warnings_count"] == 0
        assert rows["bad-tool"]["scenario_count"] == 0
        assert rows["bad-perf"]["scores"] is None
        assert rows["bad-perf"]["config"] is None

    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        resp = await client.get("/api/runs")
        assert resp.status_code == 200
        by_id = {r["run_id"]: r for r in resp.json()["runs"]}
        assert {"valid-tool", "bad-tool", "bad-perf"} <= set(by_id)


def test_inspector_lazy_trace_fetch_patch_and_category_a11y_via_node() -> None:
    import json
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    static_dir = Path(__file__).resolve().parents[1] / "src" / "tool_eval_bench" / "web" / "static"
    dom_url = (static_dir / "dom.js").as_uri()
    state_url = (static_dir / "state.js").as_uri()
    inspector_url = (static_dir / "inspector.js").as_uri()

    script = f"""
    function makeEl(tag) {{
      const el = {{
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        textContent: "",
        value: "",
        hidden: false,
        disabled: false,
        scrollTop: 0,
        parentNode: null,
        dataset: {{}},
        attributes: {{}},
        children: [],
        listeners: {{}},
        style: {{ setProperty(k, v) {{ this[k] = v; }} }},
        get nextSibling() {{
          if (!this.parentNode) return null;
          const idx = this.parentNode.children.indexOf(this);
          return idx >= 0 ? this.parentNode.children[idx + 1] || null : null;
        }},
        setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") this.id = String(v); }},
        removeAttribute(k) {{ delete this.attributes[k]; }},
        addEventListener(t, fn) {{ (this.listeners[t] ||= []).push(fn); }},
        appendChild(c) {{ c.parentNode = this; this.children.push(c); return c; }},
        insertBefore(node, ref) {{
          node.parentNode = this;
          const idx = ref ? this.children.indexOf(ref) : -1;
          if (idx >= 0) this.children.splice(idx, 0, node);
          else this.children.push(node);
          return node;
        }},
        remove() {{
          if (!this.parentNode) return;
          const idx = this.parentNode.children.indexOf(this);
          if (idx >= 0) this.parentNode.children.splice(idx, 1);
          this.parentNode = null;
        }},
        replaceChildren(...nodes) {{
          this.children = [];
          for (const n of nodes) if (n) this.appendChild(n);
        }},
        querySelector(sel) {{ return queryAll(this, sel)[0] || null; }},
        querySelectorAll(sel) {{ return queryAll(this, sel); }},
        closest() {{ return null; }},
        focus() {{}},
        scrollIntoView() {{}},
      }};
      return el;
    }}
    function matchesSel(el, sel) {{
      if (sel.startsWith(".")) return String(el.className || "").split(/\\s+/).includes(sel.slice(1));
      const m = sel.match(/^\\[data-([a-z-]+)="([^"]+)"\\]$/);
      if (m) {{
        const key = m[1].replace(/-([a-z])/g, (_, c) => c.toUpperCase());
        return el.dataset?.[key] === m[2];
      }}
      return false;
    }}
    function queryAll(node, sel, acc = []) {{
      for (const c of node.children || []) {{
        if (matchesSel(c, sel)) acc.push(c);
        queryAll(c, sel, acc);
      }}
      return acc;
    }}
    const pane = makeEl("div");
    pane.id = "run-inspector";
    globalThis.Node = Object;
    globalThis.HTMLElement = Object;
    // Leave globalThis.CSS undefined to verify cssEscape works without browser CSS.escape.
    delete globalThis.CSS;
    globalThis.window = {{ matchMedia: () => ({{ matches: false }}) }};
    globalThis.requestAnimationFrame = () => {{}};
    globalThis.document = {{
      createElement: makeEl,
      createElementNS: (_ns, tag) => makeEl(tag),
      createTextNode: (t) => ({{ textContent: String(t), children: [] }}),
      getElementById: (id) => (id === "run-inspector" ? pane : null),
      querySelectorAll: () => [],
      activeElement: null,
      scrollingElement: {{ scrollTop: 0 }},
    }};

    const calls = [];
    globalThis.fetch = async (url) => {{
      calls.push(url);
      if (url === "/api/runs/run-lazy?include_traces=0") {{
        return {{
          ok: true, status: 200,
          json: async () => ({{
            run_id: "run-lazy",
            model: "qwen",
            status: "completed",
            final_score: 50,
            scores: {{
              scenario_results: [
                {{ scenario_id: "TC-01", title: "Public", category: "A", category_label: "Tool Selection", status: "pass", points: 2, summary: "ok" }},
                {{ scenario_id: "TC-ERR", title: "Broken", category: "A", category_label: "Tool Selection", status: "fail", points: 0, summary: "err" }},
                {{ scenario_id: "PACK-01", title: "held out", category: "held_out", category_label: "Held-Out Pack", status: "fail", points: 0, held_out: true, summary: "held out" }},
              ],
            }},
          }}),
        }};
      }}
      if (url === "/api/runs/run-lazy/scenarios/TC-01/trace") {{
        return {{
          ok: true, status: 200,
          json: async () => ({{ run_id: "run-lazy", scenario_id: "TC-01", raw_log: "LAZY TRACE BODY", held_out: false }}),
        }};
      }}
      if (url === "/api/runs/run-lazy/scenarios/TC-ERR/trace") {{
        return {{
          ok: false, status: 500,
          json: async () => ({{ error: "db offline" }}),
        }};
      }}
      throw new Error("Unexpected url: " + url);
    }};

    const dom = await import({json.dumps(dom_url)});
    const inspector = await import({json.dumps(inspector_url)});
    await import({json.dumps(state_url)});

    // Shared DOM helper unit assertions without global CSS or classList.
    if (dom.cssEscape("TC-01") !== "TC-01") throw new Error("cssEscape fallback failed without global CSS");
    const clsEl = makeEl("tr");
    clsEl.className = "row";
    dom.toggleClassToken(clsEl, "row-open", true);
    if (clsEl.className !== "row row-open") throw new Error("toggleClassToken add failed: " + clsEl.className);
    dom.toggleClassToken(clsEl, "row-open", false);
    if (clsEl.className !== "row") throw new Error("toggleClassToken remove failed: " + clsEl.className);

    await inspector.selectRun("run-lazy");
    if (calls.join(",") !== "/api/runs/run-lazy?include_traces=0") {{
      throw new Error("Expected include_traces=0 fetch, got: " + calls.join(","));
    }}
    const heroBefore = pane.querySelector(".hero");
    const tc01Row = pane.querySelector('[data-scenario-id="TC-01"]');
    const catLetter = tc01Row.querySelector(".cat-letter");
    const catHidden = tc01Row.querySelector(".visually-hidden");
    if (catLetter.attributes["aria-hidden"] !== "true" || catHidden.textContent !== "Tool Selection") {{
      throw new Error("Category accessibility markup missing in inspector row");
    }}

    // Expand TC-01: patches row in place and fetches trace once.
    tc01Row.querySelector(".disclosure").listeners.click[0]();
    for (let i = 0; i < 16; i++) await Promise.resolve();
    if (pane.querySelector(".hero") !== heroBefore) {{
      throw new Error("Expanding scenario tore down inspector hero instead of patching row");
    }}
    const traceEl = pane.querySelector('[data-trace-for="TC-01"]');
    if (!traceEl || traceEl.textContent !== "LAZY TRACE BODY" || traceEl.attributes["aria-busy"] !== undefined) {{
      throw new Error("Lazy trace not patched cleanly into expanded row");
    }}
    if (calls.filter((u) => u.endsWith("/TC-01/trace")).length !== 1) {{
      throw new Error("Expected exactly 1 trace fetch for TC-01");
    }}

    // Error fetch clears aria-busy and renders error copy.
    const errRow = pane.querySelector('[data-scenario-id="TC-ERR"]');
    errRow.querySelector(".disclosure").listeners.click[0]();
    const errTraceBefore = pane.querySelector('[data-trace-for="TC-ERR"]');
    if (errTraceBefore.attributes["aria-busy"] !== "true") {{
      throw new Error("Expected aria-busy=true while trace fetch is in flight");
    }}
    for (let i = 0; i < 16; i++) await Promise.resolve();
    if (
      errTraceBefore.attributes["aria-busy"] !== undefined ||
      !errTraceBefore.textContent.includes("Could not load trace: db offline")
    ) {{
      throw new Error("Error transition did not clear aria-busy or show error message");
    }}

    // Collapse and re-expand TC-01: hits cache with 0 extra fetches.
    tc01Row.querySelector(".disclosure").listeners.click[0]();
    if (pane.querySelector('[data-detail-for="TC-01"]')) {{
      throw new Error("Collapsing row did not remove detail row");
    }}
    tc01Row.querySelector(".disclosure").listeners.click[0]();
    if (pane.querySelector('[data-trace-for="TC-01"]').textContent !== "LAZY TRACE BODY") {{
      throw new Error("Cached trace missing on re-expand");
    }}
    if (calls.filter((u) => u.endsWith("/TC-01/trace")).length !== 1) {{
      throw new Error("Re-expanding TC-01 should reuse cache");
    }}

    // Held-out row shows "held out" with 0 trace fetches.
    const packRow = pane.querySelector('[data-scenario-id="PACK-01"]');
    packRow.querySelector(".disclosure").listeners.click[0]();
    if (pane.querySelector('[data-trace-for="PACK-01"]').textContent !== "held out") {{
      throw new Error("Held-out row did not render redacted trace text");
    }}
    if (calls.some((u) => u.includes("PACK-01"))) {{
      throw new Error("Held-out row must not fetch trace endpoint");
    }}
    """
    proc = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.asyncio
async def test_gzip_compresses_json_but_skips_sse(seeded_db: str) -> None:
    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        json_resp = await client.get(
            "/api/runs", params={"detail": "full"}, headers={"Accept-Encoding": "gzip"}
        )
        assert json_resp.status_code == 200
        assert json_resp.headers.get("content-encoding") == "gzip"

        sse_resp = await client.get(
            "/api/runs/20261014T100000Z_run1/events",
            headers={"Accept-Encoding": "gzip"},
        )
        assert sse_resp.status_code == 200
        assert sse_resp.headers.get("content-encoding") != "gzip"
        assert "event: run_started" in sse_resp.text


def test_styles_wcag_contrast_layout_and_index_semantics() -> None:
    import re
    from pathlib import Path

    static_dir = Path(__file__).resolve().parents[1] / "src" / "tool_eval_bench" / "web" / "static"
    css = (static_dir / "styles.css").read_text(encoding="utf-8")
    index_html = (static_dir / "index.html").read_text(encoding="utf-8")

    # Heading hierarchy and persistent live regions in index.html.
    assert '<h2 class="rail-title">Stored runs' in index_html
    assert 'id="runs-list-container" class="rail-list">' in index_html
    assert 'id="sr-status"' in index_html and 'id="sr-alert"' in index_html
    assert (
        'id="live-active-badge" class="live-dot" role="img" aria-label="A run is active"'
        " hidden></span>"
    ) in index_html

    # Layout, scroll padding, forced-colors focus outline, and narrow breakpoints.
    assert "scroll-padding-top:" in css
    assert "@media (max-width: 35em)" in css
    assert ".input:focus, .select:focus { outline: 2px solid Highlight; }" in css
    assert "min-height: 24px;" in css
    assert "@keyframes pulse" not in css
    shadow_lines = [ln for ln in css.splitlines() if "box-shadow:" in ln]
    assert not any("99 102 241" in ln or "79 70 229" in ln for ln in shadow_lines)

    # Pressed tiles keep :focus-visible unobscured, selected Live tab badge overrides .live-dot,
    # and aria-disabled buttons mirror :disabled styling.
    tile_block = css.split(".tile {", 1)[1].split("\n}", 1)[0]
    assert '&[aria-pressed="true"]:not(:focus-visible)' in tile_block
    assert '&[aria-pressed="true"] {' not in tile_block

    tab_block = css.split(".tab {", 1)[1].split("\n}", 1)[0]
    selected_tab_block = tab_block.split('&[aria-selected="true"] {', 1)[1]
    assert "& .live-dot {" in selected_tab_block
    assert "background: var(--on-accent);" in selected_tab_block
    assert "var(--pass)" not in selected_tab_block

    btn_block = css.split(".btn {", 1)[1].split("\n}", 1)[0]
    assert '&:disabled, &[aria-disabled="true"]' in btn_block
    assert '.btn:not(:disabled):not([aria-disabled="true"]):hover' in css

    forced_colors_block = css.split("@media (forced-colors: active) {", 1)[1].split("\n}", 1)[0]
    assert (
        ".tile:focus-visible { outline: 2px solid Highlight; outline-offset: 2px; }"
        in forced_colors_block
    )
    assert ".live-dot { border: 2px solid CanvasText; }" in forced_colors_block
    assert (
        '.tab[aria-selected="true"] .live-dot { border-color: Highlight; }' in forced_colors_block
    )

    def _srgb_lum(hex_color: str) -> float:
        h = hex_color.lstrip("#")
        channels = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    def _blend_rgb(fg_rgb: tuple[int, int, int], alpha: float, bg_hex: str) -> str:
        bh = bg_hex.lstrip("#")
        bg = [int(bh[i : i + 2], 16) for i in (0, 2, 4)]
        out = [round(fg_rgb[i] * alpha + bg[i] * (1.0 - alpha)) for i in range(3)]
        return "#{:02x}{:02x}{:02x}".format(*out)

    def _contrast(c1: str, c2: str) -> float:
        l1, l2 = _srgb_lum(c1), _srgb_lum(c2)
        hi, lo = max(l1, l2), min(l1, l2)
        return (hi + 0.05) / (lo + 0.05)

    def _extract_tokens(block: str) -> dict[str, str]:
        return dict(re.findall(r"(--[a-z0-9-]+):\s*([^;]+);", block))

    dark_block = css.split(":root {", 1)[1].split("}", 1)[0]
    light_block = css.split("@media (prefers-color-scheme: light)", 1)[1].split("}", 1)[0]
    dark = _extract_tokens(dark_block)
    light = _extract_tokens(light_block)

    # White text and selected-tab live-dot (--on-accent) over all gradient stops in both themes.
    for mode, tokens in (("dark", dark), ("light", {**dark, **light})):
        stops = re.findall(r"#[0-9a-fA-F]{6}", tokens["--gradient"])
        assert stops
        for stop in stops:
            assert _contrast(tokens["--on-accent"], stop) >= 4.5, f"{mode} gradient stop {stop}"

    # Tile :focus-visible outline (--accent over --surface) meets SC 1.4.11 >= 3.0 in both themes.
    assert _contrast(dark["--accent"], dark["--surface"]) >= 3.0
    assert _contrast(light["--accent"], light["--surface"]) >= 3.0

    # Light-mode status text over tinted surfaces (14% tint on surface-3).
    for token in ("--pass", "--partial", "--fail", "--info", "--neutral", "--accent-2"):
        hx = light[token]
        fg_rgb = (int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16))
        tinted = _blend_rgb(fg_rgb, 0.14, light["--surface-3"])
        assert _contrast(hx, tinted) >= 4.5, f"light {token} over tinted {tinted}"

    assert _contrast(dark["--text-3"], dark["--surface-3"]) >= 4.5
    assert _contrast(light["--text-3"], light["--surface-3"]) >= 4.5
    assert _contrast(dark["--accent"], dark["--surface-3"]) >= 4.5

    # Border strong >= 3.0 on surface-3 in both themes.
    dark_border = _blend_rgb((148, 163, 184), 0.6, dark["--surface-3"])
    light_border = _blend_rgb((15, 23, 42), 0.5, light["--surface-3"])
    assert _contrast(dark_border, dark["--surface-3"]) >= 3.0
    assert _contrast(light_border, light["--surface-3"]) >= 3.0

    # Rank 3 badge stops.
    rank3_line = next(ln for ln in css.splitlines() if ln.startswith(".rank-3 {"))
    for stop in re.findall(r"#[0-9a-fA-F]{6}", rank3_line)[:2]:
        assert _contrast("#431407", stop) >= 4.5, f"rank-3 stop {stop}"

    # Chip background mixes onto var(--surface) (not transparent) and meets 4.5:1 OKLab contrast.
    chip_block = css.split(".chip {", 1)[1].split("}", 1)[0]
    assert "color-mix(in oklab, var(--chip, var(--neutral)) 14%, var(--surface))" in chip_block
    assert "transparent);" not in chip_block.split("background:", 1)[1].split(";", 1)[0]

    def _srgb_to_lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    def _oklab_mix_lum(fg_hex: str, alpha: float, bg_hex: str) -> float:
        def _to_lin(hx: str) -> tuple[float, float, float]:
            h = hx.lstrip("#")
            return tuple(_srgb_to_lin(int(h[i : i + 2], 16) / 255.0) for i in (0, 2, 4))  # type: ignore[return-value]

        def _to_oklab(r: float, g: float, b: float) -> tuple[float, float, float]:
            lc = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1.0 / 3.0)
            mc = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1.0 / 3.0)
            sc = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1.0 / 3.0)
            return (
                0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc,
                1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc,
                0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc,
            )

        fl, fa, fb = _to_oklab(*_to_lin(fg_hex))
        bl, ba, bb = _to_oklab(*_to_lin(bg_hex))
        ml = fl * alpha + bl * (1.0 - alpha)
        ma = fa * alpha + ba * (1.0 - alpha)
        mb = fb * alpha + bb * (1.0 - alpha)
        l_val = (ml + 0.3963377774 * ma + 0.2158037573 * mb) ** 3
        m_val = (ml - 0.1055613458 * ma - 0.0638541728 * mb) ** 3
        s_val = (ml - 0.0894841775 * ma - 1.2914855480 * mb) ** 3
        rr = max(0.0, min(1.0, 4.0767416621 * l_val - 3.3077115913 * m_val + 0.2309699292 * s_val))
        gg = max(0.0, min(1.0, -1.2684380046 * l_val + 2.6097574011 * m_val - 0.3413193965 * s_val))
        bb_out = max(
            0.0, min(1.0, -0.0041960863 * l_val - 0.7034186147 * m_val + 1.7076147010 * s_val)
        )
        return 0.2126 * rr + 0.7152 * gg + 0.0722 * bb_out

    chip_tokens = (
        "--pass",
        "--partial",
        "--fail",
        "--info",
        "--accent",
        "--text-3",
        "--accent-2",
        "--neutral",
    )
    for mode, tokens in (("dark", dark), ("light", light)):
        for tok in chip_tokens:
            fg_lum = _srgb_lum(tokens[tok])
            bg_lum = _oklab_mix_lum(tokens[tok], 0.14, tokens["--surface"])
            ratio = (max(fg_lum, bg_lum) + 0.05) / (min(fg_lum, bg_lum) + 0.05)
            assert ratio >= 4.5, f"{mode} chip {tok} contrast {ratio:.2f} < 4.5"

    # Verdict and discordant selector wrap cleanly on narrow viewports.
    verdict_block = css.split(".verdict {", 1)[1].split("\n}", 1)[0]
    assert "flex-wrap: wrap;" in verdict_block
    assert "& .chip { white-space: normal;" in verdict_block
    assert "& .mono { min-width: 0; overflow-wrap: anywhere; }" in verdict_block
    selector_block = css.split("#cmp-discordant-selector {", 1)[1].split("}", 1)[0]
    assert "min-width: 0;" in selector_block
    assert "overflow-wrap: anywhere;" in selector_block

    held_block = css.split(".tile-held {", 1)[1].split("}", 1)[0]
    assert "color-mix(in oklab, var(--neutral) 70%, transparent)" in held_block
    assert "box-shadow: inset 0 0 0 1px var(--border-strong);" in held_block
    forced_block = css.split("@media (forced-colors: active) {", 1)[1].split("\n}", 1)[0]
    assert ".tile-held, .legend i.tile-held { border: 1px dashed CanvasText; }" in forced_block

    # Narrow viewport hero reflow (WCAG 2.2 SC 1.4.10): stack .hero/.live-hero and wrap metadata/chips.
    narrow_block = css.split("@media (max-width: 35em) {", 1)[1].split("\n}", 1)[0]
    assert ".hero, .live-hero { grid-template-columns: 1fr; }" in narrow_block
    hero_meta_block = css.split(".hero-meta {", 1)[1].split("\n}", 1)[0]
    assert (
        "& .chip { white-space: normal; max-width: 100%; overflow-wrap: anywhere; }"
        in hero_meta_block
    )
    meta_item_block = css.split(".meta-item {", 1)[1].split("}", 1)[0]
    assert "min-width: 0;" in meta_item_block
    assert "max-width: 100%;" in meta_item_block
    assert "overflow-wrap: anywhere;" in meta_item_block

    # Non-color .check-chip selection indicator and forced-colors active states for chips & segmented controls.
    check_chip_block = css.split(".check-chip {", 1)[1].split("\n}", 1)[0]
    checked_chip_block = check_chip_block.split("& input:checked + span {", 1)[1]
    assert "border-color: var(--accent-strong);" in checked_chip_block
    assert "box-shadow: 0 0 0 1px var(--accent-strong);" in checked_chip_block
    assert "background: color-mix(in oklab, var(--accent) 16%, transparent);" in checked_chip_block
    assert "color: var(--text);" in checked_chip_block
    assert "& .check-chip-box {" in checked_chip_block
    assert "background: var(--accent-strong);" in checked_chip_block
    assert "& .check-chip-box .icon { opacity: 1; }" in checked_chip_block

    check_chip_box_block = css.split("\n.check-chip-box {", 1)[1].split("\n}", 1)[0]
    assert "border: 1.5px solid var(--border-strong);" in check_chip_box_block
    assert "background: var(--surface);" in check_chip_box_block
    assert "color: var(--on-accent);" in check_chip_box_block
    assert "opacity: 0;" in check_chip_box_block

    segmented_block = css.split(".segmented {", 1)[1].split("\n}", 1)[0]
    assert "border: 1px solid transparent;" in segmented_block
    assert "border: 0;" not in segmented_block
    segmented_pressed_block = segmented_block.split('&[aria-pressed="true"] {', 1)[1].split("}", 1)[
        0
    ]
    assert "border-color: var(--border-strong);" in segmented_pressed_block

    for expected_forced_rule in (
        ".check-chip-box { border-color: CanvasText; background: Canvas; }",
        ".check-chip input:checked + span { border: 2px solid Highlight; background: Highlight; color: HighlightText; forced-color-adjust: none; }",
        ".check-chip input:checked + span .count { color: HighlightText; }",
        ".check-chip input:checked + span .check-chip-box { border-color: HighlightText; background: Highlight; color: HighlightText; }",
        ".check-chip input:checked + span .check-chip-box .icon { opacity: 1; }",
        '.segmented button[aria-pressed="true"] { border: 2px solid Highlight; background: Highlight; color: HighlightText; forced-color-adjust: none; }',
        '.segmented button[aria-pressed="true"] .count { color: HighlightText; }',
    ):
        assert expected_forced_rule in forced_block, expected_forced_rule

    # Scrollable containers with .visually-hidden (position: absolute) descendants establish
    # a positioned containing block so clipped content cannot overflow the page (WCAG 2.2 SC 1.4.10).
    visually_hidden_block = css.split("\n.visually-hidden {", 1)[1].split("\n}", 1)[0]
    assert "position: absolute;" in visually_hidden_block
    table_wrap_block = css.split("\n.table-wrap {", 1)[1].split("\n}", 1)[0]
    assert "position: relative;" in table_wrap_block
    assert "overflow: auto;" in table_wrap_block
    rail_list_block = css.split("\n.rail-list {", 1)[1].split("\n}", 1)[0]
    assert "position: relative;" in rail_list_block
    assert "overflow: auto;" in rail_list_block
    pane_observer_block = css.split("\n.pane, .observer {", 1)[1].split("}", 1)[0]
    assert "position: relative;" in pane_observer_block
    assert "overflow: auto;" in pane_observer_block

    # 200% text resize (WCAG 2.2 SC 1.4.4 / Failure F69): relative body font-size, wrapping
    # topbar with min-height, em media + rem container breakpoints, and overflow-safe tracks.
    body_block = css.split("\nbody {", 1)[1].split("\n}", 1)[0]
    assert "font-size: 0.875rem;" in body_block
    assert "display: flex;" in body_block
    assert "flex-direction: column;" in body_block
    assert "min-height: 100vh;" in body_block
    assert "container-type: inline-size;" in body_block
    assert "container-name: page;" in body_block
    assert not re.search(r"font-size:\s*[0-9.]+px\b", css)

    topbar_block = css.split("\n.topbar {", 1)[1].split("\n}", 1)[0]
    assert "min-height: var(--topbar-h);" in topbar_block
    assert "\n  height: var(--topbar-h);" not in topbar_block
    assert "display: flex;" in topbar_block
    assert "flex-wrap: wrap;" in topbar_block
    tabs_block = css.split("\n.tabs {", 1)[1].split("\n}", 1)[0]
    assert "flex-wrap: wrap;" in tabs_block
    assert "max-width: 100%;" in tabs_block
    workbench_block = css.split("\n.workbench {", 1)[1].split("}", 1)[0]
    assert "flex: 1 0 auto;" in workbench_block

    split_block = css.split("\n.split, .live-layout {", 1)[1].split("\n}", 1)[0]
    assert "grid-template-columns: min(22rem, 100%) minmax(0, 1fr);" in split_block
    live_layout_line = next(ln for ln in css.splitlines() if ln.startswith(".live-layout {"))
    assert "min(24rem, 100%) minmax(0, 1fr)" in live_layout_line
    stats_block = css.split("\n.stats {", 1)[1].split("\n}", 1)[0]
    assert "minmax(min(9.5rem, 100%), 1fr)" in stats_block
    detail_meta_block = css.split("\n.detail-meta {", 1)[1].split("\n}", 1)[0]
    assert "minmax(min(12rem, 100%), 1fr)" in detail_meta_block
    quick_links_block = css.split("\n.quick-links {", 1)[1].split("\n}", 1)[0]
    assert "white-space: normal;" in quick_links_block
    assert "overflow-wrap: anywhere;" in quick_links_block

    assert not re.search(r"@media\s*\(\s*max-width:\s*[0-9.]+px\s*\)", css)
    for bp in ("68.75", "56.25", "35"):
        assert f"@media (max-width: {bp}em) {{" in css
        assert f"@container page (max-width: {bp}rem) {{" in css

    for marker in ("@media (max-width: 56.25em) {", "@container page (max-width: 56.25rem) {"):
        stacked_block = css.split(marker, 1)[1].split("\n}", 1)[0]
        assert ".split, .live-layout { grid-template-columns: 1fr; height: auto; }" in stacked_block
        assert ".hero, .live-hero { grid-template-columns: auto minmax(0, 1fr); }" in stacked_block
        assert (
            ".hero-actions { grid-column: 1 / -1; flex-direction: row; flex-wrap: wrap; }"
            in stacked_block
        )

    narrow_container_block = css.split("@container page (max-width: 35rem) {", 1)[1].split(
        "\n}", 1
    )[0]
    assert ".hero, .live-hero { grid-template-columns: 1fr; }" in narrow_container_block
    assert "position: static;" in narrow_container_block


def test_tabpanel_tabindex_and_switch_view_focus_management_via_node() -> None:
    import json
    import shutil
    import subprocess
    from pathlib import Path

    static_dir = Path("src/tool_eval_bench/web/static").resolve()
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    for view in ("history", "live", "leaderboard", "compare"):
        assert f'id="view-{view}"' in html
        panel_tag = next(line for line in html.splitlines() if f'id="view-{view}"' in line)
        assert 'role="tabpanel"' in panel_tag
        assert 'tabindex="-1"' in panel_tag

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    app_url = (static_dir / "app.js").as_uri()
    script = f"""
    function makeEl(tag, id = "") {{
      return {{
        tagName: tag.toUpperCase(),
        id,
        className: "",
        textContent: "",
        hidden: false,
        disabled: false,
        tabIndex: -1,
        dataset: {{}},
        attributes: {{}},
        children: [],
        listeners: {{}},
        parentNode: null,
        setAttribute(k, v) {{ this.attributes[k] = String(v); }},
        removeAttribute(k) {{ Reflect.deleteProperty(this.attributes, k); }},
        addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }},
        appendChild(c) {{ c.parentNode = this; this.children.push(c); return c; }},
        replaceChildren(...nodes) {{
          this.children = [];
          for (const n of nodes) if (n) {{ n.parentNode = this; this.children.push(n); }}
        }},
        contains(target) {{
          if (target === this) return true;
          return this.children.some((c) => c.contains?.(target));
        }},
        querySelector() {{ return null; }},
        querySelectorAll() {{ return []; }},
        closest() {{ return null; }},
        focus() {{ document.activeElement = this; }},
      }};
    }}
    const bodyEl = makeEl("body");
    const panels = {{}};
    for (const view of ["history", "live", "leaderboard", "compare"]) {{
      const panel = makeEl("section", `view-${{view}}`);
      panel.hidden = view !== "history";
      panels[`view-${{view}}`] = panel;
    }}
    const innerBtn = makeEl("button", "inner-btn");
    panels["view-history"].appendChild(innerBtn);
    const tabs = ["history", "live", "leaderboard", "compare"].map((view) => {{
      const tab = makeEl("button", `tab-${{view}}`);
      tab.dataset.view = view;
      return tab;
    }});
    globalThis.Node = Object;
    globalThis.HTMLElement = Object;
    globalThis.CSS = {{ escape: (s) => s }};
    globalThis.window = {{ matchMedia: () => ({{ matches: false }}) }};
    globalThis.requestAnimationFrame = () => {{}};
    globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => ({{ runs: [], cohorts: [] }}) }});
    globalThis.document = {{
      body: bodyEl,
      activeElement: bodyEl,
      readyState: "loading",
      createElement: makeEl,
      createElementNS: (_ns, tag) => makeEl(tag),
      createTextNode: (t) => ({{ textContent: String(t), children: [] }}),
      getElementById: (id) => panels[id] || null,
      querySelectorAll: (sel) => (sel === ".tab" ? tabs : []),
      addEventListener() {{}},
      scrollingElement: {{ scrollTop: 0 }},
    }};

    await import({json.dumps(app_url)});
    // Focus inside history panel moves to revealed tabpanel when switching away.
    innerBtn.focus();
    window.webWorkbench.switchView("compare");
    if (document.activeElement !== panels["view-compare"]) {{
      throw new Error("switchView did not focus revealed tabpanel when previous panel held focus");
    }}
    // Focus on a .tab button stays on the tab bar.
    tabs[1].focus();
    window.webWorkbench.switchView("live");
    if (document.activeElement !== tabs[1]) {{
      throw new Error("switchView stole focus from .tab button");
    }}
    const {{ renderTraceBlock }} = await import({json.dumps((static_dir / "components.js").as_uri())});
    const traceEl = renderTraceBlock({{
      label: "Trace for TC-01",
      text: "hello",
      busy: true,
      dataset: {{ traceFor: "TC-01" }},
    }});
    if (
      traceEl.tagName !== "PRE" ||
      traceEl.attributes["role"] !== "group" ||
      traceEl.attributes["tabindex"] !== "0" ||
      traceEl.attributes["aria-label"] !== "Trace for TC-01" ||
      traceEl.attributes["aria-busy"] !== "true" ||
      traceEl.dataset.traceFor !== "TC-01"
    ) {{
      throw new Error("renderTraceBlock missing accessible trace attributes");
    }}
    """
    proc = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr


def test_filter_status_announcer_dom_runs_rail_and_inspector_via_node() -> None:
    import json
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    static_dir = Path(__file__).resolve().parents[1] / "src" / "tool_eval_bench" / "web" / "static"
    dom_url = (static_dir / "dom.js").as_uri()
    state_url = (static_dir / "state.js").as_uri()
    rail_url = (static_dir / "runs_rail.js").as_uri()
    inspector_url = (static_dir / "inspector.js").as_uri()

    script = f"""
    const timers = [];
    let nextTimerId = 1;
    globalThis.setTimeout = (fn, delay = 0) => {{
      const entry = {{ id: nextTimerId++, fn, delay, cleared: false }};
      timers.push(entry);
      return entry.id;
    }};
    globalThis.clearTimeout = (id) => {{
      const entry = timers.find((t) => t.id === id);
      if (entry) entry.cleared = true;
    }};
    function flushTimers() {{
      while (true) {{
        const pending = timers.filter((t) => !t.cleared);
        if (!pending.length) break;
        pending.sort((a, b) => a.delay - b.delay || a.id - b.id);
        const next = pending[0];
        next.cleared = true;
        next.fn();
      }}
    }}
    function makeEl(tag) {{
      let _text = "";
      return {{
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        value: "",
        hidden: false,
        disabled: false,
        scrollTop: 0,
        parentNode: null,
        dataset: {{}},
        attributes: {{}},
        children: [],
        listeners: {{}},
        textWrites: [],
        style: {{ setProperty(k, v) {{ this[k] = v; }} }},
        get textContent() {{ return _text; }},
        set textContent(v) {{ _text = String(v); this.textWrites.push(_text); }},
        setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") this.id = String(v); }},
        removeAttribute(k) {{ delete this.attributes[k]; }},
        getAttribute(k) {{ return this.attributes[k] ?? null; }},
        addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }},
        appendChild(c) {{ c.parentNode = this; this.children.push(c); return c; }},
        replaceChildren(...nodes) {{ this.children = []; for (const n of nodes) if (n) this.appendChild(n); }},
        contains(target) {{ return target === this || this.children.some((c) => c.contains?.(target)); }},
        querySelector(sel) {{ return queryAll(this, sel)[0] || null; }},
        querySelectorAll(sel) {{ return queryAll(this, sel); }},
        closest() {{ return null; }},
        focus() {{}},
      }};
    }}
    function queryAll(node, sel, acc = []) {{
      for (const c of node.children || []) {{
        if (sel.startsWith(".") && String(c.className || "").split(/\\s+/).includes(sel.slice(1))) acc.push(c);
        else if (c.tagName === sel.toUpperCase()) acc.push(c);
        queryAll(c, sel, acc);
      }}
      return acc;
    }}
    const root = makeEl("div");
    const srStatus = makeEl("div"); srStatus.id = "sr-status";
    const srAlert = makeEl("div"); srAlert.id = "sr-alert";
    const runsContainer = makeEl("div"); runsContainer.id = "runs-list-container";
    const runsCount = makeEl("span"); runsCount.id = "runs-count";
    const searchEl = makeEl("input"); searchEl.id = "history-search";
    const statusFilter = makeEl("select"); statusFilter.id = "history-status-filter";
    const typeFilter = makeEl("select"); typeFilter.id = "history-type-filter";
    const pane = makeEl("div"); pane.id = "run-inspector";
    for (const el of [srStatus, srAlert, runsContainer, runsCount, searchEl, statusFilter, typeFilter, pane]) {{
      root.appendChild(el);
    }}
    const findById = (n, id) => n.id === id ? n : (n.children || []).reduce((a, c) => a || findById(c, id), null);
    globalThis.Node = Object;
    globalThis.HTMLElement = Object;
    globalThis.CSS = {{ escape: (s) => s }};
    globalThis.window = {{ matchMedia: () => ({{ matches: false }}) }};
    globalThis.requestAnimationFrame = () => {{}};
    globalThis.document = {{
      activeElement: null,
      getElementById: (id) => findById(root, id),
      createElement: (tag) => makeEl(tag),
      createElementNS: (_ns, tag) => makeEl(tag),
      createTextNode: (t) => ({{ textContent: String(t) }}),
    }};

    let mockRuns = [
      {{ run_id: "r1", model: "a/m1", status: "completed", run_type: "tool_eval", final_score: 90, created_at: "2026-01-01T00:00:00Z" }},
    ];
    globalThis.fetch = async (url) => ({{
      ok: true,
      status: 200,
      headers: {{ get: () => "application/json" }},
      json: async () => (String(url).startsWith("/api/runs?") ? {{ runs: mockRuns }} : {{ run: null }}),
    }});

    const {{ announce, announceFilterResult }} = await import({json.dumps(dom_url)});
    const {{ state }} = await import({json.dumps(state_url)});
    const {{ loadRunsList }} = await import({json.dumps(rail_url)});
    const {{ renderInspector }} = await import({json.dumps(inspector_url)});

    // 1. Debounced coalescing and explicit announce() cancellation.
    announceFilterResult("First", {{ delay: 250 }});
    announceFilterResult("Second", {{ delay: 250 }});
    flushTimers();
    if (srStatus.textContent !== "Second") throw new Error(`expected coalesced 'Second', got ${{srStatus.textContent}}`);
    // Consecutive identical announcement clears #sr-status before writing again.
    srStatus.textWrites.length = 0;
    announceFilterResult("Second", {{ delay: 0 }});
    flushTimers();
    if (srStatus.textWrites[0] !== "" || srStatus.textWrites[1] !== "Second") {{
      throw new Error(`expected clear-then-set for repeat message, got ${{JSON.stringify(srStatus.textWrites)}}`);
    }}
    // Direct announce() cancels any pending filter timer.
    announceFilterResult("Stale filter", {{ delay: 250 }});
    announce("Deleted 1 run");
    flushTimers();
    if (srStatus.textContent !== "Deleted 1 run") {{
      throw new Error(`stale filter overwrote announce(): ${{srStatus.textContent}}`);
    }}

    // 2. Runs rail: programmatic loadRunsList() is silent; user-initiated announces counts and empty state.
    srStatus.textContent = "";
    state.inspector.phase = "ready";
    await loadRunsList();
    flushTimers();
    if (srStatus.textContent !== "") throw new Error("programmatic loadRunsList() must stay silent");

    await loadRunsList({{ announceResult: true }});
    flushTimers();
    if (srStatus.textContent !== "Showing 1 matching run") {{
      throw new Error(`unexpected runs rail count announcement: ${{srStatus.textContent}}`);
    }}

    mockRuns = [];
    await loadRunsList({{ announceResult: true }});
    flushTimers();
    if (srStatus.textContent !== "No matching runs") {{
      throw new Error(`unexpected runs rail empty announcement: ${{srStatus.textContent}}`);
    }}

    // 3. Inspector scenario filter pills announce visible count and zero-match empty state.
    srStatus.textContent = "";
    state.inspector = {{
      phase: "ready",
      runId: "r1",
      run: {{
        run_id: "r1",
        model: "acme/m1",
        status: "completed",
        run_type: "tool_eval",
        final_score: 50,
        scores: {{
          final_score: 50,
          passed: 1,
          partial: 0,
          failed: 1,
          scenario_results: [
            {{ scenario_id: "TC-01", title: "One", category: "A", status: "pass", points: 2, max_points: 2, summary: "ok" }},
            {{ scenario_id: "TC-02", title: "Two", category: "A", status: "fail", points: 0, max_points: 2, summary: "bad" }},
          ],
        }},
      }},
    }};
    state.scenarioFilter = "all";
    renderInspector();
    flushTimers();
    if (srStatus.textContent !== "") throw new Error("initial renderInspector must stay silent");

    const failBtn = queryAll(pane, "button").find((b) => b.children.some((c) => c.textContent === "Fail"));
    if (!failBtn) throw new Error("missing Inspector Fail filter pill");
    failBtn.listeners.click[0]();
    flushTimers();
    if (srStatus.textContent !== "Showing 1 of 2 scenarios for Fail") {{
      throw new Error(`unexpected Inspector Fail announcement: ${{srStatus.textContent}}`);
    }}
    const partialBtn = queryAll(pane, "button").find((b) => b.children.some((c) => c.textContent === "Partial"));
    partialBtn.listeners.click[0]();
    flushTimers();
    if (srStatus.textContent !== "No scenarios match Partial") {{
      throw new Error(`unexpected Inspector Partial announcement: ${{srStatus.textContent}}`);
    }}
    """
    proc = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr


def test_inspector_session_switch_focus_accessibility_via_node() -> None:
    import json
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    static_dir = Path(__file__).resolve().parents[1] / "src" / "tool_eval_bench" / "web" / "static"
    dom_url = (static_dir / "dom.js").as_uri()
    state_url = (static_dir / "state.js").as_uri()
    inspector_url = (static_dir / "inspector.js").as_uri()

    script = f"""
    function makeEl(tag, id = "") {{
      let _text = "";
      const el = {{
        tagName: tag.toUpperCase(),
        id,
        className: "",
        value: "",
        hidden: false,
        disabled: false,
        scrollTop: 0,
        parentNode: null,
        dataset: {{}},
        attributes: {{}},
        children: [],
        listeners: {{}},
        style: {{ setProperty(k, v) {{ this[k] = v; }} }},
        get textContent() {{
          return this.children.length ? this.children.map((c) => c.textContent || "").join("") : _text;
        }},
        set textContent(v) {{
          _text = String(v);
          this.children = [];
        }},
        get isConnected() {{
          let cur = this;
          while (cur) {{
            if (cur === root) return true;
            cur = cur.parentNode;
          }}
          return false;
        }},
        setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") this.id = String(v); }},
        removeAttribute(k) {{ delete this.attributes[k]; }},
        getAttribute(k) {{ return this.attributes[k] ?? null; }},
        addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }},
        appendChild(c) {{ c.parentNode = this; this.children.push(c); return c; }},
        replaceChildren(...nodes) {{
          if (document.activeElement && this.contains(document.activeElement) && document.activeElement !== this) {{
            document.activeElement = bodyEl;
          }}
          for (const old of this.children) old.parentNode = null;
          this.children = [];
          for (const n of nodes) if (n) this.appendChild(n);
        }},
        contains(target) {{
          if (target === this) return true;
          return this.children.some((c) => c.contains?.(target));
        }},
        closest(sel) {{
          let cur = this;
          while (cur) {{
            if (matchesSel(cur, sel)) return cur;
            cur = cur.parentNode;
          }}
          return null;
        }},
        querySelector(sel) {{ return queryAll(this, sel)[0] || null; }},
        querySelectorAll(sel) {{ return queryAll(this, sel); }},
        focus() {{ document.activeElement = this; }},
      }};
      return el;
    }}
    function matchesSel(el, sel) {{
      if (sel.startsWith(".")) return String(el.className || "").split(/\\s+/).includes(sel.slice(1));
      const m = sel.match(/^\\[data-([a-z-]+)="([^"]+)"\\]$/);
      if (m) {{
        const key = m[1].replace(/-([a-z])/g, (_, c) => c.toUpperCase());
        return el.dataset?.[key] === m[2];
      }}
      return el.tagName === sel.toUpperCase();
    }}
    function queryAll(node, sel, acc = []) {{
      for (const c of node.children || []) {{
        if (matchesSel(c, sel)) acc.push(c);
        queryAll(c, sel, acc);
      }}
      return acc;
    }}
    const root = makeEl("div", "root");
    const bodyEl = makeEl("body", "body");
    root.appendChild(bodyEl);
    const pane = makeEl("section", "run-inspector");
    const railCard = makeEl("button", "rail-btn");
    const searchInput = makeEl("input", "history-search");
    const srStatus = makeEl("div", "sr-status");
    bodyEl.appendChild(railCard);
    bodyEl.appendChild(searchInput);
    bodyEl.appendChild(pane);
    bodyEl.appendChild(srStatus);
    const findById = (n, id) => (n.id === id ? n : (n.children || []).reduce((a, c) => a || findById(c, id), null));

    globalThis.Node = Object;
    globalThis.HTMLElement = Object;
    globalThis.CSS = {{ escape: (s) => s }};
    globalThis.window = {{ matchMedia: () => ({{ matches: false }}) }};
    globalThis.requestAnimationFrame = () => {{}};
    globalThis.document = {{
      body: bodyEl,
      activeElement: bodyEl,
      getElementById: (id) => findById(root, id),
      createElement: (tag) => makeEl(tag),
      createElementNS: (_ns, tag) => makeEl(tag),
      createTextNode: (t) => ({{ textContent: String(t), children: [] }}),
      querySelectorAll: () => [],
    }};

    const runs = {{
      "sess-tool-1": {{
        run_id: "sess-tool-1",
        run_type: "tool_eval",
        model: "Qwen/Qwen3-8B",
        status: "completed",
        final_score: 92,
        scores: {{
          scenario_results: [
            {{ scenario_id: "TC-01", title: "One", category: "A", status: "pass", points: 2, summary: "ok" }},
            {{ scenario_id: "TC-02", title: "Two", category: "A", status: "fail", points: 0, summary: "bad" }},
          ],
        }},
        session: [
          {{ run_id: "sess-tool-2", run_type: "tool_eval", type_label: "Tool eval", status: "completed", final_score: 84 }},
          {{ run_id: "sess-spec-1", run_type: "spec-bench", type_label: "Spec decode", status: "completed", headline: {{ label: "effective decode", value: 120.5, unit: "tok/s" }} }},
          {{ run_id: "sess-broken", run_type: "perf", type_label: "Throughput", status: "completed" }},
        ],
      }},
      "sess-tool-2": {{
        run_id: "sess-tool-2",
        run_type: "tool_eval",
        model: "Qwen/Qwen3-8B",
        status: "completed",
        final_score: 84,
        scores: {{ scenario_results: [] }},
        session: [
          {{ run_id: "sess-tool-1", run_type: "tool_eval", type_label: "Tool eval", status: "completed", final_score: 92 }},
          {{ run_id: "sess-spec-1", run_type: "spec-bench", type_label: "Spec decode", status: "completed" }},
        ],
      }},
      "sess-spec-1": {{
        run_id: "sess-spec-1",
        run_type: "spec-bench",
        type_label: "Spec decode",
        model: "Qwen/Qwen3-8B",
        status: "completed",
        headline: {{ label: "effective decode", value: 120.5, unit: "tok/s" }},
        detail: {{ stats: [{{ label: "Effective decode", value: 120.5, unit: "tok/s" }}] }},
        session: [
          {{ run_id: "sess-tool-1", run_type: "tool_eval", type_label: "Tool eval", status: "completed", final_score: 92 }},
          {{ run_id: "sess-tool-2", run_type: "tool_eval", type_label: "Tool eval", status: "completed", final_score: 84 }},
        ],
      }},
    }};

    let deferResolve = null;
    let deferRunId = null;
    globalThis.fetch = async (url) => {{
      const match = String(url).match(/^\\/api\\/runs\\/([^?]+)\\?include_traces=0$/);
      if (!match) throw new Error("Unexpected url: " + url);
      const id = decodeURIComponent(match[1]);
      if (id === "sess-broken") {{
        return {{ ok: false, status: 500, json: async () => ({{ error: "corrupt row" }}) }};
      }}
      if (id === deferRunId) {{
        return new Promise((resolve) => {{
          deferResolve = () => resolve({{ ok: true, status: 200, json: async () => runs[id] }});
        }});
      }}
      if (!runs[id]) return {{ ok: false, status: 404, json: async () => ({{ error: "not found" }}) }};
      return {{ ok: true, status: 200, json: async () => runs[id] }};
    }};

    const {{ preserveFocus }} = await import({json.dumps(dom_url)});
    const inspector = await import({json.dumps(inspector_url)});
    await import({json.dumps(state_url)});

    // 1. Initial programmatic selectRun must NOT steal focus from document.body.
    await inspector.selectRun("sess-tool-1");
    if (document.activeElement !== bodyEl) {{
      throw new Error("Initial selectRun stole focus from body: " + document.activeElement?.tagName);
    }}

    // 2. Same session switch (tool_eval -> non-tool-eval spec-bench) moves focus to hero heading.
    const toSpecBtn = pane.querySelector('[data-run-id="sess-spec-1"]');
    toSpecBtn.focus();
    pane.scrollTop = 180;
    await toSpecBtn.listeners.click[0]();
    if (
      !pane.contains(document.activeElement) ||
      document.activeElement.tagName !== "H1" ||
      document.activeElement.attributes.tabindex !== "-1" ||
      pane.scrollTop !== 0
    ) {{
      throw new Error("tool_eval -> spec-bench dropped focus or scroll: " + document.activeElement?.tagName);
    }}

    // 3. Switching back (spec-bench -> tool_eval) moves focus to hero heading.
    const backTool1Btn = pane.querySelector('[data-run-id="sess-tool-1"]');
    backTool1Btn.focus();
    await backTool1Btn.listeners.click[0]();
    if (document.activeElement.tagName !== "H1" || !pane.contains(document.activeElement)) {{
      throw new Error("spec-bench -> tool_eval dropped focus: " + document.activeElement?.tagName);
    }}

    // 4. Switching between two tool_eval runs in the same session moves focus to hero heading.
    const toTool2Btn = pane.querySelector('[data-run-id="sess-tool-2"]');
    toTool2Btn.focus();
    await toTool2Btn.listeners.click[0]();
    if (document.activeElement.tagName !== "H1" || !pane.contains(document.activeElement)) {{
      throw new Error("tool_eval -> tool_eval dropped focus: " + document.activeElement?.tagName);
    }}

    // 5. Same session load error moves focus to role="alert" container inside #run-inspector.
    await inspector.selectRun("sess-tool-1");
    const brokenBtn = pane.querySelector('[data-run-id="sess-broken"]');
    brokenBtn.focus();
    await brokenBtn.listeners.click[0]();
    if (
      !pane.contains(document.activeElement) ||
      document.activeElement.attributes.role !== "alert" ||
      document.activeElement.attributes.tabindex !== "-1"
    ) {{
      throw new Error("Same session load error dropped focus: " + document.activeElement?.tagName);
    }}

    // 6. Selecting from outside #run-inspector (runs rail) keeps focus on the rail button.
    railCard.focus();
    await inspector.selectRun("sess-tool-1");
    if (document.activeElement !== railCard) {{
      throw new Error("selectRun from runs rail stole focus into inspector");
    }}

    // 7. Scenario filter click inside #run-inspector keeps focus on the matching filter button.
    const failBtn = queryAll(pane, "button").find((b) => b.children.some((c) => c.textContent === "Fail"));
    failBtn.focus();
    failBtn.listeners.click[0]();
    if (!pane.contains(document.activeElement) || document.activeElement.tagName !== "BUTTON") {{
      throw new Error("Scenario filter re-render lost button focus: " + document.activeElement?.tagName);
    }}

    // 8. Moving focus outside #run-inspector while a slow session switch is in flight is respected.
    deferRunId = "sess-tool-2";
    const slowBtn = pane.querySelector('[data-run-id="sess-tool-2"]');
    slowBtn.focus();
    const pendingSwitch = slowBtn.listeners.click[0]();
    searchInput.focus();
    deferResolve();
    await pendingSwitch;
    if (document.activeElement !== searchInput) {{
      throw new Error("Slow session switch stole focus after user moved to #history-search");
    }}
    deferRunId = null;

    // 9. preserveFocus falls back cleanly when the previously focused child disappears on re-render.
    const box = makeEl("div", "box");
    const gone = makeEl("button");
    gone.dataset.runId = "vanished";
    const fallbackHeading = makeEl("h2");
    fallbackHeading.setAttribute("tabindex", "-1");
    bodyEl.appendChild(box);
    box.appendChild(gone);
    gone.focus();
    preserveFocus(box, () => box.replaceChildren(fallbackHeading), {{ fallback: fallbackHeading }});
    if (document.activeElement !== fallbackHeading) {{
      throw new Error("preserveFocus did not use fallback when focused button disappeared");
    }}
    """
    proc = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.asyncio
async def test_web_runs_api_supports_kl_drift_matrix_display_model_and_graded_infra_counts(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    hf_model = "/home/user/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B/snapshots/abc123"
    win_model = r"C:\Users\user\models\my-model"
    hf_reviewer = r"C:\Users\user\.cache\huggingface\hub\models--Org--Critic\snapshots\deadbeef"
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            {
                "run_id": "20261014T120000Z_infra",
                "created_at": "2026-10-14T12:00:00+00:00",
                "status": "completed",
                "run_type": "tool_eval",
                "model": hf_model,
                "config": {
                    "model": hf_model,
                    "backend": "vllm",
                    "scenario_count": 4,
                    "reviewer": {"model": hf_reviewer},
                },
                "metadata": {"model": hf_model, "backend": "vllm"},
                "scores": {
                    "final_score": 67,
                    "rating": "★★★ Adequate",
                    "total_points": 4,
                    "max_points": 6,
                    "excluded_scenarios": ["TC-03", "PACK-01"],
                    "scenario_results": [
                        {"scenario_id": "TC-01", "status": "pass", "points": 2},
                        {
                            "scenario_id": "TC-02",
                            "status": "partial",
                            "points": 1,
                            "failure_kind": "timeout",
                        },
                        {
                            "scenario_id": "TC-03",
                            "status": "fail",
                            "points": 0,
                            "failure_kind": "timeout",
                        },
                        {
                            "scenario_id": "TC-04",
                            "status": "fail",
                            "points": 0,
                            "failure_kind": "wrong_tool",
                        },
                        {
                            "scenario_id": "PACK-01",
                            "status": "fail",
                            "points": 0,
                            "failure_kind": "server_error",
                        },
                    ],
                },
            }
        )
        repo.upsert_scenario_run(
            {
                "run_id": "20261014T120100Z_kl",
                "created_at": "2026-10-14T12:01:00+00:00",
                "status": "completed",
                "run_type": "kl-drift",
                "model": win_model,
                "config": {"model": win_model, "backend": "vllm"},
                "metadata": {"model": win_model},
                "scores": {"mean_kl": 0.012, "rating": "Good"},
            }
        )
        repo.upsert_scenario_run(
            {
                "run_id": "20261014T120200Z_mat",
                "created_at": "2026-10-14T12:02:00+00:00",
                "status": "completed",
                "run_type": "matrix",
                "model": hf_model,
                "config": {"model": hf_model, "backend": "vllm"},
                "metadata": {"model": hf_model},
                "scores": {"completed_cells": 2, "total_cells": 2},
            }
        )

    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )

    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        kl_runs = (await client.get("/api/runs", params={"run_type": "kl-drift"})).json()["runs"]
        assert [(r["run_id"], r["type_label"], r["display_model"]) for r in kl_runs] == [
            ("20261014T120100Z_kl", "KL drift", "models/my-model")
        ]

        mat_runs = (await client.get("/api/runs", params={"run_type": "matrix"})).json()["runs"]
        assert [(r["run_id"], r["type_label"], r["display_model"]) for r in mat_runs] == [
            ("20261014T120200Z_mat", "Matrix sweep", "Qwen/Qwen3.6-35B")
        ]

        summary_list = {r["run_id"]: r for r in (await client.get("/api/runs")).json()["runs"]}
        assert summary_list["20261014T120000Z_infra"]["display_model"] == "Qwen/Qwen3.6-35B"
        assert summary_list["20261014T120000Z_infra"]["display_reviewer_model"] == "Org/Critic"

        detail = (await client.get("/api/runs/20261014T120000Z_infra")).json()
        assert detail["display_model"] == "Qwen/Qwen3.6-35B"
        assert detail["display_reviewer_model"] == "Org/Critic"
        assert (detail["passes"], detail["partials"], detail["fails"], detail["excluded"]) == (
            1,
            1,
            1,
            2,
        )
        by_id = {sr["scenario_id"]: sr for sr in detail["scores"]["scenario_results"]}
        assert by_id["TC-01"]["is_infrastructure_failure"] is False
        assert by_id["TC-02"]["is_infrastructure_failure"] is False
        assert by_id["TC-03"]["is_infrastructure_failure"] is True
        assert by_id["TC-04"]["is_infrastructure_failure"] is False
        assert by_id["PACK-01"]["held_out"] is True
        assert by_id["PACK-01"]["is_infrastructure_failure"] is True

        progress = (await client.get("/api/runs/20261014T120000Z_infra/progress")).json()
        assert progress["run"]["display_model"] == "Qwen/Qwen3.6-35B"
        assert progress["run"]["excluded"] == 2


def test_dom_model_shortening_and_rail_inspector_display_and_infra_exclusion_via_node() -> None:
    import json
    import shutil
    import subprocess
    from pathlib import Path

    from tool_eval_bench.application.leaderboard import shorten_model_name

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    parity_samples = [
        "Qwen/Qwen3.6-35B-A3B-FP8",
        "gemma4",
        "/home/user/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B/snapshots/abc123",
        "/tmp/models--Meta--Llama-3-70B/main",
        "/data/models/Qwen/Qwen3.6-35B-A3B-FP8",
        "/models/my-model",
        "  Qwen/Qwen3  ",
        "/cache/models--OrgOnly/snapshot",
        r"C:\Users\user\.cache\huggingface\hub\models--Org--Model\snapshots\abc",
        "local/model-name",
        r"C:\Users\user\models\my-model",
        r"\\server\share\models\Qwen-35B",
    ]
    expected_map = {raw: shorten_model_name(raw) for raw in parity_samples}

    static_dir = Path(__file__).resolve().parents[1] / "src" / "tool_eval_bench" / "web" / "static"
    dom_url = (static_dir / "dom.js").as_uri()
    state_url = (static_dir / "state.js").as_uri()
    rail_url = (static_dir / "runs_rail.js").as_uri()
    inspector_url = (static_dir / "inspector.js").as_uri()

    script = f"""
    function makeEl(tag) {{
      return {{
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        textContent: "",
        value: "",
        hidden: false,
        disabled: false,
        scrollTop: 0,
        parentNode: null,
        dataset: {{}},
        attributes: {{}},
        children: [],
        listeners: {{}},
        style: {{ setProperty(k, v) {{ this[k] = v; }} }},
        setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") this.id = String(v); }},
        removeAttribute(k) {{ delete this.attributes[k]; }},
        getAttribute(k) {{ return this.attributes[k] ?? null; }},
        addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }},
        appendChild(c) {{ c.parentNode = this; this.children.push(c); return c; }},
        replaceChildren(...nodes) {{ this.children = []; for (const n of nodes) if (n) this.appendChild(n); }},
        contains(target) {{ return target === this || this.children.some((c) => c.contains?.(target)); }},
        querySelector(sel) {{ return queryAll(this, sel)[0] || null; }},
        querySelectorAll(sel) {{ return queryAll(this, sel); }},
        closest() {{ return null; }},
        focus() {{}},
      }};
    }}
    function queryAll(node, sel, acc = []) {{
      for (const c of node.children || []) {{
        if (sel.startsWith(".") && String(c.className || "").split(/\\s+/).includes(sel.slice(1))) acc.push(c);
        else if (c.tagName === sel.toUpperCase()) acc.push(c);
        queryAll(c, sel, acc);
      }}
      return acc;
    }}
    function collectText(node) {{
      if (!node) return "";
      if (!node.children || !node.children.length) return node.textContent || "";
      return [node.textContent || "", ...node.children.map(collectText)].join(" ").replace(/\\s+/g, " ").trim();
    }}

    const root = makeEl("div");
    const runsContainer = makeEl("div"); runsContainer.id = "runs-list-container";
    const runsCount = makeEl("span"); runsCount.id = "runs-count";
    const pane = makeEl("div"); pane.id = "run-inspector";
    const srStatus = makeEl("div"); srStatus.id = "sr-status";
    const srAlert = makeEl("div"); srAlert.id = "sr-alert";
    for (const el of [runsContainer, runsCount, pane, srStatus, srAlert]) root.appendChild(el);
    const findById = (n, id) => n.id === id ? n : (n.children || []).reduce((a, c) => a || findById(c, id), null);
    globalThis.Node = Object;
    globalThis.HTMLElement = Object;
    globalThis.CSS = {{ escape: (s) => s }};
    globalThis.window = {{ matchMedia: () => ({{ matches: false }}) }};
    globalThis.requestAnimationFrame = () => {{}};
    globalThis.document = {{
      activeElement: null,
      getElementById: (id) => findById(root, id),
      createElement: (tag) => makeEl(tag),
      createElementNS: (_ns, tag) => makeEl(tag),
      createTextNode: (t) => ({{ textContent: String(t) }}),
    }};

    const {{ shortenModelName, splitModel }} = await import({json.dumps(dom_url)});
    const {{ state }} = await import({json.dumps(state_url)});
    const {{ renderRunsList }} = await import({json.dumps(rail_url)});
    const {{ renderInspector }} = await import({json.dumps(inspector_url)});

    const expectedMap = {json.dumps(expected_map)};
    for (const [raw, expected] of Object.entries(expectedMap)) {{
      const got = shortenModelName(raw);
      if (got !== expected) throw new Error(`shortenModelName(${{raw}}): got "${{got}}", want "${{expected}}"`);
    }}
    // Backend display_model takes precedence over raw model string.
    const override = splitModel("/weird/snapshot/deadbeef", "Acme/NiceName");
    if (override.org !== "Acme" || override.name !== "NiceName") {{
      throw new Error(`display_model override failed: ${{JSON.stringify(override)}}`);
    }}

    const hfRaw = "/home/user/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B/snapshots/abc123";
    const winRaw = "C:\\\\Users\\\\user\\\\models\\\\my-model";
    state.runs = [
      {{ run_id: "r-hf", model: hfRaw, display_model: "Qwen/Qwen3.6-35B", status: "completed", run_type: "tool_eval", final_score: 90, created_at: "2026-01-01T00:00:00Z" }},
      {{ run_id: "r-win", model: winRaw, display_model: "models/my-model", status: "completed", run_type: "kl-drift", type_label: "KL drift", created_at: "2026-01-01T00:00:00Z" }},
    ];
    renderRunsList();
    const cards = queryAll(runsContainer, ".run-card");
    const hfCardText = collectText(cards[0]);
    if (!hfCardText.includes("Qwen") || !hfCardText.includes("Qwen3.6-35B") || hfCardText.includes("abc123") || hfCardText.includes("snapshots")) {{
      throw new Error(`HF cache path leaked in runs rail card: "${{hfCardText}}"`);
    }}
    const winCardText = collectText(cards[1]);
    if (!winCardText.includes("my-model") || winCardText.includes("C:\\\\Users")) {{
      throw new Error(`Raw Windows path leaked in runs rail card: "${{winCardText}}"`);
    }}
    const hfModelEl = cards[0].querySelector(".run-model");
    if (hfModelEl.attributes.title !== hfRaw) throw new Error("Full raw model missing from tooltip");

    state.inspector = {{
      phase: "ready",
      runId: "r-hf",
      run: {{
        run_id: "r-hf",
        model: hfRaw,
        display_model: "Qwen/Qwen3.6-35B",
        status: "completed",
        run_type: "tool_eval",
        final_score: 50,
        total_points: 2,
        max_points: 4,
        passes: 1,
        partials: 0,
        fails: 1,
        excluded: 1,
        scores: {{
          scenario_results: [
            {{ scenario_id: "TC-01", title: "Pass one", category: "A", status: "pass", points: 2, is_infrastructure_failure: false }},
            {{ scenario_id: "TC-02", title: "Model fail", category: "A", status: "fail", points: 0, failure_kind: "wrong_tool", is_infrastructure_failure: false }},
            {{ scenario_id: "TC-03", title: "Timed out", category: "A", status: "fail", points: 0, failure_kind: "timeout", is_infrastructure_failure: true }},
          ],
        }},
      }},
    }};
    state.scenarioFilter = "all";
    renderInspector();
    const heroHeading = pane.querySelector(".hero-name");
    if (heroHeading.textContent !== "Qwen3.6-35B" || heroHeading.attributes.title !== hfRaw) {{
      throw new Error(`Inspector hero heading wrong: text="${{heroHeading.textContent}}", title="${{heroHeading.attributes.title}}"`);
    }}
    const paneText = collectText(pane);
    if (!paneText.includes("1 / 0 / 1")) throw new Error(`Expected graded 1 / 0 / 1 in inspector stats: "${{paneText}}"`);
    if (!paneText.includes("Excluded (infra)")) throw new Error(`Missing Excluded (infra) stat card: "${{paneText}}"`);
    if (!paneText.includes("–/2")) throw new Error(`Expected –/2 for excluded infra row: "${{paneText}}"`);

    const segButtons = queryAll(pane.querySelector(".segmented"), "button");
    const pillCounts = Object.fromEntries(segButtons.map((b) => [b.children[0].textContent, b.children[1].textContent]));
    if (pillCounts.Fail !== "1" || pillCounts.Excluded !== "1") {{
      throw new Error(`Unexpected scenario filter pill counts: ${{JSON.stringify(pillCounts)}}`);
    }}
    const excludedTiles = queryAll(pane.querySelector(".tile-grid"), ".tile-excluded");
    if (excludedTiles.length !== 1) throw new Error(`Expected 1 .tile-excluded in .tile-grid, got ${{excludedTiles.length}}`);
    const excludedLegend = queryAll(pane.querySelector(".legend"), ".tile-excluded");
    if (excludedLegend.length !== 1) throw new Error(`Expected 1 .tile-excluded in .legend, got ${{excludedLegend.length}}`);
    """
    proc = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
