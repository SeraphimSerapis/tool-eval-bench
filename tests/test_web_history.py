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

    from tool_eval_bench.web.app import _MAX_DELETE_IDS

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
        style: {{ setProperty(k, v) {{ this[k] = v; }} }},
        setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") this.id = String(v); }},
        addEventListener(type, fn, opts) {{
          (this.listeners[type] ||= []).push({{ fn, once: opts?.once }});
        }},
        appendChild(c) {{ this.children.push(c); return c; }},
        replaceChildren(...nodes) {{
          this.children = [];
          for (const n of nodes) if (n) this.children.push(n);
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
        focus() {{}},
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
    globalThis.document = {{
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
      if (url === "/api/runs/r-missing") {{
        return {{ ok: false, status: 404, json: async () => ({{ error: "Not found" }}) }};
      }}
      if (url === "/api/runs/r-slow") {{
        return new Promise((resolve) => {{ pendingSlowSelect = resolve; }});
      }}
      if (url === "/api/runs/r1") {{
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

    // W5.2: failed selectRun clears selectedRunId and selectedRun.
    state.selectedRun = {{ run_id: "prev" }};
    await inspector.selectRun("r-missing");
    if (state.selectedRunId !== null || state.selectedRun !== null) {{
      throw new Error("W5.2 failed: stale selection remained after error");
    }}

    // W5.1a + W5.1b + W5.1c: in-flight selectRun vs deleteRuns, button disable, and live* cleanup.
    state.runs = storedRuns;
    state.liveRunId = "r1";
    state.liveRunStatus = "running";
    state.liveModel = "qwen";
    state.liveReviewer = "critic";
    state.liveTotal = 10;
    state.liveManaged = false;
    state.eventSource = {{ close() {{ events.push({{ type: "esClosed" }}); }} }};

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

    if (state.selectedRun !== null || state.selectedRunId !== null) {{
      throw new Error("W5.1a failed: deleted run rendered into inspector");
    }}
    if (state.liveRunId !== null || state.liveRunStatus !== null || state.liveModel !== null || state.liveReviewer !== null || state.liveTotal !== 0) {{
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
    if (showModalCalls !== 1 || !state.confirmingDelete) {{
      throw new Error("confirmDelete re-entrancy guard failed: calls=" + showModalCalls);
    }}
    pendingClose("");
    await Promise.all([c1, c2]);
    if (state.confirmingDelete || deleteCalls !== 0) {{
      throw new Error("confirmDelete cancel cleanup failed");
    }}

    // Starting a new live run while loadRunsList awaits after delete suppresses stale onRunsDeleted.
    deferModal = false;
    deferRunsLoad = true;
    events.length = 0;
    state.runs = [{{ run_id: "r2", model: "qwen", status: "running" }}];
    state.liveRunId = "r2";
    state.liveRunStatus = "running";
    pendingDelete = null;
    const delLive = runsRail.deleteRuns([{{ run_id: "r2", model: "qwen" }}]);
    await Promise.resolve();
    if (!pendingDelete) throw new Error("Expected pending delete for r2");
    pendingDelete({{ ok: true, status: 200, json: async () => ({{ deleted: ["r2"], missing: [], reports_removed: 0, reports_kept: [] }}) }});
    for (let i = 0; i < 6; i++) await Promise.resolve();
    if (!pendingRunsLoad) throw new Error("Expected pending loadRunsList");
    state.liveStreamSeq += 1;
    state.liveRunId = "r3";
    state.liveRunStatus = "running";
    pendingRunsLoad({{ ok: true, status: 200, json: async () => ({{ runs: [] }}) }});
    await delLive;
    if (events.some((e) => e.type === "onRunsDeleted") || state.liveRunId !== "r3") {{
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
    if (state.inspector.phase !== "error" || state.selectedRunId !== null || state.selectedRun !== null) {{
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
    assert "@media (max-width: 560px)" in css
    assert ".input:focus, .select:focus { outline: 2px solid Highlight; }" in css
    assert "min-height: 24px;" in css
    assert "@keyframes pulse" not in css
    shadow_lines = [ln for ln in css.splitlines() if "box-shadow:" in ln]
    assert not any("99 102 241" in ln or "79 70 229" in ln for ln in shadow_lines)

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

    # White text over all gradient stops.
    stops = re.findall(r"#[0-9a-fA-F]{6}", dark["--gradient"])
    assert stops
    for stop in stops:
        assert _contrast("#ffffff", stop) >= 4.5, f"gradient stop {stop}"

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
