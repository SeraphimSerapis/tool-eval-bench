// SSE live observer pane: run progress, active turn cards, and finished scenario table.

import { announce, byId, fmtSeconds, h, icon, setChildren, splitModel } from "./dom.js";
import { AUTH_RELOGIN_HINT, postJson, resetLiveState, state } from "./state.js";
import { bar, chip, emptyState, legend, renderTable, ring, spacedBanner, stat, tile } from "./components.js";

let nav = null;
let liveShell = null;

export function initLive(navApi) {
  nav = navApi;
}

export function setLiveBadge(on) {
  const badge = byId("live-active-badge");
  if (badge) badge.hidden = !on;
}

function turnRow(t) {
  const calls = (t.tool_calls || []).map((c) => `${c.name}(${JSON.stringify(c.arguments || {})})`).join(", ");
  const text = calls || t.content || "[completed]";
  return h(
    "li",
    { class: "turn" },
    icon(calls ? "wrench" : "message"),
    h("span", { class: "mono muted", text: `T${t.turn}` }),
    h("span", { class: "turn-text", text: text.length > 400 ? `${text.slice(0, 400)}…` : text }),
    h("span", { class: "mono muted", text: t.latency_ms !== undefined && t.latency_ms !== null ? `${Math.round(t.latency_ms)}ms` : "" })
  );
}

function ensureLiveShell(pane) {
  if (liveShell && liveShell.pane === pane && liveShell.runId === state.liveRunId && pane.children[0] === liveShell.hero) {
    return liveShell;
  }
  const { org, name } = splitModel(state.liveModel || state.liveRunId);
  const ringSlot = h("div", { class: "live-ring-slot" });
  const orgEl = h("span", { class: "hero-org", text: org || "", hidden: !org });
  const titleEl = h("h2", { class: "hero-name", text: name });
  const metaEl = h("div", { class: "hero-meta" });
  const progressEl = h("progress", { class: "visually-hidden", value: 0, max: 1, "aria-label": "Scenarios completed" });
  const barSlot = h("div", { class: "live-bar-slot" });
  const heroActions = h("div", { class: "hero-actions" });

  const hero = h(
    "div",
    { class: "card live-hero", dataset: { liveRunId: state.liveRunId } },
    ringSlot,
    h("div", { class: "hero-title" }, orgEl, titleEl, metaEl, progressEl, barSlot),
    heroActions
  );
  const noteSlot = h("div", { class: "live-note-slot" });
  const statsSlot = h("div", { class: "live-stats-slot" });
  const nowSlot = h("div", { class: "live-now-slot" });
  const mapSlot = h("div", { class: "live-map-slot" });
  const tableHeading = h("h2", { class: "section-title" }, "Finished scenarios", h("span", { class: "count", text: "newest first" }));
  const tableSlot = h("div", { class: "live-table-slot" });

  const stopBtn = h(
    "button",
    { type: "button", id: "live-stop-btn", class: "btn btn-danger", onclick: stopLiveRun },
    icon("stop"),
    "Stop"
  );
  const resumeBtn = h(
    "button",
    { type: "button", id: "live-resume-btn", class: "btn btn-primary", onclick: () => nav?.resumeRun(state.liveRunId) },
    icon("play"),
    "Resume"
  );
  const inspectBtn = h(
    "button",
    { type: "button", id: "live-inspect-btn", class: "btn btn-primary", onclick: () => nav?.openRun(state.liveRunId) },
    icon("arrowRight"),
    "Open in inspector"
  );

  setChildren(pane, hero, noteSlot, statsSlot, nowSlot, mapSlot, tableHeading, tableSlot);
  liveShell = {
    pane,
    runId: state.liveRunId,
    hero,
    ringSlot,
    orgEl,
    titleEl,
    metaEl,
    progressEl,
    barSlot,
    heroActions,
    noteSlot,
    statsSlot,
    nowSlot,
    mapSlot,
    tableSlot,
    stopBtn,
    resumeBtn,
    inspectBtn,
    actionKey: "",
  };
  return liveShell;
}

export function renderLiveObserverPane() {
  const pane = byId("live-observer-pane");
  if (!pane) return;

  if (!state.liveRunId) {
    liveShell = null;
    const watchable = state.runs.filter((r) => r.status === "running" || r.status === "interrupted");
    setChildren(
      pane,
      emptyState(
        "activity",
        "Live run observer",
        "Start a run on the left, or follow one that is already going, including runs started from the CLI.",
        ...watchable.map((r) =>
          h(
            "button",
            { type: "button", class: "btn watch-existing-btn", dataset: { runId: r.run_id }, onclick: () => connectLiveStream(r.run_id) },
            r.status === "running" ? icon("eye") : icon("pause"),
            `${splitModel(r.model).name} · ${r.status}`
          )
        )
      )
    );
    return;
  }

  const shell = ensureLiveShell(pane);
  const results = state.liveResults;
  const done = results.length;
  const total = state.liveTotal || done || 1;
  const pct = Math.min(100, Math.round((done / Math.max(total, 1)) * 100));
  const passes = results.filter((r) => r.status === "pass").length;
  const partials = results.filter((r) => r.status === "partial").length;
  const fails = results.filter((r) => r.status === "fail").length;
  const running = state.liveRunStatus === "running";
  const { org, name } = splitModel(state.liveModel || state.liveRunId);

  shell.orgEl.textContent = org || "";
  shell.orgEl.hidden = !org;
  shell.titleEl.textContent = name;
  shell.progressEl.setAttribute("value", done);
  shell.progressEl.setAttribute("max", total);

  setChildren(shell.ringSlot, ring(pct, { tier: "tier-info", label: `${pct}%`, title: `${done} of ${total} scenarios done` }));
  setChildren(
    shell.metaEl,
    running ? h("span", { class: "live-dot", "aria-hidden": "true" }) : null,
    chip(state.liveRunStatus),
    // The score belongs to the pair; the heading stays the benchmarked model.
    state.liveReviewer
      ? h("span", { class: "meta-item", title: "Reviewed by a second model", text: `+ reviewer ${state.liveReviewer}` })
      : null,
    h("span", { class: "meta-item mono", text: state.liveRunId }),
    h("span", { class: "meta-item progress-text", dataset: { progress: "" }, text: `${done}/${total} (${pct}%)` }),
    state.liveManaged ? null : h("span", { class: "chip chip-plain", text: "started by another process" })
  );
  setChildren(shell.barSlot, bar(pct, `bar-live ${running ? "is-running" : ""}`));

  const showStop = running && state.liveManaged;
  const showResume = state.liveRunStatus === "interrupted" && state.livePersisted;
  const showInspect = state.liveRunStatus === "completed";
  shell.stopBtn.disabled = state.liveStoppingRunId === state.liveRunId;
  shell.resumeBtn.disabled = state.resumingRunId === state.liveRunId;
  const actionKey = `${showStop ? 1 : 0}${showResume ? 1 : 0}${showInspect ? 1 : 0}`;
  if (actionKey !== shell.actionKey) {
    shell.actionKey = actionKey;
    const actions = [];
    if (showStop) actions.push(shell.stopBtn);
    if (showResume) actions.push(shell.resumeBtn);
    if (showInspect) actions.push(shell.inspectBtn);
    setChildren(shell.heroActions, ...actions);
  }

  const bannerNote = state.liveNote || (state.liveReconnecting ? "Connection lost, reconnecting…" : null);
  setChildren(shell.noteSlot, bannerNote ? spacedBanner("warn", "info", bannerNote) : null);
  setChildren(
    shell.statsSlot,
    h(
      "div",
      { class: "stats" },
      stat("Passed", passes, { cls: "stat-pass", icon: "check" }),
      stat("Partial", partials, { cls: "stat-partial", icon: "minus" }),
      stat("Failed", fails, { cls: "stat-fail", icon: "x" }),
      stat("Remaining", Math.max(0, total - done), { icon: "clock" })
    )
  );

  const activeEntries = state.liveActiveScenarios.size
    ? [...state.liveActiveScenarios.values()]
    : state.liveActiveScenario
      ? [{ scenario: state.liveActiveScenario, turns: state.liveTurns }]
      : [];
  const nowCards = activeEntries.map((entry) => {
    const active = entry.scenario;
    const turns = entry.turns || [];
    return h(
      "div",
      { class: "card now-running" },
      h(
        "div",
        { class: "now-head" },
        h("span", { class: "eyebrow" }, "Now running"),
        h("span", { class: "mono muted", text: active.scenario_id }),
        h("strong", { text: active.title }),
        h("span", { class: "chip chip-info", text: `Category ${active.category}` }),
        h("span", { class: "muted", text: `scenario ${Math.min(done + 1, total)} of ${total}` })
      ),
      turns.length ? h("ol", { class: "turns" }, turns.map(turnRow)) : h("p", { class: "muted", text: "Waiting for the first turn…" })
    );
  });
  setChildren(shell.nowSlot, ...nowCards);

  const pending = Math.max(0, total - done - activeEntries.length);
  const map = h(
    "div",
    { class: "card card-pad section-spacer" },
    h("div", { class: "eyebrow", text: "Scenario map" }),
    h(
      "div",
      { class: "tile-grid", role: "group", "aria-label": "Scenario outcomes so far" },
      results.map((r) => tile(r.held_out ? "held" : r.status, `${r.scenario_id} · ${r.title || ""} · ${r.status}`)),
      activeEntries.map((entry) => tile("active", `${entry.scenario.scenario_id} · running`)),
      Array.from({ length: pending }, () => tile("pending", "Not started"))
    ),
    legend()
  );
  setChildren(shell.mapSlot, map);

  const recent = results.slice().reverse();
  const table = renderTable(
    ["Scenario", "Title", "Verdict", { text: "Pts", cls: "num" }, { text: "Duration", cls: "num" }, "Summary"],
    recent.map((r) =>
      h(
        "tr",
        {},
        h("td", { class: "mono muted", text: r.scenario_id }),
        h("td", {}, h("span", { class: "cell-title", text: r.title || r.scenario_id }), r.preserved ? [" ", h("span", { class: "chip chip-plain", text: "kept" })] : null),
        h("td", {}, chip(r.status)),
        h("td", { class: "num", text: `${r.points ?? 0}/2` }),
        h("td", { class: "num", text: fmtSeconds(r.duration_seconds) }),
        h("td", { class: "cell-summary", text: r.summary || "" })
      )
    ),
    { emptyText: "Waiting for the first scenario to finish…", ariaLabel: "Finished scenarios" }
  );
  setChildren(shell.tableSlot, table);
}

function syncActiveScenario(preferredId) {
  const entries = [...state.liveActiveScenarios.values()];
  if (!entries.length) {
    state.liveActiveScenario = null;
    state.liveTurns = [];
    return;
  }
  const chosen = (preferredId && state.liveActiveScenarios.get(preferredId)) || entries[entries.length - 1];
  state.liveActiveScenario = chosen.scenario;
  state.liveTurns = chosen.turns;
}

async function stopLiveRun() {
  const runId = state.liveRunId;
  if (!runId || state.liveStoppingRunId === runId) return;
  const streamSeq = state.liveStreamSeq;
  state.liveStoppingRunId = runId;
  const stopBtn = byId("live-stop-btn");
  if (stopBtn) stopBtn.disabled = true;
  try {
    await postJson(`/api/runs/${encodeURIComponent(runId)}/stop`);
  } catch (err) {
    if (state.liveStreamSeq !== streamSeq || state.liveRunId !== runId) return;
    if (state.liveStoppingRunId === runId) state.liveStoppingRunId = null;
    state.liveNote = `Could not stop the run: ${err.message}`;
    announce(state.liveNote, { assertive: true });
    renderLiveObserverPane();
    return;
  }
  if (state.liveStreamSeq !== streamSeq || state.liveRunId !== runId) return;
  if (state.liveStoppingRunId === runId) state.liveStoppingRunId = null;
  if (state.eventSource) {
    const prevEs = state.eventSource;
    state.eventSource = null;
    prevEs.close();
  }
  state.liveReconnecting = false;
  state.liveRunStatus = "interrupted";
  state.liveActiveScenarios.clear();
  state.liveActiveScenario = null;
  state.liveTurns = [];
  setLiveBadge(false);
  announce(`Run ${runId} interrupted.`);
  renderLiveObserverPane();
  nav?.refreshRuns();
}

export function connectLiveStream(runId, initialMeta) {
  resetLiveState({
    runId,
    status: "running",
    model: initialMeta?.model || runId,
    reviewer: initialMeta?.reviewer || null,
    total: initialMeta?.total || 0,
  });
  const streamSeq = state.liveStreamSeq;
  setLiveBadge(true);
  renderLiveObserverPane();

  const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events`);
  state.eventSource = es;
  const isCurrent = () =>
    state.eventSource === es && state.liveStreamSeq === streamSeq && state.liveRunId === runId;

  const finish = (status, note) => {
    if (!isCurrent()) return;
    state.eventSource = null;
    es.close();
    if (status) state.liveRunStatus = status;
    state.liveActiveScenarios.clear();
    state.liveActiveScenario = null;
    state.liveTurns = [];
    state.liveStoppingRunId = null;
    state.liveReconnecting = false;
    state.liveNote = note || null;
    setLiveBadge(false);
    if (note) announce(note, { assertive: status === "disconnected" });
    else if (status) announce(`Run ${runId} ${status}.`);
    renderLiveObserverPane();
    nav?.refreshRuns();
  };

  es.addEventListener("run_started", (ev) => {
    if (!isCurrent()) return;
    const data = JSON.parse(ev.data);
    state.liveModel = data.model || state.liveModel;
    state.liveReviewer = data.reviewer_model || state.liveReviewer;
    state.liveTotal = data.total || state.liveTotal;
    state.liveRunStatus = data.status || "running";
    state.liveManaged = data.managed !== false;
    state.liveReconnecting = false;
    state.liveNote = null;
    renderLiveObserverPane();
  });

  es.addEventListener("scenario_start", (ev) => {
    if (!isCurrent()) return;
    const data = JSON.parse(ev.data);
    const sid = data.scenario_id;
    if (sid) state.liveActiveScenarios.set(sid, { scenario: data, turns: [] });
    syncActiveScenario(sid);
    state.liveTotal = data.total || state.liveTotal;
    renderLiveObserverPane();
  });

  es.addEventListener("scenario_turn", (ev) => {
    if (!isCurrent()) return;
    const data = JSON.parse(ev.data);
    const sid = data.scenario_id;
    if (sid) {
      let entry = state.liveActiveScenarios.get(sid);
      if (!entry) {
        entry = { scenario: { scenario_id: sid, title: sid, category: "?" }, turns: [] };
        state.liveActiveScenarios.set(sid, entry);
      }
      entry.turns.push(data);
      syncActiveScenario(state.liveActiveScenario?.scenario_id || sid);
    } else {
      state.liveTurns.push(data);
    }
    renderLiveObserverPane();
  });

  es.addEventListener("scenario_result", (ev) => {
    if (!isCurrent()) return;
    const data = JSON.parse(ev.data);
    const sid = data.scenario_id || data.result?.scenario_id;
    // Preserved results replayed for a resume do not end the active scenario.
    if (!data.preserved && sid) {
      state.liveActiveScenarios.delete(sid);
      syncActiveScenario(
        state.liveActiveScenario && state.liveActiveScenario.scenario_id !== sid
          ? state.liveActiveScenario.scenario_id
          : null
      );
    }
    if (data.result) {
      const item = data.preserved ? { ...data.result, preserved: true } : data.result;
      const existingIdx = state.liveResults.findIndex((r) => r.scenario_id === item.scenario_id);
      if (existingIdx >= 0) state.liveResults[existingIdx] = item;
      else state.liveResults.push(item);
    }
    renderLiveObserverPane();
  });

  es.addEventListener("run_complete", () => {
    if (isCurrent()) finish("completed");
  });

  es.addEventListener("run_interrupted", (ev) => {
    if (!isCurrent()) return;
    const data = JSON.parse(ev.data);
    if (data.persisted === false) state.livePersisted = false;
    const reason = data.reason && data.reason !== "interrupted" ? data.reason : null;
    finish("interrupted", reason ? `Run stopped: ${reason}` : null);
  });

  // Named stream_error rather than "error", which EventSource reserves for
  // connection failures.
  es.addEventListener("stream_error", (ev) => {
    if (isCurrent()) finish("disconnected", JSON.parse(ev.data).error || "The live stream reported an error.");
  });

  es.addEventListener("stream_idle", (ev) => {
    if (isCurrent()) finish("disconnected", JSON.parse(ev.data).message || "The live stream stopped after a long idle period.");
  });

  // EventSource reconnects on its own after a dropped connection, and the
  // server replays the run's history, so only a permanent failure ends it.
  es.onerror = () => {
    if (!isCurrent()) return;
    if (es.readyState === EventSource.CLOSED) {
      finish(
        "disconnected",
        state.authRequired
          ? `Live stream closed. ${AUTH_RELOGIN_HINT}`
          : "Live stream closed. If the server restarted, open the new link printed by tool-eval-bench serve, or reopen the run to keep watching."
      );
    } else {
      state.liveReconnecting = true;
      renderLiveObserverPane();
    }
  };
  es.onopen = () => {
    if (!isCurrent()) return;
    if (state.liveReconnecting) {
      state.liveReconnecting = false;
      renderLiveObserverPane();
    }
  };
}
