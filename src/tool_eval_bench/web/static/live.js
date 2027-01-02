// SSE live observer pane: run progress, active turn cards, and finished scenario table.

import { announce, byId, fmtSeconds, formatDisplayModel, h, icon, isInfraFailure, setButtonBusy, setChildren, splitModel } from "./dom.js";
import { AUTH_RELOGIN_HINT, postJson, recordLiveResult, resetLiveState, state } from "./state.js";
import { chip, emptyState, legend, spacedBanner, tile } from "./components.js";

let nav = null;
let liveShell = null;
let renderScheduled = false;
let pendingRenderFrame = null;

function cancelScheduledLiveRender() {
  if (pendingRenderFrame !== null && typeof cancelAnimationFrame === "function") {
    cancelAnimationFrame(pendingRenderFrame);
  }
  pendingRenderFrame = null;
  renderScheduled = false;
}

function scheduleLiveRender() {
  if (renderScheduled) return;
  if (typeof requestAnimationFrame !== "function") {
    renderLiveObserverPane();
    return;
  }
  renderScheduled = true;
  const scheduledStreamSeq = state.live.streamSeq;
  const handle = requestAnimationFrame(() => {
    pendingRenderFrame = null;
    renderScheduled = false;
    if (state.live.streamSeq !== scheduledStreamSeq) return;
    renderLiveObserverPane();
  });
  pendingRenderFrame = handle ?? null;
}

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

function makeStatCard(label, cls, iconName) {
  const valueEl = h("div", { class: "stat-value", text: "0" });
  const card = h("div", { class: `card stat ${cls || ""}` }, h("div", { class: "stat-label" }, iconName ? icon(iconName) : null, label), valueEl);
  return { card, valueEl };
}

function syncResultTile(el, status, title) {
  el.className = `tile tile-${status}`;
  el.setAttribute("title", title);
  el.setAttribute("aria-label", title);
}

function makeActiveCard(entry, done, total) {
  const active = entry.scenario;
  const sidEl = h("span", { class: "mono muted", text: active.scenario_id });
  const titleEl = h("strong", { text: active.title });
  const catEl = h("span", { class: "chip chip-info", text: `Category ${active.category}` });
  const countEl = h("span", { class: "muted", text: `scenario ${Math.min(done + 1, total)} of ${total}` });
  const turnsList = h("ol", { class: "turns" });
  const waitingEl = h("p", { class: "muted", text: "Waiting for the first turn…" });
  const card = h(
    "div",
    { class: "card now-running", dataset: { activeScenario: active.scenario_id } },
    h("div", { class: "now-head" }, h("span", { class: "eyebrow" }, "Now running"), sidEl, titleEl, catEl, countEl),
    waitingEl
  );
  return {
    card,
    titleEl,
    catEl,
    countEl,
    turnsList,
    waitingEl,
    turnCount: 0,
    hasTurns: false,
    title: active.title,
    category: active.category,
    countText: `scenario ${Math.min(done + 1, total)} of ${total}`,
  };
}

function syncActiveCard(rec, entry, done, total) {
  const active = entry.scenario;
  if (rec.title !== active.title) {
    rec.title = active.title;
    rec.titleEl.textContent = active.title;
  }
  if (rec.category !== active.category) {
    rec.category = active.category;
    rec.catEl.textContent = `Category ${active.category}`;
  }
  const countText = `scenario ${Math.min(done + 1, total)} of ${total}`;
  if (rec.countText !== countText) {
    rec.countText = countText;
    rec.countEl.textContent = countText;
  }
  const turns = entry.turns || [];
  if (turns.length > 0) {
    if (!rec.hasTurns) {
      rec.hasTurns = true;
      if (typeof rec.waitingEl.remove === "function" && typeof rec.card.appendChild === "function") {
        rec.waitingEl.remove();
        rec.card.appendChild(rec.turnsList);
      } else {
        setChildren(rec.card, rec.card.children[0], rec.turnsList);
      }
    }
    if (turns.length < rec.turnCount) {
      rec.turnsList.replaceChildren();
      rec.turnCount = 0;
    }
    for (let i = rec.turnCount; i < turns.length; i += 1) {
      rec.turnsList.appendChild(turnRow(turns[i]));
    }
    rec.turnCount = turns.length;
  }
}

function makeResultRow(r) {
  const infra = isInfraFailure(r);
  const verdictKey = infra ? `excluded:${r.failure_kind || "excluded"}` : String(r.status || "");
  const sidEl = h("td", { class: "mono muted", text: r.scenario_id });
  const titleText = h("span", { class: "cell-title", text: r.title || r.scenario_id });
  const keptChip = h("span", { class: "chip chip-plain", text: "kept" });
  const titleTd = h("td", {}, titleText, r.preserved ? [" ", keptChip] : null);
  const verdictTd = h("td", {}, chip(infra ? "excluded" : r.status, infra ? r.failure_kind || "excluded" : undefined));
  const ptsText = infra ? "–/2" : `${r.points ?? 0}/2`;
  const ptsTd = h("td", { class: "num", text: ptsText });
  const durTd = h("td", { class: "num", text: fmtSeconds(r.duration_seconds) });
  const summaryTd = h("td", { class: "cell-summary", text: r.summary || "" });
  const tr = h("tr", { dataset: { resultScenario: r.scenario_id } }, sidEl, titleTd, verdictTd, ptsTd, durTd, summaryTd);
  return {
    tr,
    titleText,
    keptChip,
    titleTd,
    verdictTd,
    ptsTd,
    durTd,
    summaryTd,
    title: r.title || r.scenario_id,
    preserved: Boolean(r.preserved),
    verdictKey,
    ptsText,
    duration: fmtSeconds(r.duration_seconds),
    summary: r.summary || "",
  };
}

function syncResultRow(rec, r) {
  const infra = isInfraFailure(r);
  const nextTitle = r.title || r.scenario_id;
  const nextPreserved = Boolean(r.preserved);
  if (rec.title !== nextTitle || rec.preserved !== nextPreserved) {
    rec.title = nextTitle;
    rec.preserved = nextPreserved;
    rec.titleText.textContent = nextTitle;
    setChildren(rec.titleTd, rec.titleText, nextPreserved ? [" ", rec.keptChip] : null);
  }
  const nextVerdictKey = infra ? `excluded:${r.failure_kind || "excluded"}` : String(r.status || "");
  if (rec.verdictKey !== nextVerdictKey) {
    rec.verdictKey = nextVerdictKey;
    setChildren(rec.verdictTd, chip(infra ? "excluded" : r.status, infra ? r.failure_kind || "excluded" : undefined));
  }
  const nextPtsText = infra ? "–/2" : `${r.points ?? 0}/2`;
  if (rec.ptsText !== nextPtsText) {
    rec.ptsText = nextPtsText;
    rec.ptsTd.textContent = nextPtsText;
  }
  const nextDur = fmtSeconds(r.duration_seconds);
  if (rec.duration !== nextDur) {
    rec.duration = nextDur;
    rec.durTd.textContent = nextDur;
  }
  const nextSummary = r.summary || "";
  if (rec.summary !== nextSummary) {
    rec.summary = nextSummary;
    rec.summaryTd.textContent = nextSummary;
  }
}

function ensureLiveShell(pane) {
  const runId = state.live.runId;
  if (liveShell && liveShell.pane === pane && liveShell.runId === runId && pane.children[0] === liveShell.hero) {
    return liveShell;
  }
  const rawModel = state.live.model || runId;
  const { org, name } = splitModel(rawModel, state.live.displayModel);
  const ringLabelEl = h("span", { class: "ring-label", text: "0%" });
  const ringEl = h(
    "div",
    { class: "ring tier-info", role: "img", "aria-label": "0 of 1 scenarios done", style: { "--value": 0 } },
    ringLabelEl
  );
  const ringSlot = h("div", { class: "live-ring-slot" }, ringEl);
  const orgEl = h("span", { class: "hero-org", text: org || "", hidden: !org });
  const titleEl = h("h2", { class: "hero-name", tabindex: "-1", text: name, title: rawModel });
  const liveDotEl = h("span", { class: "live-dot", "aria-hidden": "true" });
  const reviewerEl = h("span", { class: "meta-item", title: "Reviewed by a second model", text: "" });
  const runIdEl = h("span", { class: "meta-item mono", text: runId });
  const progressTextEl = h("span", { class: "meta-item progress-text", dataset: { progress: "" }, text: "0/1 (0%)" });
  const unmanagedChipEl = h("span", { class: "chip chip-plain", text: "started by another process" });
  const metaEl = h("div", { class: "hero-meta" });
  const progressEl = h("progress", { class: "visually-hidden", value: 0, max: 1, "aria-label": "Scenarios completed" });
  const barFillEl = h("span", { style: { "--value": 0 } });
  const barEl = h("div", { class: "bar bar-live is-running", role: "presentation" }, barFillEl);
  const barSlot = h("div", { class: "live-bar-slot" }, barEl);
  const heroActions = h("div", { class: "hero-actions" });

  const hero = h(
    "div",
    { class: "card live-hero", dataset: { liveRunId: runId } },
    ringSlot,
    h("div", { class: "hero-title" }, orgEl, titleEl, metaEl, progressEl, barSlot),
    heroActions
  );
  const noteSlot = h("div", { class: "live-note-slot" });
  const statPass = makeStatCard("Passed", "stat-pass", "check");
  const statPartial = makeStatCard("Partial", "stat-partial", "minus");
  const statFail = makeStatCard("Failed", "stat-fail", "x");
  const statRemaining = makeStatCard("Remaining", "", "clock");
  const statsSlot = h(
    "div",
    { class: "live-stats-slot" },
    h("div", { class: "stats" }, statPass.card, statPartial.card, statFail.card, statRemaining.card)
  );
  const nowSlot = h("div", { class: "live-now-slot" });
  const tileGridEl = h("div", { class: "tile-grid", role: "group", "aria-label": "Scenario outcomes so far" });
  const mapSlot = h(
    "div",
    { class: "live-map-slot" },
    h("div", { class: "card card-pad section-spacer" }, h("div", { class: "eyebrow", text: "Scenario map" }), tileGridEl, legend())
  );
  const tableHeading = h("h2", { class: "section-title" }, "Finished scenarios", h("span", { class: "count", text: "newest first" }));
  const emptyRowEl = h("tr", {}, h("td", { colspan: 6, class: "muted", text: "Waiting for the first scenario to finish…" }));
  const tbodyEl = h("tbody", {}, emptyRowEl);
  const tableEl = h(
    "div",
    { class: "table-wrap", tabindex: "0", role: "region", "aria-label": "Finished scenarios" },
    h(
      "table",
      { class: "table" },
      h(
        "thead",
        {},
        h(
          "tr",
          {},
          h("th", { scope: "col", text: "Scenario" }),
          h("th", { scope: "col", text: "Title" }),
          h("th", { scope: "col", text: "Verdict" }),
          h("th", { scope: "col", class: "num", text: "Pts" }),
          h("th", { scope: "col", class: "num", text: "Duration" }),
          h("th", { scope: "col", text: "Summary" })
        )
      ),
      tbodyEl
    )
  );
  const tableSlot = h("div", { class: "live-table-slot" }, tableEl);

  const stopBtn = h(
    "button",
    { type: "button", id: "live-stop-btn", class: "btn btn-danger", onclick: stopLiveRun },
    icon("stop"),
    "Stop"
  );
  const resumeBtn = h(
    "button",
    { type: "button", id: "live-resume-btn", class: "btn btn-primary", onclick: () => nav?.resumeRun(state.live.runId) },
    icon("play"),
    "Resume"
  );
  const inspectBtn = h(
    "button",
    { type: "button", id: "live-inspect-btn", class: "btn btn-primary", onclick: () => nav?.openRun(state.live.runId) },
    icon("arrowRight"),
    "Open in inspector"
  );

  setChildren(pane, hero, noteSlot, statsSlot, nowSlot, mapSlot, tableHeading, tableSlot);
  liveShell = {
    pane,
    runId,
    hero,
    ringEl,
    ringLabelEl,
    orgEl,
    titleEl,
    metaEl,
    liveDotEl,
    reviewerEl,
    runIdEl,
    progressTextEl,
    unmanagedChipEl,
    statusChipEl: null,
    metaKey: "",
    progressEl,
    barEl,
    barFillEl,
    heroActions,
    noteSlot,
    noteKey: "",
    statEls: {
      pass: statPass.valueEl,
      partial: statPartial.valueEl,
      fail: statFail.valueEl,
      remaining: statRemaining.valueEl,
    },
    nowSlot,
    nowCardsById: new Map(),
    tileGridEl,
    resultTilesById: new Map(),
    activeTilesById: new Map(),
    pendingTileEls: [],
    tbodyEl,
    emptyRowEl,
    resultRowsById: new Map(),
    resultOrder: [],
    tableSlot,
    stopBtn,
    resumeBtn,
    inspectBtn,
    actionKey: "",
  };
  return liveShell;
}

export function renderLiveObserverPane() {
  cancelScheduledLiveRender();
  const pane = byId("live-observer-pane");
  if (!pane) return;

  const live = state.live;
  if (!live.runId) {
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
            {
              type: "button",
              class: "btn watch-existing-btn",
              title: r.model,
              dataset: { runId: r.run_id },
              onclick: () => connectLiveStream(r.run_id),
            },
            r.status === "running" ? icon("eye") : icon("pause"),
            `${splitModel(r.model, r.display_model).name} · ${r.status}`
          )
        )
      )
    );
    return;
  }

  const activeElBeforeShell = typeof document !== "undefined" ? document.activeElement : null;
  const hadHeroActionFocusBeforeShell = Boolean(
    activeElBeforeShell && liveShell?.heroActions?.contains?.(activeElBeforeShell)
  );
  const prevShell = liveShell;
  const shell = ensureLiveShell(pane);
  const shellRebuilt = shell !== prevShell;
  const results = live.results;
  const done = results.length;
  const total = live.total || done || 1;
  const pct = Math.min(100, Math.round((done / Math.max(total, 1)) * 100));
  const counts = live.counts || { pass: 0, partial: 0, fail: 0, excluded: 0 };
  const running = live.runStatus === "running";
  const rawModel = live.model || live.runId;
  const { org, name } = splitModel(rawModel, live.displayModel);
  const reviewerLabel = live.reviewer ? formatDisplayModel(live.reviewer, live.displayReviewer) : "";

  shell.orgEl.textContent = org || "";
  shell.orgEl.hidden = !org;
  shell.titleEl.textContent = name;
  shell.titleEl.setAttribute?.("title", rawModel || "");
  shell.progressEl.setAttribute("value", done);
  shell.progressEl.setAttribute("max", total);

  shell.ringEl.style.setProperty("--value", String(pct));
  shell.ringEl.setAttribute("aria-label", `${done} of ${total} scenarios done`);
  shell.ringLabelEl.textContent = `${pct}%`;

  shell.progressTextEl.textContent = `${done}/${total} (${pct}%)`;
  const metaKey = `${running ? 1 : 0}|${live.runStatus}|${reviewerLabel}|${live.managed ? 1 : 0}`;
  if (metaKey !== shell.metaKey) {
    shell.metaKey = metaKey;
    shell.statusChipEl = chip(live.runStatus);
    shell.reviewerEl.textContent = reviewerLabel ? `+ reviewer ${reviewerLabel}` : "";
    shell.reviewerEl.setAttribute?.(
      "title",
      live.reviewer && reviewerLabel !== live.reviewer
        ? `${live.reviewer} — reviewed by a second model`
        : "Reviewed by a second model"
    );
    setChildren(
      shell.metaEl,
      running ? shell.liveDotEl : null,
      shell.statusChipEl,
      // The score belongs to the pair; the heading stays the benchmarked model.
      reviewerLabel ? shell.reviewerEl : null,
      shell.runIdEl,
      shell.progressTextEl,
      live.managed ? null : shell.unmanagedChipEl
    );
  }

  shell.barEl.className = `bar bar-live ${running ? "is-running" : ""}`;
  shell.barFillEl.style.setProperty("--value", String(pct));

  const showStop = running && live.managed;
  const showResume = live.runStatus === "interrupted" && live.persisted;
  const showInspect = live.runStatus === "completed";
  setButtonBusy(shell.stopBtn, live.phase === "stopping" || live.stoppingRunId === live.runId);
  setButtonBusy(shell.resumeBtn, state.resumingRunId === live.runId);
  const actionKey = `${showStop ? 1 : 0}${showResume ? 1 : 0}${showInspect ? 1 : 0}`;
  if (actionKey !== shell.actionKey) {
    const activeElBeforeSwap = typeof document !== "undefined" ? document.activeElement : null;
    const shouldTransferFocus =
      (shellRebuilt && hadHeroActionFocusBeforeShell) ||
      Boolean(activeElBeforeSwap && shell.heroActions.contains?.(activeElBeforeSwap));
    shell.actionKey = actionKey;
    const actions = [];
    if (showStop) actions.push(shell.stopBtn);
    if (showResume) actions.push(shell.resumeBtn);
    if (showInspect) actions.push(shell.inspectBtn);
    setChildren(shell.heroActions, ...actions);
    if (shouldTransferFocus) {
      const target = actions[0] || shell.titleEl;
      target?.focus?.({ preventScroll: true });
    }
  }

  const bannerNote = live.errorMessage || (live.phase === "reconnecting" ? "Connection lost, reconnecting…" : null);
  const noteKey = bannerNote || "";
  if (noteKey !== shell.noteKey) {
    shell.noteKey = noteKey;
    setChildren(shell.noteSlot, bannerNote ? spacedBanner("warn", "info", bannerNote) : null);
  }

  shell.statEls.pass.textContent = String(counts.pass);
  shell.statEls.partial.textContent = String(counts.partial);
  shell.statEls.fail.textContent = String(counts.fail);
  shell.statEls.remaining.textContent = String(Math.max(0, total - done));

  const activeEntries = live.activeScenarios.size
    ? [...live.activeScenarios.values()]
    : live.activeScenario
      ? [{ scenario: live.activeScenario, turns: live.turns }]
      : [];
  const canPatchNow = typeof shell.nowSlot.appendChild === "function";
  const activeIds = new Set();
  const orderedNowCards = [];
  for (const entry of activeEntries) {
    const sid = entry.scenario.scenario_id;
    activeIds.add(sid);
    let rec = shell.nowCardsById.get(sid);
    if (!rec) {
      rec = makeActiveCard(entry, done, total);
      shell.nowCardsById.set(sid, rec);
      if (canPatchNow && typeof rec.card.remove === "function") shell.nowSlot.appendChild(rec.card);
    }
    syncActiveCard(rec, entry, done, total);
    orderedNowCards.push(rec.card);
  }
  let removedNow = false;
  for (const [sid, rec] of shell.nowCardsById) {
    if (!activeIds.has(sid)) {
      shell.nowCardsById.delete(sid);
      if (typeof rec.card.remove === "function") rec.card.remove();
      else removedNow = true;
    }
  }
  if (removedNow || typeof orderedNowCards[0]?.remove !== "function") {
    setChildren(shell.nowSlot, ...orderedNowCards);
  }

  const pending = Math.max(0, total - done - activeEntries.length);
  const canInsertTiles = typeof shell.tileGridEl.insertBefore === "function";
  const orderedTiles = [];
  let tilesDirty = false;
  for (const r of results) {
    const sid = r.scenario_id;
    const infra = isInfraFailure(r);
    const status = r.held_out ? "held" : infra ? "excluded" : r.status;
    const title = `${sid} · ${r.title || ""} · ${infra ? `excluded (${r.failure_kind || "infra"})` : r.status}`;
    let rec = shell.resultTilesById.get(sid);
    if (!rec) {
      const el = tile(status, title, { dataset: { tileScenario: sid } });
      rec = { el, status, title };
      shell.resultTilesById.set(sid, rec);
      tilesDirty = true;
    } else if (rec.status !== status || rec.title !== title) {
      rec.status = status;
      rec.title = title;
      syncResultTile(rec.el, status, title);
    }
    orderedTiles.push(rec.el);
  }
  const nextActiveTileIds = new Set();
  for (const entry of activeEntries) {
    const sid = entry.scenario.scenario_id;
    nextActiveTileIds.add(sid);
    let el = shell.activeTilesById.get(sid);
    if (!el) {
      el = tile("active", `${sid} · running`, { dataset: { tileScenario: sid } });
      shell.activeTilesById.set(sid, el);
      tilesDirty = true;
    }
    orderedTiles.push(el);
  }
  for (const [sid, el] of shell.activeTilesById) {
    if (!nextActiveTileIds.has(sid)) {
      shell.activeTilesById.delete(sid);
      el.remove?.();
      tilesDirty = true;
    }
  }
  while (shell.pendingTileEls.length < pending) {
    const el = tile("pending", "Not started");
    shell.pendingTileEls.push(el);
    tilesDirty = true;
  }
  while (shell.pendingTileEls.length > pending) {
    const el = shell.pendingTileEls.pop();
    el?.remove?.();
    tilesDirty = true;
  }
  orderedTiles.push(...shell.pendingTileEls);
  if (tilesDirty) {
    if (canInsertTiles) {
      for (let i = 0; i < orderedTiles.length; i += 1) {
        const want = orderedTiles[i];
        const cur = shell.tileGridEl.children[i];
        if (cur !== want) shell.tileGridEl.insertBefore(want, cur || null);
      }
    } else {
      setChildren(shell.tileGridEl, ...orderedTiles);
    }
  }

  const canInsertRows = typeof shell.tbodyEl.insertBefore === "function";
  let rowsOrderDirty = false;
  for (let i = 0; i < results.length; i += 1) {
    const r = results[i];
    const sid = r.scenario_id;
    const existing = shell.resultRowsById.get(sid);
    if (existing) {
      syncResultRow(existing, r);
    } else {
      const rec = makeResultRow(r);
      shell.resultRowsById.set(sid, rec);
      shell.resultOrder.unshift(sid);
      rowsOrderDirty = true;
      if (canInsertRows) {
        if (shell.emptyRowEl.parentNode === shell.tbodyEl && typeof shell.emptyRowEl.remove === "function") {
          shell.emptyRowEl.remove();
        }
        shell.tbodyEl.insertBefore(rec.tr, shell.tbodyEl.firstChild || null);
      }
    }
  }
  if (!results.length) {
    setChildren(shell.tbodyEl, shell.emptyRowEl);
  } else if (rowsOrderDirty && !canInsertRows) {
    setChildren(shell.tbodyEl, ...shell.resultOrder.map((sid) => shell.resultRowsById.get(sid).tr));
  }
}

function phaseFromStatus(status) {
  if (status === "completed" || status === "interrupted" || status === "disconnected") {
    return status;
  }
  return state.live.eventSource ? "streaming" : "connecting";
}

function syncActiveScenario(preferredId) {
  const entries = [...state.live.activeScenarios.values()];
  if (!entries.length) {
    state.live.activeScenario = null;
    state.live.turns = [];
    return;
  }
  const chosen = (preferredId && state.live.activeScenarios.get(preferredId)) || entries[entries.length - 1];
  state.live.activeScenario = chosen.scenario;
  state.live.turns = chosen.turns;
}

async function stopLiveRun() {
  const live = state.live;
  const runId = live.runId;
  if (!runId || live.phase === "stopping" || live.stoppingRunId === runId) return;
  const streamSeq = live.streamSeq;
  const prevPhase = live.phase;
  live.stoppingRunId = runId;
  live.phase = "stopping";
  const stopBtn = byId("live-stop-btn");
  setButtonBusy(stopBtn, true);
  try {
    await postJson(`/api/runs/${encodeURIComponent(runId)}/stop`);
  } catch (err) {
    if (state.live.streamSeq !== streamSeq || state.live.runId !== runId) return;
    if (state.live.stoppingRunId === runId) state.live.stoppingRunId = null;
    if (state.live.phase === "stopping") {
      state.live.phase =
        prevPhase === "reconnecting"
          ? "reconnecting"
          : state.live.eventSource
            ? "streaming"
            : "connecting";
    }
    state.live.errorMessage = `Could not stop the run: ${err.message}`;
    announce(state.live.errorMessage, { assertive: true });
    renderLiveObserverPane();
    return;
  }
  if (state.live.streamSeq !== streamSeq || state.live.runId !== runId) return;
  if (state.live.stoppingRunId === runId) state.live.stoppingRunId = null;
  const prevEs = state.live.eventSource;
  state.live.eventSource = null;
  // Advance streamSeq before closing so trailing EventSource callbacks are ignored.
  state.live.streamSeq += 1;
  if (prevEs) {
    prevEs.close();
  }
  state.live.runStatus = "interrupted";
  state.live.phase = "interrupted";
  state.live.activeScenarios.clear();
  state.live.activeScenario = null;
  state.live.turns = [];
  setLiveBadge(false);
  announce(`Run ${runId} interrupted.`);
  cancelScheduledLiveRender();
  renderLiveObserverPane();
  nav?.refreshRuns();
}

export function connectLiveStream(runId, initialMeta) {
  cancelScheduledLiveRender();
  resetLiveState({
    runId,
    status: "running",
    model: initialMeta?.model || runId,
    displayModel: initialMeta?.displayModel || null,
    reviewer: initialMeta?.reviewer || null,
    displayReviewer: initialMeta?.displayReviewer || null,
    total: initialMeta?.total || 0,
  });
  const streamSeq = state.live.streamSeq;
  setLiveBadge(true);
  renderLiveObserverPane();

  const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events`);
  state.live.eventSource = es;
  state.live.phase = "streaming";
  const isCurrent = () =>
    state.live.eventSource === es && state.live.streamSeq === streamSeq && state.live.runId === runId;

  const finish = (status, note) => {
    if (!isCurrent()) return;
    cancelScheduledLiveRender();
    state.live.eventSource = null;
    state.live.streamSeq += 1;
    es.close();
    if (status) {
      state.live.runStatus = status;
      state.live.phase = phaseFromStatus(status);
    } else if (state.live.phase === "reconnecting" || state.live.phase === "stopping") {
      state.live.phase = "idle";
    }
    state.live.activeScenarios.clear();
    state.live.activeScenario = null;
    state.live.turns = [];
    state.live.stoppingRunId = null;
    state.live.errorMessage = note || null;
    setLiveBadge(false);
    if (note) announce(note, { assertive: status === "disconnected" });
    else if (status) announce(`Run ${runId} ${status}.`);
    renderLiveObserverPane();
    nav?.refreshRuns();
  };

  es.addEventListener("run_started", (ev) => {
    if (!isCurrent()) return;
    const data = JSON.parse(ev.data);
    if (data.model) state.live.model = data.model;
    state.live.displayModel = data.display_model || (data.model ? null : state.live.displayModel);
    if (data.reviewer_model) state.live.reviewer = data.reviewer_model;
    state.live.displayReviewer =
      data.display_reviewer_model || (data.reviewer_model ? null : state.live.displayReviewer);
    state.live.total = data.total || state.live.total;
    state.live.runStatus = data.status || "running";
    state.live.managed = data.managed !== false;
    if (state.live.phase !== "stopping") {
      state.live.phase = phaseFromStatus(state.live.runStatus);
    }
    state.live.errorMessage = null;
    renderLiveObserverPane();
  });

  es.addEventListener("scenario_start", (ev) => {
    if (!isCurrent()) return;
    const data = JSON.parse(ev.data);
    const sid = data.scenario_id;
    if (!sid) return;
    state.live.activeScenarios.set(sid, { scenario: data, turns: [] });
    syncActiveScenario(sid);
    state.live.total = data.total || state.live.total;
    scheduleLiveRender();
  });

  es.addEventListener("scenario_turn", (ev) => {
    if (!isCurrent()) return;
    const data = JSON.parse(ev.data);
    const sid = data.scenario_id;
    if (!sid) return;
    let entry = state.live.activeScenarios.get(sid);
    if (!entry) {
      entry = { scenario: { scenario_id: sid, title: sid, category: "?" }, turns: [] };
      state.live.activeScenarios.set(sid, entry);
    }
    entry.turns.push(data);
    syncActiveScenario(state.live.activeScenario?.scenario_id || sid);
    scheduleLiveRender();
  });

  es.addEventListener("scenario_result", (ev) => {
    if (!isCurrent()) return;
    const data = JSON.parse(ev.data);
    const sid = data.scenario_id || data.result?.scenario_id;
    if (!sid) return;
    // Preserved results replayed for a resume do not end the active scenario.
    if (!data.preserved) {
      state.live.activeScenarios.delete(sid);
      syncActiveScenario(
        state.live.activeScenario && state.live.activeScenario.scenario_id !== sid
          ? state.live.activeScenario.scenario_id
          : null
      );
    }
    if (data.result) {
      const baseItem = data.result.scenario_id ? data.result : { ...data.result, scenario_id: sid };
      const item = data.preserved ? { ...baseItem, preserved: true } : baseItem;
      recordLiveResult(item);
    }
    scheduleLiveRender();
  });

  es.addEventListener("run_complete", () => {
    if (isCurrent()) finish("completed");
  });

  es.addEventListener("run_interrupted", (ev) => {
    if (!isCurrent()) return;
    const data = JSON.parse(ev.data);
    if (data.persisted === false) state.live.persisted = false;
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
    } else if (state.live.phase !== "stopping") {
      state.live.phase = "reconnecting";
      renderLiveObserverPane();
    }
  };
  es.onopen = () => {
    if (!isCurrent()) return;
    if (state.live.phase === "reconnecting") {
      state.live.phase = "streaming";
      renderLiveObserverPane();
    }
  };
}
