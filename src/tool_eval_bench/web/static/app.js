// tool-eval-bench web UI entry point: tab routing, view wiring, and boot.

import { byId, restoreFocus } from "./dom.js";
import { fetchJson, state } from "./state.js";
import {
  deleteRuns,
  initRunsRail,
  loadRunsList,
  renderRunsList,
  scheduleRunsListLoad,
  setSelecting,
  toggleSelectAll,
} from "./runs_rail.js";
import { initInspector, renderInspector, selectRun } from "./inspector.js";
import { initLeaderboard, loadLeaderboardView } from "./leaderboard.js";
import { loadCompareView } from "./compare.js";
import { initLauncher, loadLiveView, openLiveRun, resumeInterruptedRun } from "./launcher.js";
import { initLive, renderLiveObserverPane, setLiveBadge } from "./live.js";

const VIEWS = ["history", "live", "leaderboard", "compare"];
const VIEW_SET = new Set(VIEWS);

function switchView(viewName) {
  if (!VIEW_SET.has(viewName)) return false;
  const active = typeof document !== "undefined" ? document.activeElement : null;
  const nextPanel = byId(`view-${viewName}`);
  const prevPanel = VIEWS.map((view) => byId(`view-${view}`)).find(
    (section) => section && !section.hidden
  );
  const lostFocus = Boolean(
    active && prevPanel && prevPanel !== nextPanel && prevPanel.contains?.(active)
  );
  state.activeView = viewName;
  for (const tab of document.querySelectorAll(".tab")) {
    const isActive = tab.dataset.view === viewName;
    tab.setAttribute("aria-selected", String(isActive));
    tab.tabIndex = isActive ? 0 : -1;
  }
  for (const view of VIEWS) {
    const section = byId(`view-${view}`);
    if (section) section.hidden = view !== viewName;
  }
  if (lostFocus) restoreFocus(nextPanel);
  if (viewName === "leaderboard") loadLeaderboardView();
  else if (viewName === "compare") loadCompareView();
  else if (viewName === "live") loadLiveView();
  return true;
}

function snapshotState() {
  return Object.freeze({
    activeView: state.activeView,
    runs: Object.freeze([...state.runs]),
    scenarioFilter: state.scenarioFilter,
    expandedScenarios: Object.freeze([...state.expandedScenarios]),
    compareFilter: state.compareFilter,
    expandedCompareScenarios: Object.freeze([...state.expandedCompareScenarios]),
    authRequired: state.authRequired,
    liveNavSeq: state.liveNavSeq,
    launching: state.launching,
    resumingRunId: state.resumingRunId,
    live: Object.freeze({
      phase: state.live.phase,
      streamSeq: state.live.streamSeq,
      runId: state.live.runId,
      runStatus: state.live.runStatus,
      model: state.live.model,
      displayModel: state.live.displayModel,
      reviewer: state.live.reviewer,
      displayReviewer: state.live.displayReviewer,
      total: state.live.total,
      managed: state.live.managed,
      persisted: state.live.persisted,
      stoppingRunId: state.live.stoppingRunId,
      errorMessage: state.live.errorMessage,
      resultsCount: state.live.results.length,
      activeScenarioIds: Object.freeze([...state.live.activeScenarios.keys()]),
    }),
    serverProbe: Object.freeze({
      phase: state.serverProbe.phase,
      seq: state.serverProbe.seq,
      attempted: state.serverProbe.attempted,
      models: Object.freeze([...state.serverProbe.models]),
    }),
    reviewerProbe: Object.freeze({
      phase: state.reviewerProbe.phase,
      seq: state.reviewerProbe.seq,
      attempted: state.reviewerProbe.attempted,
      models: Object.freeze([...state.reviewerProbe.models]),
    }),
    reviewerKeyBinding: Object.freeze({
      boundOrigin: state.reviewerKeyBinding.boundOrigin,
      clearedNoticePending: state.reviewerKeyBinding.clearedNoticePending,
    }),
    liveViewInit: Object.freeze({ phase: state.liveViewInit.phase }),
    inspector: Object.freeze({
      phase: state.inspector.phase,
      runId: state.inspector.runId,
      error: state.inspector.error,
      seq: state.inspector.seq,
    }),
    compare: Object.freeze({
      phase: state.compare.phase,
      leftId: state.compare.leftId,
      rightId: state.compare.rightId,
      error: state.compare.error,
      seq: state.compare.seq,
      runsCount: state.compare.runs.length,
    }),
    leaderboard: Object.freeze({
      phase: state.leaderboard.phase,
      cohort: state.leaderboard.cohort,
      query: state.leaderboard.query,
      error: state.leaderboard.error,
      seq: state.leaderboard.seq,
      cohorts: Object.freeze([...state.leaderboard.cohorts]),
    }),
    deleteFlow: Object.freeze({
      phase: state.deleteFlow.phase,
      selected: Object.freeze([...state.deleteFlow.selected]),
    }),
  });
}

function onTabKeydown(ev) {
  const tabs = [...document.querySelectorAll(".tab")];
  const index = tabs.indexOf(ev.currentTarget);
  let next = null;
  if (ev.key === "ArrowRight") next = tabs[(index + 1) % tabs.length];
  else if (ev.key === "ArrowLeft") next = tabs[(index - 1 + tabs.length) % tabs.length];
  else if (ev.key === "Home") next = tabs[0];
  else if (ev.key === "End") next = tabs[tabs.length - 1];
  if (!next) return;
  ev.preventDefault();
  next.focus();
  switchView(next.dataset.view);
}

// Navigation mediator breaking cross-view import cycles.
const nav = {
  switchView,
  openRun(runId) {
    switchView("history");
    selectRun(runId);
  },
  openLiveRun,
  resumeRun: resumeInterruptedRun,
  refreshRuns: loadRunsList,
  onRunsChanged: renderRunsList,
  deleteRuns,
  onRunsDeleted() {
    setLiveBadge(false);
    renderLiveObserverPane();
  },
};

initRunsRail(nav);
initInspector(nav);
initLeaderboard(nav);
initLauncher(nav);
initLive(nav);

window.webWorkbench = Object.freeze({
  get state() {
    return snapshotState();
  },
  switchView,
  loadRunsList,
  selectRun,
  fetchJson,
});

function boot() {
  for (const tab of document.querySelectorAll(".tab")) {
    tab.addEventListener("click", () => switchView(tab.dataset.view));
    tab.addEventListener("keydown", onTabKeydown);
  }
  byId("refresh-all-btn")?.addEventListener("click", () => {
    loadRunsList();
    if (state.activeView === "leaderboard") loadLeaderboardView();
    else if (state.activeView === "compare") loadCompareView();
  });
  byId("history-search")?.addEventListener("input", scheduleRunsListLoad);
  byId("history-status-filter")?.addEventListener("change", () => loadRunsList({ announceResult: true }));
  byId("runs-select-toggle")?.addEventListener("click", () => setSelecting(state.deleteFlow.phase !== "selecting"));
  byId("runs-select-all")?.addEventListener("click", toggleSelectAll);
  byId("runs-delete-selected")?.addEventListener("click", () => {
    if (state.deleteFlow.phase === "deleting") return;
    deleteRuns(state.runs.filter((r) => state.deleteFlow.selected.has(r.run_id)));
  });
  byId("history-type-filter")?.addEventListener("change", () => loadRunsList({ announceResult: true }));
  renderInspector();
  loadRunsList();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot);
} else {
  boot();
}
