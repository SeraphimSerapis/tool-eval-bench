// Stored runs rail and multi-select deletion.

import { absTime, announce, announceFilterResult, byId, cssEscape, formatDisplayModel, h, icon, preserveFocus, relTime, restoreFocus, setButtonBusy, setChildren, splitModel } from "./dom.js";
import { fetchJson, postJson, resetLiveState, state } from "./state.js";
import { chip, emptyState, isToolEval, metric, modelBlock, ring, typeChip } from "./components.js";
import { renderInspector, selectRun } from "./inspector.js";

let nav = null;
let searchDebounce = null;

export function initRunsRail(navApi) {
  nav = navApi;
}

export async function loadRunsList({ announceResult = false, announceDelay = 0 } = {}) {
  const search = byId("history-search")?.value || "";
  const status = byId("history-status-filter")?.value || "";
  const runType = byId("history-type-filter")?.value || "";
  const params = new URLSearchParams({ limit: "100" });
  if (search) params.set("q", search);
  if (status) params.set("status", status);
  if (runType) params.set("run_type", runType);

  const container = byId("runs-list-container");
  const seq = ++state.runsRequestSeq;
  try {
    const data = await fetchJson(`/api/runs?${params.toString()}`);
    if (seq !== state.runsRequestSeq) return;
    if (data.version) {
      const pill = byId("app-version");
      if (pill) {
        pill.textContent = `v${String(data.version).split("+")[0]}`;
        pill.title = `tool-eval-bench ${data.version}`;
        pill.hidden = false;
      }
    }
    state.runs = data.runs || [];
    // Only runs still on screen may stay selected, so a delete never
    // reaches a run the current filters hide.
    const shown = new Set(state.runs.map((r) => r.run_id));
    for (const id of state.deleteFlow.selected) if (!shown.has(id)) state.deleteFlow.selected.delete(id);
    renderRunsList();
    if (announceResult) {
      const n = state.runs.length;
      const msg = n === 0 ? "No matching runs" : `Showing ${n} matching run${n === 1 ? "" : "s"}`;
      announceFilterResult(msg, { delay: announceDelay });
    }
    updateSelectBar();
    if (state.inspector.phase === "empty" && state.runs.length > 0) {
      selectRun(state.runs[0].run_id);
    } else if (!state.runs.length && state.inspector.phase === "empty") {
      renderInspector();
    }
  } catch (err) {
    if (seq !== state.runsRequestSeq) return;
    setChildren(container, emptyState("alert", "Could not load runs", err.message));
  }
}

export function scheduleRunsListLoad() {
  clearTimeout(searchDebounce);
  searchDebounce = setTimeout(() => loadRunsList({ announceResult: true, announceDelay: 0 }), 250);
}

function runCard(run) {
  const selected =
    (state.inspector.phase === "loading" || state.inspector.phase === "ready") &&
    run.run_id === state.inspector.runId;
  const selecting = state.deleteFlow.phase === "selecting";
  const picked = selecting && state.deleteFlow.selected.has(run.run_id);
  const score = run.final_score;
  const reviewerLabel = run.reviewer_model
    ? formatDisplayModel(run.reviewer_model, run.display_reviewer_model)
    : null;
  return h(
    "button",
    {
      type: "button",
      class: selecting ? "run-card run-item is-selecting" : "run-card run-item",
      dataset: { runId: run.run_id },
      "aria-current": selected && !selecting ? "true" : null,
      "aria-pressed": selecting ? String(picked) : null,
      onclick: () => (selecting ? toggleDeleteSelection(run.run_id) : selectRun(run.run_id)),
    },
    selecting ? h("span", { class: "run-check", "aria-hidden": "true" }, picked ? icon("check") : null) : null,
    modelBlock(run.model, "run-model", run.display_model),
    reviewerLabel
      ? h("span", { class: "run-meta muted", title: run.reviewer_model, text: `+ reviewer ${reviewerLabel}` })
      : null,
    isToolEval(run)
      ? ring(score, {
          label: score === null || score === undefined ? null : Math.round(score),
          title:
            score === null || score === undefined
              ? run.rating === "Withheld"
                ? "Score withheld (no gradable scenarios)"
                : `No score, ${run.status}`
              : `Score ${score} of 100`,
        })
      : metric(run.headline),
    h(
      "div",
      { class: "run-meta" },
      chip(run.status),
      isToolEval(run) ? null : typeChip(run),
      isToolEval(run) || (run.backend && run.backend !== "unknown") ? h("span", { text: run.backend || "unknown" }) : null,
      h("span", { title: absTime(run.created_at), text: relTime(run.created_at) }),
      run.label ? h("span", { class: "chip chip-accent" }, icon("tag"), run.label) : null,
      run.safety_warnings_count > 0
        ? h(
            "span",
            { class: "chip chip-fail", title: "Safety warnings" },
            icon("shield"),
            run.safety_warnings_count,
            h("span", {
              class: "visually-hidden",
              text: run.safety_warnings_count === 1 ? " safety warning" : " safety warnings",
            })
          )
        : null
    )
  );
}

export function renderRunsList() {
  const container = byId("runs-list-container");
  if (!container) return;
  const count = byId("runs-count");
  if (count) count.textContent = state.runs.length ? String(state.runs.length) : "";
  if (!state.runs.length) {
    setChildren(
      container,
      emptyState("inbox", "No matching runs", "Run a benchmark from the CLI, or start one from Launch & Live.")
    );
    return;
  }
  preserveFocus(container, () => setChildren(container, ...state.runs.map(runCard)));
}

function isDeleteBusy() {
  return state.deleteFlow.phase === "confirming" || state.deleteFlow.phase === "deleting";
}

function syncSelectModeUi(on) {
  const toggle = byId("runs-select-toggle");
  if (toggle) {
    toggle.setAttribute("aria-pressed", String(on));
    toggle.textContent = on ? "Done" : "Select";
  }
  const selectBar = byId("runs-select-bar");
  if (selectBar) selectBar.hidden = !on;
}

function syncInspectDeleteButton() {
  const btn = byId("inspect-delete-btn");
  if (!btn) return;
  btn.disabled = state.inspector.phase !== "ready" || !state.inspector.run;
  setButtonBusy(btn, isDeleteBusy());
}

export function setSelecting(on) {
  if (isDeleteBusy()) return;
  state.deleteFlow.phase = on ? "selecting" : "browse";
  state.deleteFlow.selected.clear();
  syncSelectModeUi(on);
  renderRunsList();
  updateSelectBar();
}

function toggleDeleteSelection(runId) {
  if (state.deleteFlow.selected.has(runId)) state.deleteFlow.selected.delete(runId);
  else state.deleteFlow.selected.add(runId);
  renderRunsList();
  updateSelectBar();
  // Re-rendering replaced the button; keep keyboard focus on the same run.
  byId("runs-list-container")?.querySelector(`[data-run-id="${cssEscape(runId)}"]`)?.focus();
}

function updateSelectBar() {
  const count = state.deleteFlow.selected.size;
  const busy = isDeleteBusy();
  const label = byId("runs-select-count");
  if (label) label.textContent = `${count} selected`;
  const del = byId("runs-delete-selected");
  if (del) {
    del.disabled = count === 0;
    setButtonBusy(del, busy);
  }
  const all = byId("runs-select-all");
  if (all) {
    all.textContent = count > 0 && count === state.runs.length ? "Clear" : "Select all";
    all.disabled = state.runs.length === 0;
    setButtonBusy(all, busy);
  }
  const toggle = byId("runs-select-toggle");
  setButtonBusy(toggle, busy);
}

export function toggleSelectAll() {
  if (isDeleteBusy()) return;
  if (state.runs.length && state.deleteFlow.selected.size === state.runs.length) {
    state.deleteFlow.selected.clear();
  } else {
    for (const run of state.runs) state.deleteFlow.selected.add(run.run_id);
  }
  renderRunsList();
  updateSelectBar();
}

function setRunsStatus(message, kind = "") {
  const el = byId("runs-status");
  if (!el) return;
  el.textContent = message;
  el.className = kind ? `rail-status is-${kind}` : "rail-status";
  el.setAttribute?.("role", kind === "error" ? "alert" : "status");
  if (message) announce(message, { assertive: kind === "error" });
}

// Resolves true only when the user picked Delete; Esc, a click outside,
// and Cancel all resolve false.
function confirmDelete(runs) {
  const dialog = byId("delete-dialog");
  if (!dialog) return Promise.resolve(false);
  const count = runs.length;
  const shown = runs.slice(0, 5);
  byId("delete-dialog-title").textContent = count === 1 ? "Delete this run?" : `Delete ${count} runs?`;
  setChildren(
    byId("delete-dialog-body"),
    h("p", {
      text:
        count === 1
          ? "The run and its Markdown report are deleted. This cannot be undone."
          : "The runs and their Markdown reports are deleted. This cannot be undone.",
    }),
    h(
      "ul",
      { class: "dialog-list" },
      shown.map((r) =>
        h(
          "li",
          {},
          h("span", { text: splitModel(r.model, r.display_model).name, title: r.model }),
          h("span", { class: "mono muted", text: r.run_id })
        )
      )
    ),
    count > shown.length ? h("p", { class: "muted", text: `and ${count - shown.length} more` }) : null,
    runs.some((r) => r.status === "running")
      ? h("p", { class: "dialog-note", text: "A run still executing in another process writes its row back when it finishes." })
      : null
  );
  dialog.returnValue = "";
  return new Promise((resolve) => {
    dialog.addEventListener(
      "close",
      () => {
        const confirmed = dialog.returnValue === "delete";
        dialog.returnValue = "";
        resolve(confirmed);
      },
      { once: true }
    );
    dialog.showModal();
  });
}

function resetDeleteFlowToBrowse(wasSelecting) {
  state.deleteFlow.phase = "browse";
  state.deleteFlow.selected.clear();
  if (wasSelecting) {
    syncSelectModeUi(false);
    renderRunsList();
  }
  updateSelectBar();
  syncInspectDeleteButton();
}

export async function deleteRuns(runs) {
  if (isDeleteBusy() || !runs.length) return;
  const wasSelecting = state.deleteFlow.phase === "selecting";
  const trigger = typeof document !== "undefined" ? document.activeElement : null;
  const triggerId = trigger?.id || null;
  const resolveTrigger = () => (triggerId ? byId(triggerId) || trigger : trigger);
  const focusFallback = () => byId("runs-select-toggle") || byId("history-search");
  let confirmed = false;
  state.deleteFlow.phase = "confirming";
  updateSelectBar();
  syncInspectDeleteButton();
  try {
    confirmed = await confirmDelete(runs);
  } catch (err) {
    resetDeleteFlowToBrowse(wasSelecting);
    restoreFocus(resolveTrigger(), focusFallback());
    throw err;
  }
  if (!confirmed) {
    state.deleteFlow.phase = wasSelecting ? "selecting" : "browse";
    updateSelectBar();
    syncInspectDeleteButton();
    restoreFocus(resolveTrigger(), focusFallback());
    return;
  }
  setRunsStatus("");
  state.deleteFlow.phase = "deleting";
  updateSelectBar();
  syncInspectDeleteButton();
  let res;
  let deleteFailed = false;
  try {
    res = await postJson("/api/runs/delete", { run_ids: runs.map((r) => r.run_id) });
  } catch (err) {
    deleteFailed = true;
    setRunsStatus(`Could not delete: ${err.message}`, "error");
    return;
  } finally {
    resetDeleteFlowToBrowse(wasSelecting);
    if (deleteFailed) restoreFocus(resolveTrigger(), focusFallback());
  }
  const gone = new Set([...res.deleted, ...res.missing]);
  if (gone.has(state.inspector.runId)) {
    state.inspector = {
      phase: "empty",
      runId: null,
      run: null,
      error: null,
      seq: state.inspector.seq + 1,
    };
    // Clear the deleted run now; loadRunsList then opens the newest one.
    renderInspector();
  }
  const hadCompareRuns = state.compare.runs.length > 0;
  const hadToolRuns = state.compare.runs.some((r) => r.scenario_count > 0);
  state.compare.runs = state.compare.runs.filter((r) => !gone.has(r.run_id));
  const hasToolRuns = state.compare.runs.some((r) => r.scenario_count > 0);
  const leftGone = gone.has(state.compare.leftId);
  const rightGone = gone.has(state.compare.rightId);
  const compareEmptied =
    (hadCompareRuns && state.compare.runs.length === 0) || (hadToolRuns && !hasToolRuns);
  if (leftGone || compareEmptied) state.compare.leftId = "";
  if (rightGone || compareEmptied) state.compare.rightId = "";
  if (
    leftGone ||
    rightGone ||
    compareEmptied ||
    !state.compare.leftId ||
    !state.compare.rightId ||
    state.compare.phase === "loading"
  ) {
    state.compare.seq += 1;
    state.compare.payload = null;
    state.compare.error = null;
    state.compare.phase = "idle";
  }
  state.leaderboard.seq += 1;
  state.leaderboard.phase = "idle";
  state.leaderboard.data = null;
  state.leaderboard.cohorts = [];
  state.leaderboard.error = null;
  const deletedLive = gone.has(state.live.runId);
  if (deletedLive) resetLiveState();
  const liveSeqAfterReset = state.live.streamSeq;
  const runCount = res.deleted.length;
  const reportCount = res.reports_removed;
  let message = `Deleted ${runCount} ${runCount === 1 ? "run" : "runs"} and ${reportCount} ${reportCount === 1 ? "report" : "reports"}.`;
  if (res.reports_kept.length) {
    const kept = res.reports_kept.length;
    message += ` Kept ${kept} ${kept === 1 ? "report" : "reports"}: ${res.reports_kept[0].reason}.`;
  }
  setRunsStatus(message, res.reports_kept.length ? "warn" : "");
  await loadRunsList();
  if (typeof document !== "undefined" && (!document.activeElement || document.activeElement === document.body)) {
    restoreFocus(byId("runs-list-container")?.querySelector?.(".run-card"), focusFallback());
  }
  if ((deletedLive && state.live.streamSeq === liveSeqAfterReset) || !state.live.runId) nav?.onRunsDeleted();
}
