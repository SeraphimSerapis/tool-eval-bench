// Shared application state and JSON API client helpers.

import { isInfraFailure } from "./dom.js";

// Sentinel option in the model picker for "type an id the probe did not list".
export const MODEL_CUSTOM = "__custom__";
export const AUTH_RELOGIN_HINT =
  "Session expired or server restarted. Open the current link printed by tool-eval-bench serve in your terminal.";

function liveOutcomeBucket(item) {
  if (!item) return null;
  if (isInfraFailure(item)) return "excluded";
  if (item.status === "pass" || item.status === "partial" || item.status === "fail") {
    return item.status;
  }
  return null;
}

export function recordLiveResult(item) {
  const live = state.live;
  const sid = item?.scenario_id;
  if (!sid) return false;
  const existingIdx = live.resultIndex.get(sid);
  const isUpdate = existingIdx !== undefined && live.results[existingIdx]?.scenario_id === sid;
  if (isUpdate) {
    const prevBucket = liveOutcomeBucket(live.results[existingIdx]);
    if (prevBucket) {
      live.counts[prevBucket] = Math.max(0, (live.counts[prevBucket] || 0) - 1);
    }
    live.results[existingIdx] = item;
  } else {
    live.resultIndex.set(sid, live.results.length);
    live.results.push(item);
  }
  const nextBucket = liveOutcomeBucket(item);
  if (nextBucket) {
    live.counts[nextBucket] = (live.counts[nextBucket] || 0) + 1;
  }
  return isUpdate;
}

export const state = {
  activeView: "history",
  runs: [],
  scenarioFilter: "all",
  expandedScenarios: new Set(),
  compareFilter: "all",
  expandedCompareScenarios: new Set(),
  launcherSchema: null,
  runsRequestSeq: 0,
  authRequired: false,
  liveNavSeq: 0,
  launching: false,
  resumingRunId: null,

  // Canonical discriminated state slices.
  // live.phase: "idle" | "connecting" | "streaming" | "reconnecting" | "stopping" | "completed" | "interrupted" | "disconnected"
  live: {
    phase: "idle",
    streamSeq: 0,
    runId: null,
    runStatus: null,
    model: null,
    displayModel: null,
    reviewer: null,
    displayReviewer: null,
    total: 0,
    activeScenario: null,
    activeScenarios: new Map(),
    turns: [],
    results: [],
    resultIndex: new Map(),
    counts: { pass: 0, partial: 0, fail: 0, excluded: 0 },
    managed: true,
    persisted: true,
    stoppingRunId: null,
    errorMessage: null,
    eventSource: null,
  },
  // serverProbe.phase / reviewerProbe.phase: "idle" | "probing" | "ready" | "error"
  serverProbe: {
    phase: "idle",
    seq: 0,
    abortController: null,
    models: [],
    attempted: false,
  },
  reviewerProbe: {
    phase: "idle",
    seq: 0,
    abortController: null,
    models: [],
    attempted: false,
  },
  reviewerKeyBinding: {
    boundOrigin: "",
    clearedNoticePending: false,
  },
  // liveViewInit.phase: "idle" | "loading" | "ready"
  liveViewInit: {
    phase: "idle",
    promise: null,
  },
  // inspector.phase: "empty" | "loading" | "ready" | "error"
  inspector: {
    phase: "empty",
    runId: null,
    run: null,
    error: null,
    seq: 0,
  },
  // compare.phase: "idle" | "loading" | "ready" | "error"
  compare: {
    phase: "idle",
    runs: [],
    leftId: "",
    rightId: "",
    payload: null,
    error: null,
    seq: 0,
  },
  // leaderboard.phase: "idle" | "loading" | "ready" | "error"
  leaderboard: {
    phase: "idle",
    data: null,
    cohorts: [],
    cohort: "",
    query: "",
    error: null,
    seq: 0,
  },
  // deleteFlow.phase: "browse" | "selecting" | "confirming" | "deleting"
  deleteFlow: {
    phase: "browse",
    selected: new Set(),
  },
};

export function resetLiveState({
  runId = null,
  status = null,
  model = null,
  displayModel = null,
  reviewer = null,
  displayReviewer = null,
  total = 0,
} = {}) {
  const prevEs = state.live.eventSource;
  state.live.eventSource = null;
  state.live.streamSeq += 1;
  if (prevEs) {
    prevEs.close();
  }
  state.live.phase = runId ? "connecting" : "idle";
  state.live.runId = runId;
  state.live.runStatus = status;
  state.live.model = model;
  state.live.displayModel = displayModel;
  state.live.reviewer = reviewer;
  state.live.displayReviewer = displayReviewer;
  state.live.total = total;
  state.live.activeScenarios.clear();
  state.live.activeScenario = null;
  state.live.turns = [];
  state.live.results = [];
  state.live.resultIndex = new Map();
  state.live.counts = { pass: 0, partial: 0, fail: 0, excluded: 0 };
  state.live.managed = true;
  state.live.persisted = true;
  state.live.stoppingRunId = null;
  state.live.errorMessage = null;
}

export async function fetchJson(url, options) {
  const fetchOptions =
    options && options.signal !== undefined ? { ...options, signal: options.signal } : options;
  const resp = await fetch(url, fetchOptions);
  let payload = null;
  try {
    payload = await resp.json();
  } catch (_err) {
    // A proxy error page or a bare 500 is not JSON; report the status instead.
  }
  if (!resp.ok) {
    if (resp.status === 401) {
      state.authRequired = true;
      const base = (payload && payload.error) || "Authentication required";
      throw new Error(`${base}. ${AUTH_RELOGIN_HINT}`);
    }
    throw new Error((payload && payload.error) || `Request failed (${resp.status})`);
  }
  state.authRequired = false;
  if (payload === null) throw new Error("Server returned a non-JSON response");
  return payload;
}

// The server refuses state-changing requests that are not application/json,
// which is what stops a cross-site page from forging them.
export function postJson(url, body, options) {
  const fetchOptions = {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  };
  if (options && options.signal !== undefined) {
    fetchOptions.signal = options.signal;
  }
  return fetchJson(url, fetchOptions);
}

export async function ensureSchema() {
  if (!state.launcherSchema) state.launcherSchema = await fetchJson("/api/schema");
  return state.launcherSchema;
}

const scenarioTraceCache = new Map();
const scenarioTraceInFlight = new Map();

function traceCacheKey(runId, scenarioId) {
  return `${runId}\0${scenarioId}`;
}

export function getCachedScenarioTrace(runId, scenarioId) {
  if (!runId || !scenarioId) return undefined;
  return scenarioTraceCache.get(traceCacheKey(runId, scenarioId));
}

export function fetchScenarioTrace(runId, scenarioId) {
  const key = traceCacheKey(runId, scenarioId);
  if (scenarioTraceCache.has(key)) return Promise.resolve(scenarioTraceCache.get(key));
  if (scenarioTraceInFlight.has(key)) return scenarioTraceInFlight.get(key);
  const url = `/api/runs/${encodeURIComponent(runId)}/scenarios/${encodeURIComponent(scenarioId)}/trace`;
  const promise = fetchJson(url)
    .then((res) => {
      const entry = { raw_log: res.raw_log ?? "", held_out: Boolean(res.held_out) };
      scenarioTraceCache.set(key, entry);
      return entry;
    })
    .finally(() => {
      scenarioTraceInFlight.delete(key);
    });
  scenarioTraceInFlight.set(key, promise);
  return promise;
}

export function formatScenarioTrace(entry) {
  return entry?.held_out ? "held out" : entry?.raw_log || "No raw trace available.";
}

export function resolveScenarioTraceState(
  runId,
  scenarioId,
  entry,
  { missingText = "No raw trace available." } = {}
) {
  if (!entry) return { text: missingText, busy: false, needsFetch: false };
  if (entry.held_out) return { text: "held out", busy: false, needsFetch: false };
  if (typeof entry.raw_log === "string") {
    return { text: entry.raw_log || "No raw trace available.", busy: false, needsFetch: false };
  }
  const cached = getCachedScenarioTrace(runId, scenarioId);
  if (cached) {
    return { text: formatScenarioTrace(cached), busy: false, needsFetch: false };
  }
  return { text: "Loading trace…", busy: true, needsFetch: true };
}

export function ensureScenarioTrace({ runId, scenarioId, entry, missingText, isCurrent, onPatch }) {
  if (!runId || !scenarioId) return;
  const info = resolveScenarioTraceState(runId, scenarioId, entry, { missingText });
  if (!info.needsFetch) return;
  fetchScenarioTrace(runId, scenarioId)
    .then((res) => {
      if (isCurrent && !isCurrent()) return;
      onPatch(formatScenarioTrace(res), false);
    })
    .catch((err) => {
      if (isCurrent && !isCurrent()) return;
      onPatch(`Could not load trace: ${err.message}`, false);
    });
}
