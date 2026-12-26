// Shared application state and JSON API client helpers.

// Sentinel option in the model picker for "type an id the probe did not list".
export const MODEL_CUSTOM = "__custom__";
export const AUTH_RELOGIN_HINT =
  "Session expired or server restarted. Open the current link printed by tool-eval-bench serve in your terminal.";

function deriveLivePhase(live) {
  if (live.runStatus === "completed") return "completed";
  if (live.runStatus === "interrupted") return "interrupted";
  if (live.runStatus === "disconnected") return "disconnected";
  if (live.stoppingRunId) return "stopping";
  if (live.eventSource) return "streaming";
  return live.runId ? "connecting" : "idle";
}

function syncLiveResultIndex(live) {
  const index = new Map();
  const counts = { pass: 0, partial: 0, fail: 0 };
  const arr = Array.isArray(live.results) ? live.results : [];
  for (let i = 0; i < arr.length; i += 1) {
    const item = arr[i];
    const sid = item?.scenario_id;
    if (sid) index.set(sid, i);
    const status = item?.status;
    if (status === "pass" || status === "partial" || status === "fail") {
      counts[status] += 1;
    }
  }
  live.resultIndex = index;
  live.counts = counts;
}

export function recordLiveResult(item) {
  const live = state.live;
  const sid = item?.scenario_id;
  if (!sid) return false;
  const existingIdx = live.resultIndex.get(sid);
  const isUpdate = existingIdx !== undefined && live.results[existingIdx]?.scenario_id === sid;
  if (isUpdate) {
    const prevStatus = live.results[existingIdx]?.status;
    if (prevStatus === "pass" || prevStatus === "partial" || prevStatus === "fail") {
      live.counts[prevStatus] = Math.max(0, live.counts[prevStatus] - 1);
    }
    live.results[existingIdx] = item;
  } else {
    live.resultIndex.set(sid, live.results.length);
    live.results.push(item);
  }
  const nextStatus = item.status;
  if (nextStatus === "pass" || nextStatus === "partial" || nextStatus === "fail") {
    live.counts[nextStatus] += 1;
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
    reviewer: null,
    total: 0,
    activeScenario: null,
    activeScenarios: new Map(),
    turns: [],
    results: [],
    resultIndex: new Map(),
    counts: { pass: 0, partial: 0, fail: 0 },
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

  // Backwards-compatible aliases backed directly by the canonical slices above.
  get liveStreamSeq() {
    return this.live.streamSeq;
  },
  set liveStreamSeq(value) {
    this.live.streamSeq = value;
  },
  get liveRunId() {
    return this.live.runId;
  },
  set liveRunId(value) {
    this.live.runId = value;
    if (!value && !this.live.runStatus && !this.live.eventSource) {
      this.live.phase = "idle";
    }
  },
  get liveRunStatus() {
    return this.live.runStatus;
  },
  set liveRunStatus(value) {
    this.live.runStatus = value;
    if (value === "completed") this.live.phase = "completed";
    else if (value === "interrupted") this.live.phase = "interrupted";
    else if (value === "disconnected") this.live.phase = "disconnected";
    else if (
      value === "running" &&
      this.live.phase !== "reconnecting" &&
      this.live.phase !== "stopping"
    ) {
      this.live.phase = this.live.eventSource ? "streaming" : "connecting";
    } else if (!value && !this.live.runId) {
      this.live.phase = "idle";
    }
  },
  get liveModel() {
    return this.live.model;
  },
  set liveModel(value) {
    this.live.model = value;
  },
  get liveReviewer() {
    return this.live.reviewer;
  },
  set liveReviewer(value) {
    this.live.reviewer = value;
  },
  get liveTotal() {
    return this.live.total;
  },
  set liveTotal(value) {
    this.live.total = value;
  },
  get liveActiveScenario() {
    return this.live.activeScenario;
  },
  set liveActiveScenario(value) {
    this.live.activeScenario = value;
  },
  get liveActiveScenarios() {
    return this.live.activeScenarios;
  },
  set liveActiveScenarios(value) {
    this.live.activeScenarios = value;
  },
  get liveTurns() {
    return this.live.turns;
  },
  set liveTurns(value) {
    this.live.turns = value;
  },
  get liveResults() {
    return this.live.results;
  },
  set liveResults(value) {
    this.live.results = value;
    syncLiveResultIndex(this.live);
  },
  get liveManaged() {
    return this.live.managed;
  },
  set liveManaged(value) {
    this.live.managed = value;
  },
  get livePersisted() {
    return this.live.persisted;
  },
  set livePersisted(value) {
    this.live.persisted = value;
  },
  get liveStoppingRunId() {
    return this.live.stoppingRunId;
  },
  set liveStoppingRunId(value) {
    this.live.stoppingRunId = value;
    if (value) {
      this.live.phase = "stopping";
    } else if (this.live.phase === "stopping") {
      this.live.phase = deriveLivePhase(this.live);
    }
  },
  get liveReconnecting() {
    return this.live.phase === "reconnecting";
  },
  set liveReconnecting(value) {
    if (value) {
      this.live.phase = "reconnecting";
    } else if (this.live.phase === "reconnecting") {
      this.live.phase = deriveLivePhase(this.live);
    }
  },
  get liveNote() {
    return this.live.errorMessage;
  },
  set liveNote(value) {
    this.live.errorMessage = value;
  },
  get eventSource() {
    return this.live.eventSource;
  },
  set eventSource(value) {
    this.live.eventSource = value;
    if (value && this.live.phase === "connecting") {
      this.live.phase = "streaming";
    }
  },

  get probedModels() {
    return this.serverProbe.models;
  },
  set probedModels(value) {
    this.serverProbe.models = value;
  },
  get probeAttempted() {
    return this.serverProbe.attempted;
  },
  set probeAttempted(value) {
    this.serverProbe.attempted = value;
  },
  get probeServerSeq() {
    return this.serverProbe.seq;
  },
  set probeServerSeq(value) {
    this.serverProbe.seq = value;
  },
  get probeReviewerSeq() {
    return this.reviewerProbe.seq;
  },
  set probeReviewerSeq(value) {
    this.reviewerProbe.seq = value;
  },

  get liveViewReady() {
    return this.liveViewInit.promise;
  },
  set liveViewReady(value) {
    this.liveViewInit.promise = value;
    if (!value) {
      this.liveViewInit.phase = "idle";
      return;
    }
    this.liveViewInit.phase = "loading";
    if (typeof value.then === "function") {
      value.then(
        (ready) => {
          if (this.liveViewInit.promise === value) {
            this.liveViewInit.phase = ready ? "ready" : "idle";
          }
        },
        () => {
          if (this.liveViewInit.promise === value) {
            this.liveViewInit.phase = "idle";
          }
        }
      );
    } else {
      this.liveViewInit.phase = "ready";
    }
  },

  get selectedRunId() {
    return this.inspector.phase === "loading" || this.inspector.phase === "ready"
      ? this.inspector.runId
      : null;
  },
  set selectedRunId(value) {
    if (value) {
      if (this.inspector.runId !== value) {
        this.inspector.run = null;
        this.inspector.error = null;
        this.inspector.phase = "loading";
      } else if (this.inspector.phase === "empty" || this.inspector.phase === "error") {
        this.inspector.error = null;
        this.inspector.phase = "loading";
      }
      this.inspector.runId = value;
    } else {
      this.inspector.runId = null;
      this.inspector.run = null;
      this.inspector.error = null;
      this.inspector.phase = "empty";
    }
  },
  get selectedRun() {
    return this.inspector.run;
  },
  set selectedRun(value) {
    if (value) {
      this.inspector.run = value;
      this.inspector.runId = value.run_id ?? this.inspector.runId;
      this.inspector.error = null;
      this.inspector.phase = "ready";
    } else {
      this.inspector.run = null;
      if (this.inspector.phase === "ready") {
        this.inspector.phase = "empty";
      }
    }
  },
  get selectRunSeq() {
    return this.inspector.seq;
  },
  set selectRunSeq(value) {
    this.inspector.seq = value;
  },

  get compareRuns() {
    return this.compare.runs;
  },
  set compareRuns(value) {
    this.compare.runs = value;
  },
  get compareLeftId() {
    return this.compare.leftId;
  },
  set compareLeftId(value) {
    this.compare.leftId = value;
  },
  get compareRightId() {
    return this.compare.rightId;
  },
  set compareRightId(value) {
    this.compare.rightId = value;
  },
  get lastComparison() {
    return this.compare.payload;
  },
  set lastComparison(value) {
    this.compare.payload = value;
    if (value && typeof value === "object" && "error" in value && value.error) {
      this.compare.error = value.error;
      this.compare.phase = "error";
    } else if (value) {
      this.compare.error = null;
      this.compare.phase = "ready";
    } else {
      this.compare.error = null;
      this.compare.phase = "idle";
    }
  },
  get compareRequestSeq() {
    return this.compare.seq;
  },
  set compareRequestSeq(value) {
    this.compare.seq = value;
  },

  get leaderboardData() {
    return this.leaderboard.data;
  },
  set leaderboardData(value) {
    this.leaderboard.data = value;
    if (value) {
      this.leaderboard.error = null;
      this.leaderboard.phase = "ready";
    } else {
      this.leaderboard.phase = this.leaderboard.error ? "error" : "idle";
    }
  },
  get leaderboardCohorts() {
    return this.leaderboard.cohorts;
  },
  set leaderboardCohorts(value) {
    this.leaderboard.cohorts = value;
  },
  get leaderboardCohort() {
    return this.leaderboard.cohort;
  },
  set leaderboardCohort(value) {
    this.leaderboard.cohort = value;
  },
  get leaderboardQuery() {
    return this.leaderboard.query;
  },
  set leaderboardQuery(value) {
    this.leaderboard.query = value;
  },
  get leaderboardRequestSeq() {
    return this.leaderboard.seq;
  },
  set leaderboardRequestSeq(value) {
    this.leaderboard.seq = value;
  },

  get selecting() {
    return this.deleteFlow.phase === "selecting";
  },
  set selecting(value) {
    if (value) this.deleteFlow.phase = "selecting";
    else if (this.deleteFlow.phase === "selecting") this.deleteFlow.phase = "browse";
  },
  get confirmingDelete() {
    return this.deleteFlow.phase === "confirming";
  },
  set confirmingDelete(value) {
    if (value) this.deleteFlow.phase = "confirming";
    else if (this.deleteFlow.phase === "confirming") this.deleteFlow.phase = "browse";
  },
  get deletingRuns() {
    return this.deleteFlow.phase === "deleting";
  },
  set deletingRuns(value) {
    if (value) this.deleteFlow.phase = "deleting";
    else if (this.deleteFlow.phase === "deleting") this.deleteFlow.phase = "browse";
  },
  get deleteSelection() {
    return this.deleteFlow.selected;
  },
  set deleteSelection(value) {
    this.deleteFlow.selected = value;
  },
};

export function resetLiveState({
  runId = null,
  status = null,
  model = null,
  reviewer = null,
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
  state.live.reviewer = reviewer;
  state.live.total = total;
  state.live.activeScenarios.clear();
  state.live.activeScenario = null;
  state.live.turns = [];
  state.live.results = [];
  state.live.resultIndex = new Map();
  state.live.counts = { pass: 0, partial: 0, fail: 0 };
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
