// Shared application state and JSON API client helpers.

// Sentinel option in the model picker for "type an id the probe did not list".
export const MODEL_CUSTOM = "__custom__";
export const AUTH_RELOGIN_HINT =
  "Session expired or server restarted. Open the current link printed by tool-eval-bench serve in your terminal.";

export const state = {
  activeView: "history",
  runs: [],
  selectedRunId: null,
  selectedRun: null,
  scenarioFilter: "all",
  expandedScenarios: new Set(),
  leaderboardCohort: "",
  leaderboardQuery: "",
  leaderboardCohorts: [],
  leaderboardData: null,
  leaderboardRequestSeq: 0,
  compareLeftId: "",
  compareRightId: "",
  compareFilter: "all",
  expandedCompareScenarios: new Set(),
  lastComparison: null,
  compareRequestSeq: 0,
  launcherSchema: null,
  probedModels: [],
  probeAttempted: false,
  probeServerSeq: 0,
  probeReviewerSeq: 0,
  liveStreamSeq: 0,
  liveRunId: null,
  liveRunStatus: null,
  liveModel: null,
  liveReviewer: null,
  liveTotal: 0,
  liveActiveScenario: null,
  liveActiveScenarios: new Map(),
  liveTurns: [],
  liveResults: [],
  liveManaged: true,
  livePersisted: true,
  liveStoppingRunId: null,
  liveReconnecting: false,
  liveNote: null,
  eventSource: null,
  liveViewReady: null,
  resumingRunId: null,
  runsRequestSeq: 0,
  selectRunSeq: 0,
  confirmingDelete: false,
  deletingRuns: false,
  authRequired: false,
  compareRuns: [],
  // Selection mode in the run list, for deleting several runs at once.
  selecting: false,
  deleteSelection: new Set(),
};

export function resetLiveState({
  runId = null,
  status = null,
  model = null,
  reviewer = null,
  total = 0,
} = {}) {
  state.liveStreamSeq += 1;
  if (state.eventSource) {
    const prevEs = state.eventSource;
    state.eventSource = null;
    prevEs.close();
  }
  state.liveRunId = runId;
  state.liveRunStatus = status;
  state.liveModel = model;
  state.liveReviewer = reviewer;
  state.liveTotal = total;
  state.liveActiveScenarios.clear();
  state.liveActiveScenario = null;
  state.liveTurns = [];
  state.liveResults = [];
  state.liveManaged = true;
  state.livePersisted = true;
  state.liveStoppingRunId = null;
  state.liveReconnecting = false;
  state.liveNote = null;
}

export async function fetchJson(url, options) {
  const resp = await fetch(url, options);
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
export function postJson(url, body) {
  return fetchJson(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
}

export async function ensureSchema() {
  if (!state.launcherSchema) state.launcherSchema = await fetchJson("/api/schema");
  return state.launcherSchema;
}
