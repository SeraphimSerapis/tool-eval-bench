// Cohort leaderboard view.

import { announceFilterResult, byId, fmtTokens, formatDisplayModel, h, heatClass, icon, preserveFocus, setChildren, splitModel, tierFor } from "./dom.js";
import { ensureSchema, fetchJson, state } from "./state.js";
import { bar, categoryLegend, emptyState, ppfBar, renderTable } from "./components.js";

let nav = null;
let leaderboardDebounce = null;

export function initLeaderboard(navApi) {
  nav = navApi;
}

export async function loadLeaderboardView() {
  const workspace = byId("leaderboard-workspace");
  if (!workspace) return;
  const seq = ++state.leaderboard.seq;
  state.leaderboard.phase = "loading";
  state.leaderboard.error = null;
  try {
    const [data, schema] = await Promise.all([
      fetchJson("/api/leaderboard?limit=500"),
      ensureSchema().catch(() => null),
    ]);
    if (seq !== state.leaderboard.seq) return;
    state.leaderboard.phase = "ready";
    state.leaderboard.data = data;
    state.leaderboard.cohorts = data.cohorts || [];
    state.leaderboard.error = null;
    renderLeaderboardView(filterLeaderboardData(data), schema);
  } catch (err) {
    if (seq !== state.leaderboard.seq) return;
    state.leaderboard.phase = "error";
    state.leaderboard.data = null;
    state.leaderboard.cohorts = [];
    state.leaderboard.error = err.message;
    renderLeaderboardError(err.message);
  }
}

function filterLeaderboardData(data) {
  const allRows = data?.rows || [];
  const cohortFilter = (state.leaderboard.cohort || "").trim();
  const search = (state.leaderboard.query || "").trim().toLowerCase();
  let rows = allRows;
  if (cohortFilter) rows = rows.filter((r) => r.cohort_fingerprint === cohortFilter);
  if (search) {
    rows = rows.filter((r) => {
      const model = String(r.model || "").toLowerCase();
      const display = String(r.display_model || "").toLowerCase();
      const label = String(r.cohort_label || "").toLowerCase();
      return model.includes(search) || display.includes(search) || label.includes(search);
    });
  }
  const cats = new Set();
  for (const row of rows) {
    for (const cat of Object.keys(row.cat_scores || {})) cats.add(cat);
  }
  return {
    rows,
    cohorts: data?.cohorts || state.leaderboard.cohorts || [],
    categories: [...cats].sort(),
  };
}

function rerenderFilteredLeaderboard({ announceResult = false, announceDelay = 0 } = {}) {
  if (state.leaderboard.phase === "ready" && state.leaderboard.data) {
    renderLeaderboardView(filterLeaderboardData(state.leaderboard.data), state.launcherSchema, {
      announceResult,
      announceDelay,
    });
  } else if (state.leaderboard.phase === "idle") {
    loadLeaderboardView();
  }
}

function leaderboardRow(row, categories) {
  const total = (row.passes || 0) + (row.partials || 0) + (row.fails || 0);
  const open = () => nav?.openRun(row.run_id);
  const { org, name } = splitModel(row.model, row.display_model);
  const reviewerLabel = row.reviewer_model
    ? formatDisplayModel(row.reviewer_model, row.display_reviewer_model)
    : null;
  const visibleLabel = org ? `${org} ${name}` : name;
  const ariaLabel = reviewerLabel
    ? `${visibleLabel}, open run with reviewer ${reviewerLabel}`
    : `${visibleLabel}, open run`;
  return h(
    "tr",
    {
      class: "lb-row row-click",
      onclick: (ev) => {
        if (!ev.target.closest("button")) open();
      },
    },
    h("td", { class: "sticky-col sticky-rank" }, h("span", { class: `rank ${row.cohort_rank <= 3 ? `rank-${row.cohort_rank}` : ""}`, text: row.cohort_rank })),
    h(
      "td",
      { class: "sticky-col sticky-model" },
      h(
        "button",
        {
          type: "button",
          class: "model-cell lb-model-btn",
          dataset: { runId: row.run_id },
          "aria-label": ariaLabel,
          title: row.model,
          onclick: open,
        },
        org ? h("span", { class: "org", text: org }) : null,
        h("span", { class: "name", text: name })
      ),
      // A paired score belongs to the model and its reviewer together.
      row.reviewer_model ? h("div", { class: "run-meta muted", title: row.reviewer_model, text: `+ reviewer ${reviewerLabel}` }) : null
    ),
    h(
      "td",
      {},
      row.final_score !== null && row.final_score !== undefined
        ? h("div", { class: `score-cell ${tierFor(row.final_score)}` }, h("span", { text: row.final_score }), bar(row.final_score, tierFor(row.final_score)))
        : h("div", { class: "score-cell" }, h("span", { class: "muted", text: "Withheld" })),
      row.rating ? h("div", { class: "rating", text: row.rating }) : null
    ),
    h(
      "td",
      {},
      h("div", { class: "mono", text: `${row.passes}/${row.partials}/${row.fails}` }),
      total ? ppfBar(row.passes || 0, row.partials || 0, row.fails || 0) : null
    ),
    categories.map((cat) => {
      const pct = row.cat_scores?.[cat];
      return h(
        "td",
        { class: "heat-col" },
        pct === undefined || pct === null
          ? h("span", { class: "heat heat-none", text: "—" })
          : h("span", { class: `heat ${heatClass(pct)}`, text: Math.round(pct) })
      );
    }),
    h("td", { class: "num", text: fmtTokens(row.total_tokens) }),
    h("td", { class: "num", text: row.num_runs })
  );
}

function ensureLeaderboardShell(workspace, cohorts) {
  let results = byId("lb-results");
  let cohortSelect = byId("lb-cohort-select");
  if (!results || !cohortSelect) {
    const head = h(
      "div",
      { class: "page-head" },
      h(
        "div",
        {},
        h("h1", { class: "page-title", text: "Leaderboard" }),
        h("p", { class: "page-sub", text: "Runs rank only against others with the same benchmark conditions. Each cohort below is one comparable set." })
      ),
      h(
        "div",
        { class: "topbar-actions" },
        h("a", { class: "btn", href: "/api/export?format=csv", download: "tool-eval-leaderboard.csv" }, icon("download"), "CSV"),
        h("a", { class: "btn", href: "/api/export?format=json", download: "tool-eval-leaderboard.json" }, icon("download"), "JSON")
      )
    );

    cohortSelect = h("select", {
      id: "lb-cohort-select",
      class: "select",
      onchange: (ev) => {
        state.leaderboard.cohort = ev.target.value;
        rerenderFilteredLeaderboard({ announceResult: true, announceDelay: 0 });
      },
    });

    const toolbar = h(
      "div",
      { class: "toolbar" },
      h("label", { class: "visually-hidden", for: "lb-cohort-select", text: "Cohort" }),
      cohortSelect,
      h(
        "div",
        { class: "input-with-icon grow" },
        icon("search"),
        h("label", { class: "visually-hidden", for: "lb-search-input", text: "Filter models" }),
        h("input", {
          type: "search",
          id: "lb-search-input",
          class: "input",
          placeholder: "Filter models",
          value: state.leaderboard.query,
          oninput: (ev) => {
            state.leaderboard.query = ev.target.value;
            clearTimeout(leaderboardDebounce);
            leaderboardDebounce = setTimeout(
              () => rerenderFilteredLeaderboard({ announceResult: true, announceDelay: 250 }),
              120
            );
          },
        })
      )
    );

    results = h("div", { id: "lb-results" });
    setChildren(workspace, head, toolbar, results);
  }

  const options = [
    h("option", { value: "", text: `All cohorts (${cohorts.length})` }),
    ...cohorts.map((c) => h("option", { value: c.cohort_fingerprint, text: `${c.cohort_label} · ${c.count}` })),
  ];
  if (state.leaderboard.cohort && !cohorts.some((c) => c.cohort_fingerprint === state.leaderboard.cohort)) {
    options.push(h("option", { value: state.leaderboard.cohort, text: state.leaderboard.cohort }));
  }
  cohortSelect.replaceChildren(...options);
  cohortSelect.value = state.leaderboard.cohort;
  return results;
}

function renderLeaderboardError(message) {
  const workspace = byId("leaderboard-workspace");
  if (!workspace) return;
  const results = ensureLeaderboardShell(workspace, state.leaderboard.cohorts || []);
  setChildren(results, emptyState("alert", "Could not load the leaderboard", message));
}

export function renderLeaderboardView(data, schema, { announceResult = false, announceDelay = 0 } = {}) {
  const workspace = byId("leaderboard-workspace");
  if (!workspace) return;
  const rows = data.rows || [];
  const cohorts = data.cohorts || [];
  const categories = data.categories || [];
  const labels = Object.fromEntries((schema?.categories || []).map((c) => [c.id, c.label]));
  const results = ensureLeaderboardShell(workspace, cohorts);

  if (!rows.length) {
    setChildren(
      results,
      emptyState("trophy", "No ranked runs yet", "Completed tool-call runs that finished every scenario appear here.")
    );
    if (announceResult) {
      announceFilterResult("No matching models", { delay: announceDelay });
    }
    return;
  }

  const groups = new Map();
  for (const row of rows) {
    if (!groups.has(row.cohort_fingerprint)) groups.set(row.cohort_fingerprint, []);
    groups.get(row.cohort_fingerprint).push(row);
  }

  const makeHeaders = () => [
    { text: "#", cls: "sticky-col sticky-rank" },
    { text: "Model", cls: "sticky-col sticky-model" },
    { text: "Score", cls: "col-score" },
    { text: "P/Pt/F", cls: "col-ppf" },
    ...categories.map((cat) => ({
      cls: "heat-col",
      title: labels[cat] || cat,
      content: h("abbr", { title: labels[cat] || cat, text: cat }),
    })),
    { text: "Tokens", cls: "num" },
    { text: "Runs", cls: "num" },
  ];

  const tables = [...groups.values()].map((group) =>
    h(
      "section",
      { class: "cohort", "aria-label": `Cohort ${group[0].cohort_label}` },
      h(
        "div",
        { class: "cohort-head" },
        icon("layers"),
        h("h2", { text: group[0].cohort_label }),
        h("span", { class: "chip chip-plain", text: `${group.length} model${group.length === 1 ? "" : "s"}` })
      ),
      renderTable(makeHeaders(), group.map((row) => leaderboardRow(row, categories)), {
        ariaLabel: `Leaderboard for cohort ${group[0].cohort_label}`,
      })
    )
  );

  const catLegend = categoryLegend(categories.map((cat) => ({ id: cat, label: labels[cat] || "" })));

  preserveFocus(results, () => setChildren(results, ...tables, catLegend));
  if (announceResult) {
    const modelCount = rows.length;
    const cohortCount = groups.size;
    announceFilterResult(
      `Showing ${modelCount} model${modelCount === 1 ? "" : "s"} across ${cohortCount} cohort${cohortCount === 1 ? "" : "s"}`,
      { delay: announceDelay }
    );
  }
}
