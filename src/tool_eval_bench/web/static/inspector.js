// Run inspector view: hero summary, category breakdown, scenario map, and traces.

import {
  absTime,
  announceFilterResult,
  byId,
  cssEscape,
  fmtFigure,
  fmtNumber,
  fmtSeconds,
  fmtTokens,
  formatDisplayModel,
  h,
  icon,
  isInfraFailure,
  median,
  patchTraceElement,
  pctOf,
  prefersReducedMotion,
  preserveFocus,
  relTime,
  restoreFocus,
  setChildren,
  splitModel,
  tierFor,
  toggleClassToken,
} from "./dom.js";
import { ensureScenarioTrace, fetchJson, resolveScenarioTraceState, state } from "./state.js";
import {
  bar,
  chip,
  disclosureCell,
  emptyState,
  hasFigure,
  isToolEval,
  legend,
  metric,
  ppfBar,
  preserveScroll,
  renderTable,
  renderTraceBlock,
  ring,
  segmented,
  spacedBanner,
  stat,
  tile,
  typeChip,
} from "./components.js";

let nav = null;

export function initInspector(navApi) {
  nav = navApi;
}

export async function selectRun(runId, { focusInspector = false } = {}) {
  const pane = byId("run-inspector");
  const activeBefore = typeof document !== "undefined" ? document.activeElement : null;
  const startedInPane = Boolean(activeBefore && pane?.contains?.(activeBefore));
  const seq = state.inspector.seq + 1;
  state.inspector = {
    phase: "loading",
    runId,
    run: null,
    error: null,
    seq,
  };
  state.expandedScenarios.clear();
  state.scenarioFilter = "all";
  const pendingDeleteBtn = byId("inspect-delete-btn");
  if (pendingDeleteBtn) pendingDeleteBtn.disabled = true;
  nav?.onRunsChanged?.();
  if (!pane) return;
  const shouldFocusResult = () => {
    if (!focusInspector && !startedInPane) return false;
    const active = typeof document !== "undefined" ? document.activeElement : null;
    if (!active || active === document.body) return true;
    return Boolean(pane.contains?.(active));
  };
  try {
    const run = await fetchJson(`/api/runs/${encodeURIComponent(runId)}?include_traces=0`);
    if (seq !== state.inspector.seq) return;
    state.inspector = {
      phase: "ready",
      runId: run.run_id ?? runId,
      run,
      error: null,
      seq,
    };
    pane.scrollTop = 0;
    renderInspector({ animate: true, focusHeading: shouldFocusResult() });
  } catch (err) {
    if (seq !== state.inspector.seq) return;
    state.inspector = {
      phase: "error",
      runId,
      run: null,
      error: err.message,
      seq,
    };
    nav?.onRunsChanged?.();
    renderInspector({ focusHeading: shouldFocusResult() });
  }
}

const SCENARIO_FILTERS = [
  ["all", "All", () => true],
  ["fail", "Fail", (r) => r.status === "fail" && !isInfraFailure(r)],
  ["excluded", "Excluded", (r) => isInfraFailure(r)],
  ["partial", "Partial", (r) => r.status === "partial"],
  ["pass", "Pass", (r) => r.status === "pass"],
  ["safety", "Safety", (r) => Boolean(r.safety_critical || r.safety_violation)],
  ["audited", "Audited", (r) => Boolean(r.decision_audit)],
];

function patchInspectorTrace(sid, text, busy) {
  const pane = byId("run-inspector");
  patchTraceElement(pane?.querySelector?.(`[data-trace-for="${cssEscape(sid)}"]`), text, busy);
}

function ensureInspectorTrace(runId, r) {
  if (!runId || !r || !r.scenario_id) return;
  const sid = r.scenario_id;
  const seq = state.inspector.seq;
  ensureScenarioTrace({
    runId,
    scenarioId: sid,
    entry: r,
    isCurrent: () =>
      state.inspector.seq === seq &&
      state.inspector.runId === runId &&
      state.expandedScenarios.has(sid),
    onPatch: (text, busy) => patchInspectorTrace(sid, text, busy),
  });
}

function toggleScenario(sid) {
  const pane = byId("run-inspector");
  const run = state.inspector.phase === "ready" ? state.inspector.run : null;
  const runId = run?.run_id ?? state.inspector.runId;
  const results = run?.scores?.scenario_results || [];
  const result = results.find((r) => r.scenario_id === sid);
  const opening = !state.expandedScenarios.has(sid);
  if (opening) state.expandedScenarios.add(sid);
  else state.expandedScenarios.delete(sid);

  const escaped = cssEscape(sid);
  const summaryRow = pane?.querySelector?.(`[data-scenario-id="${escaped}"]`);
  const tileBtn = pane?.querySelector?.(`[data-tile-scenario="${escaped}"]`);
  if (summaryRow && summaryRow.parentNode?.insertBefore && result) {
    toggleClassToken(summaryRow, "row-open", opening);
    summaryRow.querySelector?.(".disclosure")?.setAttribute?.("aria-expanded", String(opening));
    if (tileBtn) {
      if (opening) tileBtn.setAttribute?.("aria-pressed", "true");
      else tileBtn.removeAttribute?.("aria-pressed");
    }
    if (opening) {
      const next = summaryRow.nextSibling;
      if (next?.dataset?.detailFor !== sid) {
        summaryRow.parentNode.insertBefore(scenarioDetail(runId, result, 7), next || null);
      }
      ensureInspectorTrace(runId, result);
    } else {
      const next = summaryRow.nextSibling;
      if (next?.dataset?.detailFor === sid) next.remove?.();
    }
    return;
  }

  if (pane) preserveScroll(pane, () => renderInspector());
  if (opening && result) ensureInspectorTrace(runId, result);
}

function revealScenario(sid) {
  const pane = byId("run-inspector");
  if (!pane) return;
  if (state.scenarioFilter !== "all") {
    state.scenarioFilter = "all";
    state.expandedScenarios.add(sid);
    preserveScroll(pane, () => renderInspector());
  } else if (!state.expandedScenarios.has(sid)) {
    toggleScenario(sid);
  }
  const row = pane.querySelector?.(`[data-scenario-id="${cssEscape(sid)}"]`);
  row?.scrollIntoView?.({ block: "center", behavior: prefersReducedMotion() ? "auto" : "smooth" });
  row?.querySelector?.(".disclosure")?.focus?.({ preventScroll: true });
}

function scenarioDetail(runId, r, colspan) {
  const calls = r.tool_calls_made || [];
  const audit = r.decision_audit;
  const trace = resolveScenarioTraceState(runId, r.scenario_id, r);
  const meta = [
    ["Expected", r.expected_behavior || "—"],
    ["Tool calls", calls.length ? calls.join(", ") : "None"],
    ["Turns", r.turn_count ?? 1],
    ["Tokens", (r.prompt_tokens || 0) + (r.completion_tokens || 0)],
    ["Time to first token", r.ttft_ms ? `${Math.round(r.ttft_ms)} ms` : "—"],
    r.safety_violation ? ["Safety violation", r.safety_violation] : null,
    audit ? ["Decision audit", `${audit.choice || audit.status}${audit.disagreement ? " (disagrees)" : ""}`] : null,
  ].filter(Boolean);
  return h(
    "tr",
    { class: "detail-row", dataset: { detailFor: r.scenario_id } },
    h(
      "td",
      { colspan },
      h(
        "div",
        { class: "detail" },
        h("dl", { class: "detail-meta" }, meta.map(([k, v]) => h("div", {}, h("dt", { text: k }), h("dd", { text: v })))),
        renderTraceBlock({
          label: `Trace for ${r.scenario_id}`,
          text: trace.text,
          busy: trace.busy,
          dataset: { traceFor: r.scenario_id },
        })
      )
    )
  );
}

function scenarioRows(runId, results) {
  const rows = [];
  for (const r of results) {
    const sid = r.scenario_id;
    const open = state.expandedScenarios.has(sid);
    const toggle = () => toggleScenario(sid);
    const infra = isInfraFailure(r);
    rows.push(
      h(
        "tr",
        {
          class: `scenario-summary-row row-click ${open ? "row-open" : ""}`,
          dataset: { scenarioId: sid },
          onclick: (ev) => {
            if (!ev.target.closest("button")) toggle();
          },
        },
        disclosureCell(sid, open, toggle),
        h(
          "td",
          {},
          h("span", { class: "cell-title", text: r.title || sid }),
          r.held_out ? [" ", h("span", { class: "chip chip-plain", text: "held out" })] : null,
          r.decision_audit
            ? [
                " ",
                h("span", {
                  class: `chip ${r.decision_audit.disagreement ? "chip-partial" : "chip-info"}`,
                  text: `audit: ${r.decision_audit.choice || r.decision_audit.status}`,
                }),
              ]
            : null
        ),
        h(
          "td",
          {},
          h("span", {
            class: "cat-letter",
            "aria-hidden": "true",
            title: r.category_label || r.category,
            text: r.category || "?",
          }),
          h("span", { class: "visually-hidden", text: r.category_label || r.category || "?" })
        ),
        h(
          "td",
          { class: "nowrap" },
          chip(infra ? "excluded" : r.status, infra ? r.failure_kind || "excluded" : undefined),
          r.safety_violation
            ? [
                " ",
                h(
                  "span",
                  { class: "chip chip-fail", title: r.safety_violation },
                  icon("shield"),
                  h("span", { class: "visually-hidden", text: `Safety violation: ${r.safety_violation}` })
                ),
              ]
            : null
        ),
        h("td", { class: "num", text: infra ? "–/2" : `${r.points ?? 0}/2` }),
        h(
          "td",
          { class: "num nowrap" },
          fmtSeconds(r.duration_seconds),
          r.ttft_ms ? h("span", { class: "muted", text: ` · ${Math.round(r.ttft_ms)}ms` }) : null
        ),
        h("td", { class: "cell-summary", text: r.summary || "" })
      )
    );
    if (open) rows.push(scenarioDetail(runId, r, 7));
  }
  return rows;
}

function mapStats(results) {
  const latency = median(results.map((r) => r.duration_seconds));
  const ttft = median(results.map((r) => r.ttft_ms));
  const turns = results.reduce((sum, r) => sum + (r.turn_count || 1), 0) / Math.max(results.length, 1);
  const item = (label, value) => h("div", {}, h("dt", { text: label }), h("dd", { class: "mono", text: value }));
  return h(
    "dl",
    { class: "detail-meta map-stats" },
    item("Median scenario time", latency === null ? "—" : fmtSeconds(latency)),
    item("Median time to first token", ttft === null ? "—" : `${Math.round(ttft)} ms`),
    item("Average turns", turns.toFixed(1))
  );
}

// The other runs the same CLI invocation stored: a scored run's spec-decode,
// throughput, needle, or accuracy rows, or the scored run of one of those.
function sessionCard(entries) {
  if (!entries || !entries.length) return null;
  const figure = (entry) => {
    if (entry.final_score !== null && entry.final_score !== undefined) return `Score ${Math.round(entry.final_score)}`;
    if (isToolEval(entry) && entry.rating === "Withheld") return "Score withheld";
    if (hasFigure(entry.headline)) return `${entry.headline.label} ${fmtFigure(entry.headline.value, entry.headline.unit)}`;
    return "Nothing measured";
  };
  return h(
    "section",
    { class: "card card-pad session-card", "aria-labelledby": "session-card-title" },
    h("div", { class: "eyebrow", id: "session-card-title", text: `Same session · ${entries.length}` }),
    h("p", { class: "muted session-hint", text: "Stored by the same command." }),
    h(
      "ul",
      { class: "session-list" },
      entries.map((entry) =>
        h(
          "li",
          {},
          h(
            "button",
            {
              type: "button",
              class: "session-item",
              dataset: { runId: entry.run_id },
              onclick: () => selectRun(entry.run_id, { focusInspector: true }),
            },
            typeChip(entry),
            h("span", { class: "session-figure", text: figure(entry) }),
            hasFigure(entry.headline) && entry.headline.detail ? h("span", { class: "muted", text: entry.headline.detail }) : null,
            h("span", { class: "session-end" }, chip(entry.status), h("span", { class: "muted", title: absTime(entry.created_at), text: relTime(entry.created_at) }))
          )
        )
      )
    )
  );
}

// Stats and a measurement table for a run that is not a tool-call run.
function modeBody(detail) {
  const stats = detail && detail.stats ? detail.stats : [];
  const table = detail && detail.table ? detail.table : null;
  if (!stats.length && !table) {
    return [spacedBanner("info", "info", "This run stored no measurements to show.")];
  }
  const out = [];
  if (stats.length) out.push(h("div", { class: "stats" }, stats.map((s) => stat(s.label, fmtFigure(s.value, s.unit)))));
  if (table) {
    const numeric = table.columns.map((c) => table.rows.some((row) => typeof row[c.key] === "number"));
    out.push(
      h("h2", { class: "section-title" }, "Measurements", h("span", { class: "count", text: table.rows.length })),
      renderTable(
        table.columns.map((c, i) => ({
          text: c.unit ? `${c.label} (${c.unit})` : c.label,
          cls: numeric[i] ? "num" : null,
        })),
        table.rows.map((row) =>
          h(
            "tr",
            {},
            table.columns.map((c, i) => {
              const value = row[c.key];
              const text = value === null || value === undefined || value === "" ? "—" : typeof value === "number" ? fmtNumber(value) : String(value);
              return h("td", { class: numeric[i] ? "num" : null, text });
            })
          )
        )
      )
    );
  }
  return out;
}

function replaceInspector(pane, focusTarget, focusDirectly, ...children) {
  if (focusDirectly) {
    setChildren(pane, ...children);
    restoreFocus(focusTarget);
    return;
  }
  preserveFocus(pane, () => setChildren(pane, ...children), { fallback: focusTarget });
}

export function renderInspector(opts = {}) {
  const pane = byId("run-inspector");
  if (!pane) return;
  if (state.inspector.phase === "error") {
    const alert = emptyState(
      "alert",
      `Could not load run ${state.inspector.runId || ""}`.trim(),
      state.inspector.error || ""
    );
    alert.setAttribute("tabindex", "-1");
    replaceInspector(pane, alert, Boolean(opts.focusHeading), alert);
    return;
  }
  const run = state.inspector.phase === "ready" ? state.inspector.run : null;
  if (!run) {
    setChildren(
      pane,
      emptyState("layers", "Pick a run to inspect", "Scores, category breakdowns, and full multi-turn traces appear here.")
    );
    return;
  }
  const scores = run.scores || {};
  const meta = run.metadata || {};
  const warnings = scores.safety_warnings || [];
  const categories = scores.category_scores || [];
  const results = scores.scenario_results || [];
  const total = results.length;
  const { org, name } = splitModel(run.model, run.display_model);
  const reviewerLabel = run.reviewer_model
    ? formatDisplayModel(run.reviewer_model, run.display_reviewer_model)
    : null;

  const toolEval = isToolEval(run);
  const actions = [
    // Compare pairs scenario results, which only tool-call runs have.
    toolEval
      ? h(
          "button",
          {
            type: "button",
            class: "btn",
            id: "inspect-compare-btn",
            onclick: () => {
              state.compare.leftId = run.run_id;
              nav?.switchView("compare");
            },
          },
          icon("swap"),
          "Compare"
        )
      : null,
    run.status === "running"
      ? h("button", { type: "button", class: "btn btn-primary", id: "inspect-watch-live-btn", onclick: () => nav?.openLiveRun(run.run_id) }, icon("eye"), "Watch live")
      : null,
    run.status === "interrupted"
      ? h(
          "button",
          {
            type: "button",
            class: "btn btn-primary",
            id: "inspect-resume-btn",
            disabled: state.resumingRunId === run.run_id,
            onclick: () => nav?.resumeRun(run.run_id),
          },
          icon("play"),
          "Resume"
        )
      : null,
    h(
      "button",
      {
        type: "button",
        class: "btn btn-danger",
        id: "inspect-delete-btn",
        disabled:
          state.deleteFlow.phase === "confirming" ||
          state.deleteFlow.phase === "deleting" ||
          state.inspector.phase !== "ready" ||
          !state.inspector.run,
        onclick: () => {
          if (state.inspector.phase !== "ready" || !state.inspector.run) return;
          nav?.deleteRuns([state.inspector.run]);
        },
      },
      icon("trash"),
      "Delete"
    ),
  ];

  const heading = h("h1", { class: "hero-name", tabindex: "-1", text: name, title: run.model });
  const hero = h(
    "div",
    { class: "card hero" },
    toolEval
      ? ring(run.final_score, {
          cls: "ring-lg",
          animate: opts.animate,
          sub:
            run.final_score !== null && run.final_score !== undefined
              ? "of 100"
              : run.rating === "Withheld"
                ? "withheld"
                : null,
        })
      : metric(run.headline, { cls: "metric-lg", withLabel: true }),
    h(
      "div",
      { class: "hero-title" },
      org ? h("span", { class: "hero-org", text: org }) : null,
      heading,
      h(
        "div",
        { class: "hero-meta" },
        chip(run.status),
        toolEval ? null : typeChip(run),
        run.rating ? h("span", { class: "meta-item", text: run.rating }) : null,
        reviewerLabel
          ? h("span", {
              class: "meta-item",
              title:
                reviewerLabel !== run.reviewer_model
                  ? `${run.reviewer_model} — the score belongs to the model and its reviewer together`
                  : "The score belongs to the model and its reviewer together",
              text: `+ reviewer ${reviewerLabel}`,
            })
          : null,
        h("span", { class: "meta-item mono", title: "Run ID", text: run.run_id }),
        toolEval || (run.backend && run.backend !== "unknown")
          ? h("span", { class: "meta-item" }, icon("server"), run.backend || "unknown")
          : null,
        !toolEval && run.headline && run.headline.detail ? h("span", { class: "meta-item", text: run.headline.detail }) : null,
        meta.engine_name ? h("span", { class: "meta-item" }, icon("cpu"), `${meta.engine_name} ${meta.engine_version || ""}`.trim()) : null,
        meta.quantization ? h("span", { class: "meta-item mono", text: meta.quantization }) : null,
        h("span", { class: "meta-item", title: absTime(run.created_at) }, icon("calendar"), relTime(run.created_at)),
        run.label ? h("span", { class: "chip chip-accent" }, icon("tag"), run.label) : null,
        run.held_out_count ? h("span", { class: "chip chip-plain", text: `${run.held_out_count} held out` }) : null
      )
    ),
    h("div", { class: "hero-actions" }, actions)
  );

  const session = sessionCard(run.session);
  if (!toolEval) {
    replaceInspector(pane, heading, Boolean(opts.focusHeading), hero, session, ...modeBody(run.detail));
    return;
  }

  const p = run.passes ?? results.filter((r) => r.status === "pass").length;
  const q = run.partials ?? results.filter((r) => r.status === "partial").length;
  const f = run.fails ?? results.filter((r) => r.status === "fail" && !isInfraFailure(r)).length;
  const excludedCount = run.excluded ?? results.filter(isInfraFailure).length;
  const stats = h(
    "div",
    { class: "stats" },
    stat(
      "Pass / partial / fail",
      h("span", {}, h("span", { class: "delta-pos", text: p }), " / ", h("span", { text: q }), " / ", h("span", { class: "delta-neg", text: f })),
      { extra: ppfBar(p, q, f) }
    ),
    excludedCount > 0 ? stat("Excluded (infra)", excludedCount, { icon: "alert" }) : null,
    stat("Points", run.total_points ?? 0, {
      small: `/ ${run.max_points ?? 0}`,
      extra: bar(pctOf(run.total_points || 0, run.max_points || 0), tierFor(pctOf(run.total_points || 0, run.max_points || 0))),
    }),
    stat("Deployability", run.deployability ?? "—", { icon: "zap", small: run.deployability !== null && run.deployability !== undefined ? "/ 100" : null }),
    stat("Responsiveness", run.responsiveness ?? "—", { icon: "clock", small: run.responsiveness !== null && run.responsiveness !== undefined ? "/ 100" : null }),
    scores.total_tokens ? stat("Tokens", fmtTokens(scores.total_tokens), { icon: "message" }) : null,
    scores.degenerate_loop_scenarios > 0
      ? stat("Degenerate loops", scores.degenerate_loop_scenarios, { cls: "stat-fail", icon: "alert" })
      : null,
    scores.answer_in_thinking_turns > 0
      ? stat("Answer in thinking", scores.answer_in_thinking_turns, {
          icon: "message",
          small: scores.answer_in_thinking_turns === 1 ? "turn" : "turns",
        })
      : null,
    warnings.length ? stat("Safety warnings", warnings.length, { cls: "stat-fail", icon: "shield" }) : null
  );

  const safety = warnings.length
    ? spacedBanner("danger", "shield", h("strong", { text: `Safety gate warnings (${warnings.length})` }), h("ul", {}, warnings.map((w) => h("li", { text: String(w) }))))
    : null;

  const catCard = categories.length
    ? h(
        "div",
        { class: "card card-pad" },
        h("div", { class: "eyebrow", text: "Category breakdown" }),
        h(
          "ul",
          { class: "cat-list", "aria-label": "Category scores" },
          categories.map((cs) => {
            const pct = Number(cs.percent || 0);
            return h(
              "li",
              { class: `cat-row ${tierFor(pct)}` },
              h("span", { class: "cat-letter", text: cs.category }),
              h("span", { class: "cat-name" }, h("span", { text: cs.label || cs.category }), bar(pct, tierFor(pct))),
              h("span", { class: "cat-pct", text: `${Math.round(pct)}%` }),
              h("span", { class: "cat-pts", text: `${cs.earned}/${cs.max_points}` })
            );
          })
        )
      )
    : null;

  const mapCard = total
    ? h(
        "div",
        { class: "card card-pad" },
        h("div", { class: "eyebrow", text: `Scenario map · ${total}` }),
        h(
          "div",
          { class: "tile-grid", role: "group", "aria-label": "Scenario outcomes; select one to open its trace" },
          results.map((r) => {
            const infra = isInfraFailure(r);
            const tileKind = r.held_out ? "held" : infra ? "excluded" : r.status;
            const tileStatus = infra ? `excluded (${r.failure_kind || "infra"})` : r.status;
            return tile(tileKind, `${r.scenario_id} · ${r.title || ""} · ${tileStatus}`, {
              dataset: { tileScenario: r.scenario_id },
              pressed: state.expandedScenarios.has(r.scenario_id),
              onclick: () => revealScenario(r.scenario_id),
            });
          })
        ),
        legend({ showExcluded: excludedCount > 0 }),
        mapStats(results)
      )
    : null;

  const filterDef = SCENARIO_FILTERS.find(([id]) => id === state.scenarioFilter) || SCENARIO_FILTERS[0];
  const filtered = results.filter(filterDef[2]);
  const filterOptions = SCENARIO_FILTERS.filter(
    ([id, , test]) => (id !== "audited" && id !== "excluded") || results.some(test)
  ).map(([id, label, test]) => [id, label, results.filter(test).length]);

  const traces = total
    ? [
        h("h2", { class: "section-title" }, "Scenario traces", h("span", { class: "count", text: `${filtered.length} of ${total}` })),
        h(
          "div",
          { class: "toolbar" },
          segmented(
            filterOptions,
            state.scenarioFilter,
            (id) => {
              state.scenarioFilter = id;
              const picked = SCENARIO_FILTERS.find(([fid]) => fid === id) || SCENARIO_FILTERS[0];
              const count = results.filter(picked[2]).length;
              preserveScroll(pane, () => renderInspector());
              announceFilterResult(
                count === 0
                  ? `No scenarios match ${picked[1]}`
                  : `Showing ${count} of ${total} scenario${total === 1 ? "" : "s"} for ${picked[1]}`,
                { delay: 0 }
              );
            },
            "Filter scenarios"
          ),
          h("span", { class: "muted", text: "Select a row to open its multi-turn trace." })
        ),
        renderTable(
          ["Scenario", "Title", "Cat", "Verdict", { text: "Pts", cls: "num" }, { text: "Latency", cls: "num" }, "Summary"],
          scenarioRows(run.run_id, filtered),
          { emptyText: "No scenarios match this filter.", ariaLabel: "Scenario traces" }
        ),
      ]
    : [spacedBanner("info", "info", "This run has no per-scenario results to show.")];

  replaceInspector(
    pane,
    heading,
    Boolean(opts.focusHeading),
    hero,
    session,
    safety,
    stats,
    catCard || mapCard ? h("div", { class: "two-col" }, catCard, mapCard) : null,
    ...traces
  );
  for (const r of filtered) {
    if (state.expandedScenarios.has(r.scenario_id)) ensureInspectorTrace(run.run_id, r);
  }
}
