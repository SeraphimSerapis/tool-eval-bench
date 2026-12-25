// Head-to-head run comparison view with paired 3-tier statistics and McNemar's test.

import { announce, byId, h, icon, preserveFocus, relTime, setChildren, splitModel } from "./dom.js";
import { fetchJson, fetchScenarioTrace, getCachedScenarioTrace, state } from "./state.js";
import { chip, disclosureCell, emptyState, renderTable, ring, segmented, spacedBanner, stat } from "./components.js";

let activePairKey = "";

function pairKeyFor(leftId, rightId) {
  return leftId && rightId ? `${leftId}\0${rightId}` : "";
}

function syncComparePairState(leftId, rightId) {
  const nextKey = pairKeyFor(leftId, rightId);
  if (nextKey !== activePairKey) {
    activePairKey = nextKey;
    state.compareFilter = "all";
    state.expandedCompareScenarios.clear();
  }
}

export async function loadCompareView({ refreshRuns = true } = {}) {
  const workspace = byId("compare-workspace");
  if (!workspace) return;
  const seq = ++state.compare.seq;
  let runsRefreshError = null;
  state.compare.payload = null;
  state.compare.error = null;
  state.compare.phase = "loading";
  // Independent of the History filters, which would otherwise decide what
  // the pickers can offer. Dropdown changes and swaps reuse cached runs.
  if (refreshRuns || !state.compare.runs.length) {
    try {
      const data = await fetchJson("/api/runs?limit=200&run_type=tool_eval");
      if (seq !== state.compare.seq) return;
      state.compare.runs = data.runs || [];
    } catch (err) {
      if (seq !== state.compare.seq) return;
      if (!state.compare.runs.length) {
        state.compare.payload = null;
        state.compare.error = err.message;
        state.compare.phase = "error";
        setChildren(workspace, emptyState("alert", "Could not load runs to compare", err.message));
        return;
      }
      runsRefreshError = err.message;
    }
  }
  const toolRuns = state.compare.runs.filter((r) => r.scenario_count > 0);
  if (!toolRuns.length) {
    state.compare.leftId = "";
    state.compare.rightId = "";
    state.compare.payload = null;
    state.compare.error = runsRefreshError;
    state.compare.phase = runsRefreshError ? "error" : "idle";
    syncComparePairState("", "");
    renderCompareView(toolRuns);
    return;
  }
  const completed = toolRuns.filter((r) => r.status === "completed");
  const pool = completed.length >= 2 ? completed : toolRuns;
  if (!state.compare.leftId && pool.length >= 2) {
    state.compare.leftId =
      pool.find((r) => r.run_id !== state.compare.rightId && r !== pool[0])?.run_id ||
      pool.find((r) => r.run_id !== state.compare.rightId)?.run_id ||
      "";
  } else if (!state.compare.leftId && pool.length === 1 && state.compare.rightId !== pool[0].run_id) {
    state.compare.leftId = pool[0].run_id;
  }
  if (!state.compare.rightId && pool.length >= 1) {
    state.compare.rightId = pool.find((r) => r.run_id !== state.compare.leftId)?.run_id || "";
  }

  syncComparePairState(state.compare.leftId, state.compare.rightId);

  if (!state.compare.leftId || !state.compare.rightId || state.compare.leftId === state.compare.rightId) {
    state.compare.payload = null;
    state.compare.error = runsRefreshError;
    state.compare.phase = "idle";
    renderCompareView(toolRuns);
    return;
  }
  state.compare.payload = null;
  state.compare.error = runsRefreshError;
  state.compare.phase = "loading";
  renderCompareView(toolRuns);
  try {
    const comparison = await fetchJson(
      `/api/compare?left=${encodeURIComponent(state.compare.leftId)}&right=${encodeURIComponent(state.compare.rightId)}&include_traces=0`
    );
    if (seq !== state.compare.seq) return;
    state.compare.payload = comparison;
    state.compare.error = runsRefreshError;
    state.compare.phase = "ready";
  } catch (err) {
    if (seq !== state.compare.seq) return;
    state.compare.payload = null;
    state.compare.error = runsRefreshError
      ? `${err.message} (runs list refresh also failed: ${runsRefreshError})`
      : err.message;
    state.compare.phase = "error";
  }
  renderCompareView(toolRuns);
}

function formatRunOption(r) {
  const { name } = splitModel(r.model);
  const score = r.final_score ?? (r.rating === "Withheld" ? "Withheld" : "—");
  const pair = r.reviewer_model ? ` + reviewer ${r.reviewer_model}` : "";
  return h("option", { value: r.run_id, text: `${name}${pair} · ${score} · ${relTime(r.created_at)} · ${r.run_id.slice(0, 15)}` });
}

function runPicker(id, selectedId, toolRuns, onPick, fallbackRun) {
  const options = toolRuns.map(formatRunOption);
  if (!selectedId) {
    options.unshift(h("option", { value: "", text: "Select a run…", disabled: true }));
  } else if (!toolRuns.some((r) => r.run_id === selectedId)) {
    const fallback =
      fallbackRun && fallbackRun.run_id === selectedId
        ? formatRunOption(fallbackRun)
        : h("option", { value: selectedId, text: selectedId });
    options.unshift(fallback);
  }
  return h("select", { id, class: "select", value: selectedId, onchange: (ev) => onPick(ev.target.value) }, options);
}

function vsCard(side, run, selectId, selectedId, toolRuns, onPick) {
  return h(
    "div",
    { class: "card vs-card" },
    ring(run?.final_score, {
      sub: run && (run.final_score === null || run.final_score === undefined) && run.rating === "Withheld" ? "withheld" : null,
    }),
    h(
      "div",
      { class: "hero-title" },
      h("span", { class: "eyebrow", text: side }),
      h("label", { class: "visually-hidden", for: selectId, text: side }),
      run ? h("strong", { text: splitModel(run.model).name, title: run.model }) : null,
      run && run.reviewer_model ? h("span", { class: "eyebrow", text: `+ reviewer ${run.reviewer_model}` }) : null,
      runPicker(selectId, selectedId, toolRuns, onPick, run)
    )
  );
}

function cssEscape(value) {
  return typeof CSS !== "undefined" && CSS.escape ? CSS.escape(value) : String(value);
}

function toggleClassToken(el, token, present) {
  if (!el) return;
  if (el.classList?.toggle) {
    el.classList.toggle(token, present);
    return;
  }
  const classes = new Set(String(el.className || "").split(/\s+/).filter(Boolean));
  if (present) classes.add(token);
  else classes.delete(token);
  el.className = [...classes].join(" ");
}

function compareTraceState(runObj, sid, entry, sideLabel) {
  if (!entry) return { text: `Not present in run ${sideLabel}`, busy: false, needsFetch: false };
  if (entry.held_out) return { text: "held out", busy: false, needsFetch: false };
  if (typeof entry.raw_log === "string") {
    return { text: entry.raw_log || "No raw trace available.", busy: false, needsFetch: false };
  }
  const cached = getCachedScenarioTrace(runObj?.run_id, sid);
  if (cached) {
    return {
      text: cached.held_out ? "held out" : cached.raw_log || "No raw trace available.",
      busy: false,
      needsFetch: false,
    };
  }
  return { text: "Loading trace…", busy: true, needsFetch: true };
}

function patchCompareTrace(sid, side, text, busy) {
  const ws = byId("compare-workspace");
  const pre = ws?.querySelector?.(`[data-detail-for="${cssEscape(sid)}"] [data-trace-side="${side}"]`);
  if (!pre) return;
  pre.textContent = text;
  if (busy) pre.setAttribute?.("aria-busy", "true");
  else pre.removeAttribute?.("aria-busy");
}

function ensureCompareTraces(cmp, d) {
  const sid = d?.scenario_id;
  if (!sid) return;
  const seq = state.compare.seq;
  for (const [side, label, runObj, entry] of [
    ["a", "A", cmp.run_a, d.a],
    ["b", "B", cmp.run_b, d.b],
  ]) {
    const info = compareTraceState(runObj, sid, entry, label);
    if (!info.needsFetch || !runObj?.run_id) continue;
    fetchScenarioTrace(runObj.run_id, sid)
      .then((res) => {
        if (state.compare.seq !== seq || !state.expandedCompareScenarios.has(sid)) return;
        patchCompareTrace(sid, side, res.held_out ? "held out" : res.raw_log || "No raw trace available.", false);
      })
      .catch((err) => {
        if (state.compare.seq !== seq || !state.expandedCompareScenarios.has(sid)) return;
        patchCompareTrace(sid, side, `Could not load trace: ${err.message}`, false);
      });
  }
}

function compareDetailRow(d, cmp) {
  const sid = d.scenario_id;
  const traceA = compareTraceState(cmp.run_a, sid, d.a, "A");
  const traceB = compareTraceState(cmp.run_b, sid, d.b, "B");
  return h(
    "tr",
    { class: "detail-row", dataset: { detailFor: sid } },
    h(
      "td",
      { colspan: 7 },
      h(
        "div",
        { class: "detail trace-pair" },
        h(
          "div",
          {},
          h("div", { class: "eyebrow", text: `A · ${splitModel(cmp.run_a.model).name}` }),
          h("pre", {
            class: "trace",
            tabindex: "0",
            dataset: { traceSide: "a" },
            "aria-busy": traceA.busy ? "true" : null,
            text: traceA.text,
          })
        ),
        h(
          "div",
          {},
          h("div", { class: "eyebrow", text: `B · ${splitModel(cmp.run_b.model).name}` }),
          h("pre", {
            class: "trace",
            tabindex: "0",
            dataset: { traceSide: "b" },
            "aria-busy": traceB.busy ? "true" : null,
            text: traceB.text,
          })
        )
      )
    )
  );
}

function compareRows(deltas, cmp) {
  const rows = [];
  for (const d of deltas) {
    const sid = d.scenario_id;
    const open = state.expandedCompareScenarios.has(sid);
    const toggle = () => {
      const opening = !state.expandedCompareScenarios.has(sid);
      if (opening) state.expandedCompareScenarios.add(sid);
      else state.expandedCompareScenarios.delete(sid);
      const ws = byId("compare-workspace");
      const escaped = cssEscape(sid);
      const summaryRow = ws?.querySelector?.(`[data-scenario-id="${escaped}"]`);
      if (summaryRow && summaryRow.parentNode?.insertBefore) {
        toggleClassToken(summaryRow, "row-open", opening);
        summaryRow.querySelector?.(".disclosure")?.setAttribute?.("aria-expanded", String(opening));
        if (opening) {
          const next = summaryRow.nextSibling;
          if (next?.dataset?.detailFor !== sid) {
            summaryRow.parentNode.insertBefore(compareDetailRow(d, cmp), next || null);
          }
          ensureCompareTraces(cmp, d);
        } else {
          const next = summaryRow.nextSibling;
          if (next?.dataset?.detailFor === sid) next.remove?.();
        }
        return;
      }
      const scroller = document.scrollingElement;
      const top = scroller.scrollTop;
      renderCompareView(state.compare.runs.filter((r) => r.scenario_count > 0));
      scroller.scrollTop = top;
      ws?.querySelector?.(`[data-scenario-id="${escaped}"] .disclosure`)?.focus?.({ preventScroll: true });
      if (opening) ensureCompareTraces(cmp, d);
    };
    const pDelta = d.points_delta;
    rows.push(
      h(
        "tr",
        {
          class: `cmp-scenario-row row-click ${open ? "row-open" : ""}`,
          dataset: { scenarioId: sid },
          onclick: (ev) => {
            if (!ev.target.closest("button")) toggle();
          },
        },
        disclosureCell(sid, open, toggle),
        h("td", { class: "cell-title", text: d.title }),
        h("td", { class: "nowrap" }, d.a ? [chip(d.a.status), h("span", { class: "muted mono", text: ` ${d.a.points}/2` })] : h("span", { class: "muted", text: "—" })),
        h("td", { class: "nowrap" }, d.b ? [chip(d.b.status), h("span", { class: "muted mono", text: ` ${d.b.points}/2` })] : h("span", { class: "muted", text: "—" })),
        h(
          "td",
          {},
          pDelta === null || pDelta === undefined
            ? h("span", { class: "chip chip-plain", text: d.outcome })
            : h("span", { class: `delta-chip ${pDelta > 0 ? "up" : pDelta < 0 ? "down" : ""}`, text: pDelta > 0 ? `+${pDelta}` : pDelta === 0 ? "=" : String(pDelta) })
        ),
        h("td", { class: "num", text: d.duration_delta === null || d.duration_delta === undefined ? "—" : `${d.duration_delta > 0 ? "+" : ""}${d.duration_delta}s` }),
        h("td", { class: "cell-summary", text: d.b?.summary || d.a?.summary || "" })
      )
    );
    if (open) rows.push(compareDetailRow(d, cmp));
  }
  return rows;
}

export function renderCompareView(toolRuns) {
  const workspace = byId("compare-workspace");
  if (!workspace) return;
  const head = h(
    "div",
    { class: "page-head" },
    h(
      "div",
      {},
      h("h1", { class: "page-title", text: "Compare runs" }),
      h("p", { class: "page-sub", text: "Scenario-by-scenario verdicts, latency shifts, and McNemar's paired test for any two tool-call runs." })
    )
  );
  if (!toolRuns.length) {
    setChildren(
      workspace,
      head,
      state.compare.phase === "error" && state.compare.error
        ? emptyState("alert", "Could not load runs to compare", state.compare.error)
        : emptyState("swap", "Nothing to compare yet", "Complete at least two tool-call runs to compare them.")
    );
    return;
  }

  const cmp = state.compare.phase === "ready" ? state.compare.payload : null;
  const runA = cmp?.run_a || toolRuns.find((r) => r.run_id === state.compare.leftId);
  const runB = cmp?.run_b || toolRuns.find((r) => r.run_id === state.compare.rightId);
  const versus = h(
    "div",
    { class: "versus" },
    vsCard("Baseline A", runA, "cmp-left-select", state.compare.leftId, toolRuns, (id) => {
      state.compare.leftId = id;
      loadCompareView({ refreshRuns: false });
    }),
    h(
      "div",
      { class: "vs-badge" },
      h("span", { text: "VS" }),
      h(
        "button",
        {
          type: "button",
          id: "cmp-swap-btn",
          class: "btn btn-ghost",
          title: "Swap A and B",
          onclick: () => {
            [state.compare.leftId, state.compare.rightId] = [state.compare.rightId, state.compare.leftId];
            loadCompareView({ refreshRuns: false });
          },
        },
        icon("swap"),
        h("span", { class: "visually-hidden", text: "Swap A and B" })
      )
    ),
    vsCard("Candidate B", runB, "cmp-right-select", state.compare.rightId, toolRuns, (id) => {
      state.compare.rightId = id;
      loadCompareView({ refreshRuns: false });
    })
  );

  const body = [];
  if (state.compare.phase === "error") {
    body.push(spacedBanner("danger", "alert", state.compare.error || "Could not compare runs."));
  } else {
    if (state.compare.error) {
      body.push(
        spacedBanner(
          "warn",
          "alert",
          `Could not refresh runs list: ${state.compare.error}. Showing cached runs.`
        )
      );
    }
    if (state.compare.phase === "loading") {
      body.push(spacedBanner("info", "info", "Loading comparison…"));
    } else if (state.compare.leftId && state.compare.rightId && state.compare.leftId === state.compare.rightId) {
      body.push(spacedBanner("info", "info", "Choose two different runs to compare."));
    } else if (!state.compare.leftId || !state.compare.rightId) {
      body.push(spacedBanner("info", "info", "Select a second run to compare."));
    }
  }
  if (cmp?.summary) {
    const s = cmp.summary;
    const mc = cmp.mcnemar || {};
    const ps = cmp.paired_stats || {};
    const infraExcluded = Array.isArray(ps.infra_excluded_ids) ? ps.infra_excluded_ids : [];
    const discordantIds = Array.isArray(ps.discordant_scenario_ids) ? ps.discordant_scenario_ids : [];
    const comparabilityWarnings = Array.isArray(ps.comparability_warnings) ? ps.comparability_warnings : [];
    const fmtSignedPct = (val) => {
      const num = Number(val ?? 0);
      return `${num > 0 ? "+" : ""}${num.toFixed(2)}`;
    };
    if (cmp.config_mismatch) {
      body.push(
        spacedBanner("warn", "alert", h("strong", { text: "Configuration mismatch: " }), (cmp.config_diffs || []).join(", "), ". McNemar's result may reflect the setup rather than the models.")
      );
    }
    if (comparabilityWarnings.length > 0) {
      body.push(
        spacedBanner(
          "warn",
          "alert",
          h("strong", { text: `Comparability ${comparabilityWarnings.length === 1 ? "warning" : "warnings"} (${comparabilityWarnings.length})` }),
          h("ul", {}, comparabilityWarnings.map((warning) => h("li", { text: String(warning) })))
        )
      );
    }
    if (infraExcluded.length > 0) {
      body.push(
        spacedBanner("warn", "alert", h("strong", { text: "Excluded infrastructure failures: " }), `${infraExcluded.length} shared ${infraExcluded.length === 1 ? "scenario" : "scenarios"} skipped from paired statistics: ${infraExcluded.join(", ")}.`)
      );
    }
    const scoreDelta = s.score_delta;
    const pairedVerdictMap = {
      no_shared_scenarios: ["info", "info", "No shared non-infra scenarios"],
      identical: ["info", "info", "Identical outcomes"],
      significant_improvement: ["pass", "check", "Significant improvement in B"],
      significant_regression: ["fail", "x", "Significant regression in B"],
      inconclusive_noise: ["partial", "alert", "Inconclusive across shared scenarios"],
    };
    const pv = pairedVerdictMap[ps.verdict] || ["plain", "minus", "Paired comparison"];
    const ciDetail =
      ps.shared_count > 0
        ? `${fmtSignedPct(ps.mean_pct_delta)} pts · 95% CI [${fmtSignedPct(ps.ci95_low_pct)}, ${fmtSignedPct(ps.ci95_high_pct)}] pts · 3-tier sign p = ${ps.sign_p_value ?? 1} · ${ps.shared_count} shared`
        : "No shared gradable scenarios to compute paired confidence interval.";
    const selectorSnippet = discordantIds.length ? `--scenarios ${discordantIds.join(" ")}` : "";
    const verdict =
      mc.discordant_pairs === 0
        ? ["info", "info", "Identical pass/fail outcomes", "No discordant pairs, so there is nothing to test."]
        : mc.significant
          ? [
              "pass",
              "check",
              `Significant: ${mc.direction === "B" ? "candidate B" : "baseline A"} is better`,
              `p = ${mc.p_value} · χ² = ${mc.chi2} · ${mc.discordant_pairs} discordant pairs (A only ${mc.a_only_pass}, B only ${mc.b_only_pass})`,
            ]
          : [
              "plain",
              "minus",
              "Not significant",
              `p = ${mc.p_value} · χ² = ${mc.chi2} · ${mc.discordant_pairs} discordant pairs (A only ${mc.a_only_pass}, B only ${mc.b_only_pass})`,
            ];
    const scoreLabel = (val, runObj) =>
      val !== null && val !== undefined ? String(val) : runObj?.rating === "Withheld" ? "Withheld" : "—";
    body.push(
      h(
        "div",
        { class: "stats" },
        stat("Score A → B", `${scoreLabel(s.score_a, cmp.run_a)} → ${scoreLabel(s.score_b, cmp.run_b)}`, {
          extra:
            scoreDelta === null || scoreDelta === undefined
              ? null
              : h("div", { class: scoreDelta >= 0 ? "delta-pos" : "delta-neg", text: `${scoreDelta >= 0 ? "+" : ""}${scoreDelta} points of score` }),
        }),
        stat("Points", `${s.total_points_a} → ${s.total_points_b}`, { small: `(${s.total_delta >= 0 ? "+" : ""}${s.total_delta})` }),
        stat("Improved", s.improved, { cls: "stat-pass", icon: "check" }),
        stat("Regressed", s.regressed, { cls: "stat-fail", icon: "x" }),
        stat("Unchanged", s.unchanged, { icon: "minus" })
      ),
      h(
        "div",
        { class: "card card-pad section-spacer" },
        h("div", { class: "eyebrow", text: "Paired 3-tier signal vs noise" }),
        h("div", { class: "verdict" }, h("span", { class: `chip chip-${pv[0]}` }, icon(pv[1]), pv[2]), h("span", { class: "muted mono", text: ciDetail })),
        selectorSnippet
          ? h(
              "div",
              { class: "toolbar section-spacer" },
              h("span", { class: "muted", text: `Re-test ${discordantIds.length} discordant ${discordantIds.length === 1 ? "scenario" : "scenarios"}:` }),
              h("code", { id: "cmp-discordant-selector", class: "mono", text: selectorSnippet }),
              h("button", {
                type: "button",
                class: "btn btn-ghost",
                onclick: (ev) => {
                  const btn = ev.currentTarget;
                  navigator.clipboard
                    ?.writeText(selectorSnippet)
                    .then(() => {
                      if (!(btn instanceof HTMLElement)) return;
                      btn.textContent = "Copied";
                      announce("Copied --scenarios command");
                      setTimeout(() => {
                        btn.textContent = "Copy --scenarios";
                      }, 1500);
                    })
                    .catch(() => {});
                },
                text: "Copy --scenarios",
              })
            )
          : null
      ),
      h(
        "div",
        { class: "card card-pad section-spacer" },
        h("div", { class: "eyebrow", text: "McNemar's paired test" }),
        h("div", { class: "verdict" }, h("span", { class: `chip chip-${verdict[0]}` }, icon(verdict[1]), verdict[2]), h("span", { class: "muted mono", text: verdict[3] }))
      )
    );

    const all = cmp.deltas || [];
    const filters = [
      ["all", "All", () => true],
      ["changed", "Changed", (d) => d.outcome !== "unchanged"],
      ["regressed", "Regressed", (d) => d.outcome === "regressed"],
      ["improved", "Improved", (d) => d.outcome === "improved"],
    ];
    const active = filters.find(([id]) => id === state.compareFilter) || filters[0];
    const deltas = all.filter(active[2]);
    body.push(
      h("h2", { class: "section-title" }, "Scenario deltas", h("span", { class: "count", text: `${deltas.length} of ${all.length}` })),
      h(
        "div",
        { class: "toolbar" },
        segmented(
          filters.map(([id, label, test]) => [id, label, all.filter(test).length]),
          state.compareFilter,
          (id) => {
            state.compareFilter = id;
            renderCompareView(toolRuns);
          },
          "Filter scenario deltas"
        ),
        h("span", { class: "muted", text: "Select a row to compare both traces side by side." })
      ),
      renderTable(
        ["Scenario", "Title", "Baseline A", "Candidate B", "Δ pts", { text: "Δ time", cls: "num" }, "Summary"],
        compareRows(deltas, cmp),
        { emptyText: "No scenarios match this filter.", ariaLabel: "Scenario comparison deltas" }
      )
    );
  }

  preserveFocus(workspace, () => setChildren(workspace, head, versus, ...body));
  if (cmp?.deltas) {
    for (const d of cmp.deltas) {
      if (state.expandedCompareScenarios.has(d.scenario_id)) ensureCompareTraces(cmp, d);
    }
  }
}
