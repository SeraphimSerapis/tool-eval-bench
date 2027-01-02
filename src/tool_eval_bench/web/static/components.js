// Shared UI primitive components built with safe DOM nodes.

import { fmtFigure, fmtNumber, h, icon, splitModel, tierFor } from "./dom.js";

export const STATUS_ICONS = {
  pass: "check",
  completed: "check",
  partial: "minus",
  interrupted: "pause",
  excluded: "alert",
  fail: "x",
  failed: "x",
  running: "activity",
};

// Status always pairs a color with an icon and a word, never color alone.
export function chip(status, label) {
  const key = String(status || "").toLowerCase();
  const known = STATUS_ICONS[key];
  return h(
    "span",
    { class: `chip ${known ? `chip-${key}` : "chip-plain"}` },
    known ? icon(known) : null,
    label ?? (status || "unknown")
  );
}

export function ring(value, opts = {}) {
  const hasValue = value !== null && value !== undefined && !Number.isNaN(Number(value));
  const pct = hasValue ? Math.max(0, Math.min(100, Number(value))) : 0;
  const tier = opts.tier ?? (hasValue ? tierFor(pct) : "");
  const el = h(
    "div",
    {
      class: `ring ${tier} ${hasValue ? "" : "ring-empty"} ${opts.cls || ""}`,
      role: "img",
      "aria-label": opts.title || (hasValue ? `Score ${Math.round(pct)} of 100` : "No score"),
      style: { "--value": opts.animate ? 0 : pct },
    },
    h("span", { class: "ring-label", text: opts.label ?? (hasValue ? Math.round(pct) : "—") }),
    opts.sub ? h("span", { class: "ring-sub", text: opts.sub }) : null
  );
  if (opts.animate) {
    // Two frames: the first paints 0, the second lets the transition run.
    requestAnimationFrame(() => requestAnimationFrame(() => el.style.setProperty("--value", pct)));
  }
  return el;
}

// Tool-call runs have a 0-100 score. Every other mode stores measurements,
// and the server picks the one figure (its headline) the UI shows instead.
export function isToolEval(run) {
  return (run.run_type || "tool_eval") === "tool_eval";
}

export function hasFigure(headline) {
  return Boolean(headline) && headline.value !== null && headline.value !== undefined;
}

export function metric(headline, opts = {}) {
  const has = hasFigure(headline);
  const value = has ? Number(headline.value) : null;
  // The list slot is narrow: large values drop their decimals.
  const shown = has ? (Math.abs(value) >= 100 ? Math.round(value).toLocaleString() : fmtNumber(value)) : "—";
  return h(
    "div",
    {
      class: `metric ${has ? "" : "metric-empty"} ${opts.cls || ""}`,
      role: "img",
      "aria-label": has ? `${headline.label} ${fmtFigure(headline.value, headline.unit)}` : "Nothing measured",
      title: has && headline.detail ? headline.detail : null,
    },
    h("span", { class: "metric-value", text: shown }),
    has && headline.unit ? h("span", { class: "metric-unit", text: headline.unit }) : null,
    has && opts.withLabel ? h("span", { class: "metric-label", text: headline.label }) : null
  );
}

export function typeChip(run) {
  return h("span", { class: "chip chip-type", text: run.type_label || run.run_type });
}

export function bar(pct, cls = "") {
  return h("div", { class: `bar ${cls}`, role: "presentation" }, h("span", { style: { "--value": pct } }));
}

export function ppfBar(p, q, f) {
  return h(
    "div",
    { class: "ppf", role: "presentation" },
    h("span", { class: "p", style: { "--value": p } }),
    h("span", { class: "q", style: { "--value": q } }),
    h("span", { class: "f", style: { "--value": f } })
  );
}

export function emptyState(iconName, title, text, ...actions) {
  return h(
    "div",
    { class: "empty", role: iconName === "alert" ? "alert" : null },
    h("div", { class: "empty-icon" }, icon(iconName)),
    h("h2", { text: title }),
    text ? h("p", { text }) : null,
    actions.length ? h("div", { class: "quick-links" }, actions) : null
  );
}

export function stat(label, value, opts = {}) {
  return h(
    "div",
    { class: `card stat ${opts.cls || ""}` },
    h("div", { class: "stat-label" }, opts.icon ? icon(opts.icon) : null, label),
    h("div", { class: "stat-value" }, value, opts.small ? h("small", { text: ` ${opts.small}` }) : null),
    opts.extra || null
  );
}

export function banner(kind, iconName, ...content) {
  return h(
    "div",
    { class: `banner banner-${kind}`, role: kind === "danger" ? "alert" : "status" },
    icon(iconName),
    h("div", {}, content)
  );
}

export function spacedBanner(kind, iconName, ...content) {
  return h("div", { class: "section-spacer" }, banner(kind, iconName, ...content));
}

export function segmented(options, current, onPick, label) {
  return h(
    "div",
    { class: "segmented", role: "group", "aria-label": label },
    options.map(([id, text, count]) =>
      h(
        "button",
        { type: "button", "aria-pressed": String(current === id), onclick: () => onPick(id) },
        text,
        count !== undefined ? h("span", { class: "count", text: count }) : null
      )
    )
  );
}

export function tile(status, title, opts = {}) {
  if (opts.onclick) {
    return h("button", {
      type: "button",
      class: `tile tile-${status}`,
      title,
      dataset: opts.dataset || null,
      "aria-label": title,
      "aria-pressed": opts.pressed ? "true" : null,
      onclick: opts.onclick,
    });
  }
  return h("span", {
    class: `tile tile-${status}`,
    role: "img",
    title,
    dataset: opts.dataset || null,
    "aria-label": title,
  });
}

export function legend(opts = {}) {
  const items = [
    ["pass", "Pass"],
    ["partial", "Partial"],
    ["fail", "Fail"],
    ...(opts.showExcluded ? [["excluded", "Excluded"]] : []),
    ["held", "Held out"],
  ];
  return h(
    "div",
    { class: "legend" },
    items.map(([cls, text]) => h("span", {}, h("i", { class: `tile-${cls}` }), text))
  );
}

export function categoryLegend(items) {
  if (!items || !items.length) return null;
  return h(
    "div",
    { class: "cat-legend" },
    items.map(({ id, label }) =>
      h("span", {}, h("b", { text: id }), label ? ` ${label}` : null)
    )
  );
}

export function modelBlock(model, cls, displayModel = null) {
  const { org, name } = splitModel(model, displayModel);
  return h(
    "div",
    { class: cls, title: model },
    org ? h("span", { class: cls === "run-model" ? "run-org" : "org", text: org }) : null,
    h("span", { class: cls === "run-model" ? "run-name" : "name", text: name })
  );
}

export function disclosureCell(label, open, onToggle) {
  return h(
    "td",
    {},
    h(
      "button",
      { type: "button", class: "disclosure", "aria-expanded": String(open), onclick: onToggle },
      icon("chevron"),
      h("span", { class: "mono muted", text: label })
    )
  );
}

export function renderTable(headers, bodyRows, opts = {}) {
  const ths = headers.map((col) => {
    if (typeof col === "string") return h("th", { scope: "col", text: col });
    const { cls, title, content, text, label } = col;
    return h(
      "th",
      { scope: "col", class: cls || null, title: title || null, text: content ? null : (text ?? label) },
      content || null
    );
  });
  const rows = bodyRows.length
    ? bodyRows
    : opts.emptyText
      ? [h("tr", {}, h("td", { colspan: headers.length, class: "muted", text: opts.emptyText }))]
      : [];
  return h(
    "div",
    { class: "table-wrap", tabindex: "0", role: "region", "aria-label": opts.ariaLabel || "Data table" },
    h("table", { class: "table" }, h("thead", {}, h("tr", {}, ths)), h("tbody", {}, rows))
  );
}

export function preserveScroll(container, render) {
  const top = container.scrollTop;
  render();
  container.scrollTop = top;
}

export function renderTraceBlock({ label, text, busy = false, dataset = null }) {
  return h("pre", {
    class: "trace",
    role: "group",
    tabindex: "0",
    "aria-label": label,
    "aria-busy": busy ? "true" : null,
    ...(dataset ? { dataset } : {}),
    text,
  });
}
