// Run launcher form, server/reviewer probing, and resume/open entry points.

import { byId, h, icon, setButtonBusy, setChildren } from "./dom.js";
import { ensureSchema, MODEL_CUSTOM, postJson, state } from "./state.js";
import { categoryLegend, emptyState } from "./components.js";
import { connectLiveStream, renderLiveObserverPane } from "./live.js";

let nav = null;

export function initLauncher(navApi) {
  nav = navApi;
}

// Builds the launcher form once. Later calls only refresh the observer pane,
// so switching tabs or resuming never resets what the user typed.
export function loadLiveView() {
  const init = state.liveViewInit;
  if (init.phase === "ready") {
    renderLiveObserverPane();
    return Promise.resolve(true);
  }
  if (init.phase === "loading" && init.promise) {
    return init.promise.then((ready) => {
      if (ready) renderLiveObserverPane();
      return ready;
    });
  }
  const workspace = byId("live-workspace");
  if (!workspace) {
    init.phase = "idle";
    init.promise = null;
    return Promise.resolve(false);
  }
  init.phase = "loading";
  const promise = (async () => {
    try {
      await ensureSchema();
    } catch (err) {
      setChildren(workspace, emptyState("alert", "Could not load the launcher", err.message));
      if (init.promise === promise) {
        init.phase = "idle";
        init.promise = null; // allow a retry on the next visit
      }
      return false;
    }
    renderLiveWorkspace();
    if (init.promise === promise) init.phase = "ready";
    return true;
  })();
  init.promise = promise;
  return promise;
}

function field(label, control, hint, forId) {
  const targetId = forId || control.id;
  const hintId = hint && targetId ? `${targetId}-hint` : null;
  if (hintId) {
    const targetEl =
      control.id === targetId
        ? control
        : (control.children || []).find?.((c) => c?.id === targetId) ||
          control.querySelector?.(`#${targetId}`);
    if (targetEl) {
      const existing = targetEl.getAttribute?.("aria-describedby");
      const ids = existing ? `${existing} ${hintId}` : hintId;
      targetEl.setAttribute?.("aria-describedby", ids);
    }
  }
  return h(
    "div",
    { class: "field" },
    h("label", { class: "field-label", for: targetId, text: label }),
    control,
    hint ? h("span", { id: hintId, class: "field-hint", text: hint }) : null
  );
}

function setFeedback(id, kind, text) {
  const el = byId(id);
  if (!el) return;
  el.className = `probe-status ${kind ? `is-${kind}` : ""}`;
  el.textContent = text;
}

// The probe fills a <select> rather than a <datalist>: browsers filter
// datalist options by the input's current value, so auto-filling the first
// model hid every other entry and made the list look unclickable. A free
// text field stays available behind the "Custom model ID…" entry for
// servers that advertise nothing or report names only the user knows.
function syncModelPicker(options = {}) {
  const selectEl = byId("launch-model-select");
  const customInput = byId("launch-model");
  if (!selectEl || !customInput) return;
  const customSelected = selectEl.value === MODEL_CUSTOM || selectEl.value === "";
  customInput.hidden = !customSelected;
  if (options.focus && customSelected) customInput.focus();
}

function readModelField() {
  const selectEl = byId("launch-model-select");
  const customInput = byId("launch-model");
  if (!selectEl || selectEl.value === MODEL_CUSTOM) return (customInput?.value || "").trim();
  if (selectEl.value === "" && customInput && !customInput.hidden) return (customInput.value || "").trim();
  return selectEl.value;
}

function fillModelPicker(models, preferred = "") {
  const selectEl = byId("launch-model-select");
  const customInput = byId("launch-model");
  if (!selectEl || !customInput) return;
  const list = (models || []).filter((m) => m && m.id);
  const typed = customInput.value.trim();
  const wasCustom = selectEl.value === MODEL_CUSTOM;
  const wanted = (preferred || (wasCustom ? typed : selectEl.value) || "").trim();

  const options = list.length
    ? list.map((m) => h("option", { value: m.id, text: m.display_name || m.id }))
    : [h("option", { value: "", text: state.serverProbe.attempted ? "Endpoint reported no models" : "Probe the endpoint to list models", disabled: true })];
  options.push(h("option", { value: MODEL_CUSTOM, text: "Custom model ID…" }));
  selectEl.replaceChildren(...options);

  if (list.some((m) => m.id === wanted)) selectEl.value = wanted;
  else if (wasCustom && typed) selectEl.value = MODEL_CUSTOM;
  else if (list.length) selectEl.value = list[0].id;
  else {
    selectEl.value = MODEL_CUSTOM;
    if (wanted) customInput.value = wanted;
  }
  syncModelPicker();
}

function invalidateProbe({ probe, btnId, feedbackId, idleText = "" }) {
  if (probe.abortController) {
    const controller = probe.abortController;
    probe.abortController = null;
    controller.abort();
  }
  probe.seq += 1;
  probe.phase = "idle";
  const btn = byId(btnId);
  setButtonBusy(btn, false);
  const feedback = byId(feedbackId);
  if (feedback && /\bis-busy\b/.test(feedback.className || "")) {
    setFeedback(feedbackId, "", idleText);
  }
}

function invalidateReviewerProbe() {
  invalidateProbe({
    probe: state.reviewerProbe,
    btnId: "probe-reviewer-btn",
    feedbackId: "reviewer-probe-feedback",
    idleText: "",
  });
}

function invalidateServerAndMaybeReviewerProbe() {
  invalidateProbe({
    probe: state.serverProbe,
    btnId: "probe-server-btn",
    feedbackId: "probe-feedback",
    idleText: "Leave empty to auto-discover a local server.",
  });
  if (!(byId("launch-reviewer-base-url")?.value.trim() || "")) {
    invalidateReviewerProbe();
  }
}

async function runProbe({ probe, btnId, feedbackId, busyText, payload, onReachable, onUnreachable }) {
  if (probe.phase === "probing") return;
  if (probe.abortController) {
    const prev = probe.abortController;
    probe.abortController = null;
    prev.abort();
  }
  const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  probe.abortController = controller;
  const seq = ++probe.seq;
  probe.phase = "probing";
  const btn = byId(btnId);
  setButtonBusy(btn, true);
  setFeedback(feedbackId, "busy", busyText);
  try {
    const options = controller ? { signal: controller.signal } : undefined;
    const res = await postJson("/api/probe", payload, options);
    if (seq !== probe.seq) return;
    probe.abortController = null;
    if (!res.reachable) {
      probe.phase = "error";
      setFeedback(feedbackId, "error", onUnreachable ? onUnreachable(res) : res.error || "Unreachable");
      return;
    }
    probe.phase = "ready";
    setFeedback(feedbackId, "ok", onReachable(res));
  } catch (err) {
    if (err?.name === "AbortError" || seq !== probe.seq) return;
    probe.abortController = null;
    probe.phase = "error";
    setFeedback(feedbackId, "error", err.message);
  } finally {
    if (seq === probe.seq) {
      probe.abortController = null;
      setButtonBusy(btn, false);
    }
  }
}

async function probeServer() {
  const urlInput = byId("launch-base-url");
  await runProbe({
    probe: state.serverProbe,
    btnId: "probe-server-btn",
    feedbackId: "probe-feedback",
    busyText: "Probing server…",
    payload: {
      base_url: urlInput?.value.trim() || undefined,
      wire_format: byId("launch-wire-format")?.value || "auto",
      api_key: byId("launch-api-key")?.value.trim() || undefined,
    },
    onReachable: (res) => {
      state.serverProbe.models = res.models || [];
      state.serverProbe.attempted = true;
      if (urlInput && !urlInput.value.trim() && res.resolved_base_url) urlInput.value = res.resolved_base_url;
      const backendSel = byId("launch-backend");
      if (backendSel && res.backend && res.backend !== "unknown") backendSel.value = res.backend;
      fillModelPicker(state.serverProbe.models);
      return `Connected to ${res.server_name || res.backend || "server"} · ${state.serverProbe.models.length} model${state.serverProbe.models.length === 1 ? "" : "s"}`;
    },
  });
}

function urlOrigin(url) {
  const trimmed = (url || "").trim();
  if (!trimmed) return "";
  try {
    return new URL(trimmed).origin;
  } catch {
    return trimmed;
  }
}

// The server a reviewer request goes to: its own URL, or the benchmarked one
// when the reviewer URL is blank.
function effectiveReviewerOrigin() {
  const own = byId("launch-reviewer-base-url")?.value.trim() || "";
  return urlOrigin(own || byId("launch-base-url")?.value || "");
}

// A reviewer key belongs to the server it was typed for. When the effective
// reviewer origin changes, the key is cleared, so it never travels there.
function bindReviewerKeyToOrigin() {
  invalidateReviewerProbe();
  const key = byId("launch-reviewer-api-key");
  if (!key) return;
  state.reviewerKeyBinding.boundOrigin = key.value ? effectiveReviewerOrigin() : "";
  state.reviewerKeyBinding.clearedNoticePending = false;
}

// Returns whether it cleared the key.
function forgetReviewerKeyOnNewOrigin() {
  const key = byId("launch-reviewer-api-key");
  if (!key || !key.value) return false;
  const now = effectiveReviewerOrigin();
  const bound = state.reviewerKeyBinding.boundOrigin;
  if (!bound) {
    // Typed before either URL was known: it belongs to the first one entered.
    state.reviewerKeyBinding.boundOrigin = now;
    return false;
  }
  if (bound !== now) {
    key.value = "";
    state.reviewerKeyBinding.boundOrigin = "";
    // Remembered until the next probe, launch, or resume reports it: the URL
    // field's change event usually clears the key before a button click runs.
    state.reviewerKeyBinding.clearedNoticePending = true;
    invalidateReviewerProbe();
    setFeedback("reviewer-probe-feedback", "error", "The reviewer API key was cleared: it was entered for another server.");
    return true;
  }
  return false;
}

async function probeReviewer() {
  const cleared = forgetReviewerKeyOnNewOrigin() || state.reviewerKeyBinding.clearedNoticePending;
  state.reviewerKeyBinding.clearedNoticePending = false;
  // A blank reviewer URL means the benchmarked server, as for a launch, and
  // then the benchmark's wire format applies too.
  const ownUrl = byId("launch-reviewer-base-url")?.value.trim() || "";
  const url = ownUrl || byId("launch-base-url")?.value.trim() || "";
  if (!url) {
    setFeedback("reviewer-probe-feedback", "error", "Enter the reviewer's Base URL, or the benchmark Base URL to review on that server.");
    return;
  }
  // The same rule as a launch: without a key of its own, a reviewer on the
  // benchmarked server's origin uses the run's key; elsewhere it gets none.
  const ownKey = byId("launch-reviewer-api-key")?.value.trim() || "";
  const mainUrl = byId("launch-base-url")?.value || "";
  const sameOrigin = urlOrigin(mainUrl) !== "" && urlOrigin(url) === urlOrigin(mainUrl);
  const runKey = byId("launch-api-key")?.value.trim() || "";
  const sentKey = ownKey || (sameOrigin ? runKey : "");
  await runProbe({
    probe: state.reviewerProbe,
    btnId: "probe-reviewer-btn",
    feedbackId: "reviewer-probe-feedback",
    busyText: "Probing reviewer…",
    payload: {
      purpose: "reviewer",
      base_url: url,
      api_key: sentKey || undefined,
      wire_format: ownUrl ? undefined : byId("launch-wire-format")?.value || "auto",
    },
    onUnreachable: (res) => {
      const hint = sentKey
        ? ""
        : sameOrigin
          ? " · if the server takes its key from TOOL_EVAL_API_KEY, enter it in the API key field to probe"
          : " · if the reviewer needs a key, enter it in the Reviewer API key field";
      return `${res.error || "Unreachable"}${hint}`;
    },
    onReachable: (res) => {
      const models = (res.models || []).filter((m) => m && m.id);
      state.reviewerProbe.models = models;
      state.reviewerProbe.attempted = true;
      setChildren(byId("launch-reviewer-models"), ...models.map((m) => h("option", { value: m.id, text: m.display_name || m.id })));
      const modelInput = byId("launch-reviewer-model");
      const current = modelInput ? modelInput.value.trim() : "";
      let replaced = "";
      if (modelInput && models.length && !models.some((m) => m.id === current)) {
        if (current) {
          replaced = current;
          modelInput.value = models[0].id;
        } else if (models.length === 1) {
          modelInput.value = models[0].id;
        }
      }
      const note = cleared ? " · the API key entered for another server was cleared" : "";
      const swap = replaced ? ` · ${replaced} is not listed here, now ${modelInput.value}` : "";
      return `Reviewer reachable · ${models.length} model${models.length === 1 ? "" : "s"}${swap}${note}`;
    },
  });
}

// Reviewer fields go out only with a reviewer model: a blank model is a solo run.
function readReviewerFields() {
  if (forgetReviewerKeyOnNewOrigin()) {
    state.reviewerKeyBinding.clearedNoticePending = false;
    return {
      ok: false,
      error: "The reviewer API key was cleared because the server changed. Re-enter it for this server or submit again to continue without it.",
      fieldId: "launch-reviewer-api-key",
    };
  }
  const model = byId("launch-reviewer-model")?.value.trim() || "";
  if (!model) return { ok: true, fields: {} };
  const rounds = readNumericField("launch-reviewer-max-rounds", 1, "Reviews per turn");
  if (!rounds.ok) return rounds;
  if (!Number.isInteger(rounds.value) || rounds.value < 1) {
    return {
      ok: false,
      error: "Reviews per turn must be a whole number of at least 1.",
      fieldId: "launch-reviewer-max-rounds",
    };
  }
  const tempRaw = byId("launch-reviewer-temperature")?.value.trim() || "";
  const temperature = tempRaw === "" ? { ok: true, value: undefined } : readNumericField("launch-reviewer-temperature", undefined, "Reviewer temperature");
  if (!temperature.ok) return temperature;
  return {
    ok: true,
    fields: {
      reviewer_model: model,
      reviewer_base_url: byId("launch-reviewer-base-url")?.value.trim() || undefined,
      reviewer_api_key: byId("launch-reviewer-api-key")?.value.trim() || undefined,
      reviewer_scope: byId("launch-reviewer-scope")?.value || "turns",
      reviewer_max_rounds: rounds.value,
      reviewer_temperature: temperature.value,
    },
  };
}

function renderLiveWorkspace() {
  const workspace = byId("live-workspace");
  const schema = state.launcherSchema;
  if (!workspace || !schema) return;
  const defaults = schema.defaults || {};

  const input = (id, props = {}) => h("input", { id, class: "input", ...props });
  const numField = (label, id, props, hint) => field(label, input(id, { type: "number", class: "input mono", ...props }), hint);
  const select = (id, options, value) =>
    h("select", { id, class: "select", value }, options.map(([v, t]) => h("option", { value: v, text: t })));

  const endpoint = h(
    "div",
    { class: "card launcher-section" },
    h("div", { class: "eyebrow" }, icon("server"), "Endpoint"),
    field(
      "Base URL",
      h(
        "div",
        { class: "input-row" },
        input("launch-base-url", {
          class: "input mono",
          placeholder: "http://localhost:8000",
          value: defaults.base_url || "",
          autocomplete: "off",
          oninput: invalidateServerAndMaybeReviewerProbe,
          onchange: () => {
            forgetReviewerKeyOnNewOrigin();
            invalidateServerAndMaybeReviewerProbe();
          },
        }),
        h("button", { type: "button", id: "probe-server-btn", class: "btn", onclick: probeServer }, icon("radio"), "Probe")
      ),
      null,
      "launch-base-url"
    ),
    h("div", { id: "probe-feedback", class: "probe-status", role: "status", text: "Leave empty to auto-discover a local server." }),
    field(
      "Model",
      h(
        "div",
        { class: "model-picker" },
        h("select", { id: "launch-model-select", class: "select", onchange: () => syncModelPicker({ focus: true }) }),
        h("input", {
          id: "launch-model",
          class: "input mono",
          "aria-label": "Custom model ID",
          placeholder: "e.g. Qwen/Qwen3-8B",
          autocomplete: "off",
          hidden: true,
        })
      ),
      "Probe the endpoint to fill this list, or pick Custom model ID.",
      "launch-model-select"
    ),
    h(
      "div",
      { class: "grid-2" },
      field("Backend", select("launch-backend", (schema.backends || []).map((b) => [b, b]), defaults.backend || "unknown")),
      field("Wire format", select("launch-wire-format", (schema.wire_formats || ["auto"]).map((w) => [w, w]), "auto"))
    ),
    field("API key", input("launch-api-key", { type: "password", class: "input mono", placeholder: "Uses TOOL_EVAL_API_KEY if blank", autocomplete: "off" }), "Sent to the endpoint only; never stored.")
  );

  const presetSelect = h(
    "select",
    {
      id: "launch-preset",
      class: "select",
      onchange: (ev) => {
        const box = byId("custom-selection-fields");
        if (box) box.hidden = ev.target.value !== "custom";
      },
    },
    (schema.presets || []).map((p) => h("option", { value: p.id, text: p.label }))
  );

  const suite = h(
    "div",
    { class: "card launcher-section" },
    h("div", { class: "eyebrow" }, icon("layers"), "Scenarios"),
    field("Suite", presetSelect),
    h(
      "div",
      { id: "custom-selection-fields", class: "field", hidden: true },
      h("span", { class: "field-label", text: "Categories" }),
      h(
        "div",
        { class: "checks", role: "group", "aria-label": "Categories" },
        (schema.categories || []).map((cat) => {
          const hasCount = cat.count !== null && cat.count !== undefined;
          const unit = cat.count === 1 ? "scenario" : "scenarios";
          const prefix = hasCount ? `${cat.id} ${cat.count} ${unit}` : String(cat.id);
          const ariaLabel = cat.label ? `${prefix}, ${cat.label}` : prefix;
          return h(
            "label",
            { class: "check-chip", title: cat.label },
            h("input", {
              type: "checkbox",
              class: "launch-cat-cb",
              value: cat.id,
              "aria-label": ariaLabel,
            }),
            h(
              "span",
              {},
              h("span", { class: "check-chip-box", "aria-hidden": "true" }, icon("check")),
              h("b", { class: "mono", text: cat.id }),
              hasCount ? h("span", { class: "count", text: cat.count }) : null
            )
          );
        })
      ),
      field("Scenario IDs", input("launch-scenarios", { class: "input mono", placeholder: "TC-01, TC-12, TC-46" }), "Optional; overrides the categories."),
      categoryLegend((schema.categories || []).map((cat) => ({ id: cat.id, label: cat.label })))
    )
  );

  const advanced = h(
    "details",
    { class: "card launcher-section advanced" },
    h("summary", {}, icon("chevron"), icon("sliders"), "Advanced settings"),
    h(
      "div",
      { class: "grid-2" },
      numField("Temperature", "launch-temperature", { step: "0.05", min: "0", max: "2", value: defaults.temperature ?? 0 }),
      numField("Seed", "launch-seed", { step: "1", placeholder: "Unseeded" }, "Optional; blank leaves the run unseeded."),
      numField("Concurrency", "launch-parallel", { step: "1", min: "1", max: "32", value: defaults.concurrency ?? 1 }),
      numField("Max turns", "launch-max-turns", { step: "1", min: "1", max: "25", value: defaults.max_turns ?? 8 }),
      numField("Timeout (s)", "launch-timeout", { step: "5", min: "5", max: "1800", value: defaults.timeout_seconds ?? 120 })
    ),
    h("div", { class: "section-spacer" }, field("Run label", input("launch-label", { placeholder: "e.g. vllm-0.11-fp8-baseline" })))
  );

  const reviewerBaseUrlInput = input("launch-reviewer-base-url", {
    class: "input mono",
    placeholder: "Blank: the benchmarked server",
    autocomplete: "off",
    oninput: invalidateReviewerProbe,
    onchange: forgetReviewerKeyOnNewOrigin,
  });
  reviewerBaseUrlInput.addEventListener?.("change", invalidateReviewerProbe);

  const reviewerSection = h(
    "details",
    { class: "card launcher-section advanced", id: "launch-reviewer-section" },
    h("summary", {}, icon("chevron"), icon("eye"), "Reviewer (optional)"),
    h("span", { class: "field-hint", text: "A second model reviews each turn before it runs, and the benchmarked model revises a rejected turn. The score belongs to the pair. Leave the model empty for a solo run." }),
    field(
      "Reviewer base URL",
      h(
        "div",
        { class: "input-row" },
        reviewerBaseUrlInput,
        h("button", { type: "button", id: "probe-reviewer-btn", class: "btn", onclick: probeReviewer }, icon("radio"), "Probe")
      ),
      null,
      "launch-reviewer-base-url"
    ),
    h("div", { id: "reviewer-probe-feedback", class: "probe-status", role: "status" }),
    field("Reviewer model", input("launch-reviewer-model", { class: "input mono", placeholder: "Probe to list models, or type an ID", autocomplete: "off", list: "launch-reviewer-models" })),
    h("datalist", { id: "launch-reviewer-models" }),
    field("Reviewer API key", input("launch-reviewer-api-key", { type: "password", class: "input mono", placeholder: "Blank: the run's key, on the same server only", autocomplete: "off", oninput: bindReviewerKeyToOrigin, onchange: bindReviewerKeyToOrigin }), "Sent to the reviewer only; never stored."),
    h(
      "div",
      { class: "grid-2" },
      field("Scope", select("launch-reviewer-scope", [["turns", "Every turn"], ["tools", "Tool-call turns"], ["final", "Final replies"]], "turns")),
      numField("Reviews per turn", "launch-reviewer-max-rounds", { step: "1", min: "1", max: "5", value: 1 }),
      numField("Reviewer temperature", "launch-reviewer-temperature", { step: "0.05", min: "0", max: "2", placeholder: "Same as the run" })
    )
  );

  const form = h(
    "form",
    { id: "launch-run-form", onsubmit: submitLaunch, novalidate: true },
    endpoint,
    reviewerSection,
    suite,
    advanced,
    h("div", { id: "launch-error-msg", class: "banner banner-danger", role: "alert", hidden: true }),
    h("button", { type: "submit", id: "launch-submit-btn", class: "btn btn-primary btn-block" }, icon("play"), "Start benchmark run")
  );

  setChildren(
    workspace,
    h("aside", { class: "launcher", "aria-label": "Launch a benchmark run" }, h("h1", { class: "rail-title", text: "Launch a run" }), h("div", { class: "section-spacer" }, form)),
    h("section", { id: "live-observer-pane", class: "observer", "aria-label": "Live run progress" })
  );
  fillModelPicker(state.serverProbe.models, defaults.model || "");
  renderLiveObserverPane();
}

function clearLaunchFieldErrors() {
  for (const el of document.querySelectorAll?.("#launch-run-form [aria-invalid]") || []) {
    el.removeAttribute?.("aria-invalid");
    const desc = el.getAttribute?.("aria-describedby") || "";
    const kept = desc
      .split(/\s+/)
      .filter((id) => id && id !== "launch-error-msg")
      .join(" ");
    if (kept) el.setAttribute?.("aria-describedby", kept);
    else el.removeAttribute?.("aria-describedby");
  }
}

function showLaunchError(message, fieldId = null) {
  const box = byId("launch-error-msg");
  if (box) {
    box.replaceChildren(icon("alert"), h("div", { text: message }));
    box.hidden = false;
  }
  clearLaunchFieldErrors();
  if (fieldId) {
    const target = byId(fieldId);
    if (target) {
      target.setAttribute?.("aria-invalid", "true");
      const existing = target.getAttribute?.("aria-describedby") || "";
      const ids = existing.split(/\s+/).filter(Boolean);
      if (!ids.includes("launch-error-msg")) ids.push("launch-error-msg");
      target.setAttribute?.("aria-describedby", ids.join(" "));
      const details = target.closest?.("details");
      if (details) details.open = true;
      target.focus?.();
    }
  }
}

function readNumericField(id, fallback, label) {
  const el = byId(id);
  if (!el) return { ok: true, value: fallback };
  if (el.validity?.badInput) return { ok: false, error: `${label} must be a valid number.`, fieldId: id };
  const raw = el.value.trim();
  if (raw === "") return { ok: true, value: fallback };
  const num = Number(raw);
  if (!Number.isFinite(num)) return { ok: false, error: `${label} must be a finite number.`, fieldId: id };
  return { ok: true, value: num };
}

// The seed is optional, so a blank field must stay unseeded instead of turning
// into 0, while an explicit 0 is a seed the server accepts. Fractions are
// refused here because /api/runs takes a whole number.
function readSeedField() {
  const el = byId("launch-seed");
  if (!el) return { ok: true, value: undefined };
  if (el.validity?.badInput) return { ok: false, error: "Seed must be a whole number.", fieldId: "launch-seed" };
  const raw = el.value.trim();
  if (raw === "") return { ok: true, value: undefined };
  const num = Number(raw);
  if (!Number.isFinite(num) || !Number.isInteger(num)) {
    return { ok: false, error: "Seed must be a whole number.", fieldId: "launch-seed" };
  }
  return { ok: true, value: num };
}

async function submitLaunch(ev) {
  ev.preventDefault();
  if (state.launching) return;
  const box = byId("launch-error-msg");
  if (box) box.hidden = true;
  clearLaunchFieldErrors();
  const reviewerKeyCleared =
    forgetReviewerKeyOnNewOrigin() || state.reviewerKeyBinding.clearedNoticePending;
  if (reviewerKeyCleared) {
    state.reviewerKeyBinding.clearedNoticePending = false;
    showLaunchError(
      "The reviewer API key was cleared because the server changed. Re-enter it for this server or submit again to continue without it.",
      "launch-reviewer-api-key"
    );
    return;
  }
  const temperature = readNumericField("launch-temperature", 0, "Temperature");
  const concurrency = readNumericField("launch-parallel", 1, "Concurrency");
  const maxTurns = readNumericField("launch-max-turns", 8, "Max turns");
  const timeoutSeconds = readNumericField("launch-timeout", 120, "Timeout (s)");
  const seed = readSeedField();
  const reviewer = readReviewerFields();
  for (const parsed of [temperature, concurrency, maxTurns, timeoutSeconds, seed, reviewer]) {
    if (!parsed.ok) {
      showLaunchError(parsed.error, parsed.fieldId);
      return;
    }
  }
  const preset = byId("launch-preset")?.value || "short";
  const categoriesChecked = [...document.querySelectorAll(".launch-cat-cb:checked")].map((cb) => cb.value);
  const explicitScenarios = byId("launch-scenarios")?.value || "";
  const payload = {
    base_url: byId("launch-base-url")?.value || "",
    model: readModelField(),
    backend: byId("launch-backend")?.value || "unknown",
    wire_format: byId("launch-wire-format")?.value || "auto",
    api_key: byId("launch-api-key")?.value || undefined,
    preset,
    categories: preset === "custom" && categoriesChecked.length ? categoriesChecked : undefined,
    scenarios: preset === "custom" && explicitScenarios.trim() ? explicitScenarios : undefined,
    temperature: temperature.value,
    // undefined is dropped by JSON.stringify, so a blank field sends no seed.
    seed: seed.value,
    concurrency: concurrency.value,
    max_turns: maxTurns.value,
    timeout_seconds: timeoutSeconds.value,
    label: byId("launch-label")?.value || undefined,
    ...reviewer.fields,
  };
  if (!payload.model) {
    const customInput = byId("launch-model");
    const targetId = customInput && !customInput.hidden ? "launch-model" : "launch-model-select";
    showLaunchError("Pick a probed model or enter a custom model ID.", targetId);
    return;
  }
  const navSeq = ++state.liveNavSeq;
  state.launching = true;
  const button = byId("launch-submit-btn");
  setButtonBusy(button, true);
  try {
    const started = await postJson("/api/runs", payload);
    if (state.liveNavSeq !== navSeq) return;
    connectLiveStream(started.run_id, {
      model: started.model,
      displayModel: started.display_model,
      reviewer: started.reviewer_model,
      displayReviewer: started.display_reviewer_model,
      total: started.total_scenarios,
    });
    nav?.refreshRuns();
  } catch (err) {
    if (state.liveNavSeq !== navSeq) return;
    showLaunchError(err.message);
  } finally {
    state.launching = false;
    setButtonBusy(button, false);
  }
}

export async function resumeInterruptedRun(runId) {
  if (!runId || state.resumingRunId) return;
  const navSeq = ++state.liveNavSeq;
  state.resumingRunId = runId;
  const inspectBtn = byId("inspect-resume-btn");
  const liveBtn = byId("live-resume-btn");
  setButtonBusy(inspectBtn, true);
  setButtonBusy(liveBtn, true);
  try {
    nav?.switchView("live");
    // loadLiveView renders the form only once, so values typed earlier are
    // still there to read.
    const ready = await loadLiveView();
    if (!ready || state.liveNavSeq !== navSeq) return;
    const reviewerKeyCleared =
      forgetReviewerKeyOnNewOrigin() || state.reviewerKeyBinding.clearedNoticePending;
    if (reviewerKeyCleared) {
      state.reviewerKeyBinding.clearedNoticePending = false;
      const msg =
        "The reviewer API key was cleared because the server changed. Re-enter it for this server or resume again to continue without it.";
      showLaunchError(msg, "launch-reviewer-api-key");
      if (state.live.runId === runId) {
        state.live.errorMessage = msg;
        renderLiveObserverPane();
      }
      return;
    }
    const baseUrl = byId("launch-base-url")?.value.trim() || "";
    const apiKey = byId("launch-api-key")?.value.trim() || "";
    const wireFormat = byId("launch-wire-format")?.value || "auto";
    const res = await postJson(`/api/runs/${encodeURIComponent(runId)}/resume`, {
      base_url: baseUrl || undefined,
      api_key: apiKey || undefined,
      wire_format: wireFormat,
      // Used only when the run was reviewed: the stored reviewer URL is redacted.
      reviewer_base_url: byId("launch-reviewer-base-url")?.value.trim() || undefined,
      reviewer_api_key: byId("launch-reviewer-api-key")?.value.trim() || undefined,
    });
    if (state.liveNavSeq !== navSeq) return;
    state.resumingRunId = null;
    connectLiveStream(res.run_id, {
      model: res.model,
      displayModel: res.display_model,
      reviewer: res.reviewer_model,
      displayReviewer: res.display_reviewer_model,
      total: res.total_scenarios,
    });
  } catch (err) {
    if (state.liveNavSeq !== navSeq) return;
    state.resumingRunId = null;
    showLaunchError(err.message);
    if (state.live.runId === runId) {
      state.live.errorMessage = `Could not resume the run: ${err.message}`;
      renderLiveObserverPane();
    }
  } finally {
    if (state.resumingRunId === runId) state.resumingRunId = null;
    const curInspect = byId("inspect-resume-btn");
    const curLive = byId("live-resume-btn");
    setButtonBusy(curInspect, false);
    setButtonBusy(curLive, false);
  }
}

export async function openLiveRun(runId) {
  const navSeq = ++state.liveNavSeq;
  nav?.switchView("live");
  const ready = await loadLiveView();
  if (!ready || state.liveNavSeq !== navSeq) return;
  connectLiveStream(runId);
}
