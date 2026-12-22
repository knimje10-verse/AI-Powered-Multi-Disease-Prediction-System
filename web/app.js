const MODEL_NOTES = {
  heart: "Raw heart.csv labels were flipped (verified via exang, oldpeak & thalach); corrected to 1 = heart disease.",
  diabetes: "Zeros in Glucose, BloodPressure, SkinThickness, Insulin, and BMI are treated as missing values inside the pipeline.",
  kidney: "Small 400-row public dataset that separates cleanly — 100% test accuracy does not mean perfection on real hospital data.",
  stroke: "Only ~4.9% positive. Balanced Logistic Regression catches 80% of strokes at lower precision (13.8%).",
  liver: "Raw Dataset 1/2 was mapped to 1/0. SMOTE inside an imblearn Pipeline gave the strongest 5-fold CV recall.",
  breast_cancer: "Raw sklearn target uses 0 = malignant; flipped to 1 = malignant so recall tracks catching cancer cases.",
};

// Cleaner display labels for the UI (API field names stay 100% unchanged!)
const CLEAN_LABELS = {
  age: "Age (years)",
  Age: "Age (years)",
  sex: "Biological sex",
  cp: "Chest pain type (0–3)",
  trestbps: "Resting blood pressure (mm Hg)",
  chol: "Cholesterol (mg/dL)",
  fbs: "Fasting blood sugar > 120 mg/dL",
  restecg: "Resting ECG (0–2)",
  thalach: "Max heart rate (bpm)",
  exang: "Exercise-induced angina",
  oldpeak: "ST depression (oldpeak)",
  slope: "ST slope (0–2)",
  ca: "Major vessels colored (0–4)",
  thal: "Thalassemia code (0–3)",
  hypertension: "Hypertension history",
  heart_disease: "Heart disease history",
  ever_married: "Ever married",
  avg_glucose_level: "Average glucose (mg/dL)",
  bmi: "Body mass index (BMI)",
  BMI: "Body mass index (BMI)",
  DiabetesPedigreeFunction: "Family history score (DPF)",
  Alkaline_Phosphotase: "Alkaline phosphatase (ALP)",
  Alamine_Aminotransferase: "ALT enzyme (IU/L)",
  Aspartate_Aminotransferase: "AST enzyme (IU/L)",
  Albumin_and_Globulin_Ratio: "Albumin / Globulin ratio",
};

const BINARY_LABELS = {
  sex: { 0: "Female", 1: "Male" },
  fbs: { 0: "No", 1: "Yes" },
  exang: { 0: "No", 1: "Yes" },
  hypertension: { 0: "No", 1: "Yes" },
  heart_disease: { 0: "No", 1: "Yes" },
};

const state = {
  diseases: {},
  metrics: null,
  selected: "heart",
  samplesCache: {},
  values: {},
  history: [],
};

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  Object.entries(attrs).forEach(([k, v]) => {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  });
  children.forEach((c) => {
    if (c !== null && c !== undefined) node.append(c);
  });
  return node;
}

function getStep(spec) {
  if (spec.type === "int") return 1;
  const span = Number(spec.max) - Number(spec.min);
  if (span <= 0.5) return 0.0005;
  if (span <= 2) return 0.01;
  if (span <= 20) return 0.1;
  return 0.5;
}

function formatNum(v, spec) {
  if (spec.type === "int") return String(Math.round(Number(v)));
  const span = Number(spec.max) - Number(spec.min);
  if (span <= 0.5) return Number(v).toFixed(4);
  if (span <= 2) return Number(v).toFixed(2);
  return Number(v).toFixed(1);
}

function updateSliderFill(slider) {
  const min = Number(slider.min);
  const max = Number(slider.max);
  const val = Number(slider.value);
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
  slider.style.background = `linear-gradient(to right, #0f766e 0%, #0f766e ${pct}%, #e5e9f0 ${pct}%, #e5e9f0 100%)`;
}

async function init() {
  try {
    const [healthRes, diseasesRes, metricsRes] = await Promise.all([
      fetch("/health"),
      fetch("/diseases"),
      fetch("/metrics"),
    ]);
    const health = await healthRes.json();
    state.diseases = (await diseasesRes.json()).diseases;
    if (metricsRes.ok) state.metrics = await metricsRes.json();

    const status = document.getElementById("apiStatus");
    status.classList.add("online");
    document.getElementById("apiStatusText").textContent = `${health.models_loaded} models online`;

    renderDiseaseStrip();
    await selectDisease(Object.keys(state.diseases)[0]);
    if (state.metrics) renderMetricsView();
  } catch (err) {
    const status = document.getElementById("apiStatus");
    status.classList.add("offline");
    document.getElementById("apiStatusText").textContent = "API offline";
    document.getElementById("formError").hidden = false;
    document.getElementById("formError").textContent = "Could not reach the FastAPI server.";
  }

  bindNavigation();
  bindActions();
}

function bindNavigation() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".nav-tab").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      });
      document.querySelectorAll(".view").forEach((v) => {
        const active = v.id === `view-${target}`;
        v.hidden = !active;
        v.classList.toggle("active", active);
      });
    });
  });
}

function bindActions() {
  document.getElementById("predictForm").addEventListener("submit", onSubmitPredict);
  document.getElementById("btnHealthy").addEventListener("click", () => applyProfile("healthy"));
  document.getElementById("btnRisk").addEventListener("click", () => applyProfile("disease"));
  document.getElementById("btnReset").addEventListener("click", () => {
    const defaults = {};
    Object.entries(state.diseases[state.selected].fields).forEach(([k, s]) => (defaults[k] = s.default));
    state.values[state.selected] = defaults;
    renderFields();
  });
  document.getElementById("backToSnap").addEventListener("click", showSnapshot);
  document.getElementById("clearHistory").addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });
  document.getElementById("cmClose").addEventListener("click", () => {
    document.getElementById("cmModal").hidden = true;
  });
  document.getElementById("cmModal").addEventListener("click", (e) => {
    if (e.target.id === "cmModal") e.target.hidden = true;
  });
}

function renderDiseaseStrip() {
  const strip = document.getElementById("diseaseStrip");
  strip.innerHTML = "";
  Object.entries(state.diseases).forEach(([key, info]) => {
    const rec = state.metrics?.diseases?.[key];
    const shortName = info.display_name.replace("Chronic ", "");
    const meta = rec ? `${rec.selected_metrics.test_roc_auc.toFixed(2)}` : "";
    strip.append(
      el(
        "button",
        {
          type: "button",
          class: `disease-tab${key === state.selected ? " active" : ""}`,
          "data-disease": key,
          onclick: () => selectDisease(key),
        },
        [
          el("span", { class: "dt-name", text: shortName }),
          el("span", { class: "dt-meta", text: meta }),
        ]
      )
    );
  });
}

async function selectDisease(key) {
  state.selected = key;
  document.querySelectorAll(".disease-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.disease === key);
  });
  const info = state.diseases[key];
  document.getElementById("formTitle").textContent = info.display_name;
  document.getElementById("formSubtitle").textContent = info.dataset_source;
  document.getElementById("formError").hidden = true;

  if (!state.values[key]) {
    const defaults = {};
    Object.entries(info.fields).forEach(([k, s]) => (defaults[k] = s.default));
    state.values[key] = defaults;
  }

  renderFields();
  showSnapshot();

  if (!state.samplesCache[key]) {
    try {
      const res = await fetch(`/samples/${key}`);
      if (res.ok) state.samplesCache[key] = await res.json();
    } catch (_) {}
  }
  const sampleInfo = state.samplesCache[key];
  if (sampleInfo?.drivers) renderDrivers(sampleInfo.drivers, false);
}

function buildFieldControl(colName, spec) {
  const curVal = state.values[state.selected][colName];
  const displayLabel = CLEAN_LABELS[colName] || spec.label;
  const wrapper = el("div", { class: "field-item" });

  if (spec.type === "category") {
    wrapper.append(el("label", { class: "field-label", text: displayLabel }));
    if (spec.options.length <= 4) {
      const seg = el("div", { class: "seg-group" });
      spec.options.forEach((opt) => {
        const b = el("button", {
          type: "button",
          class: `seg-btn${curVal === opt ? " active" : ""}`,
          text: opt,
          onclick: () => {
            state.values[state.selected][colName] = opt;
            seg.querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
          },
        });
        seg.append(b);
      });
      wrapper.append(seg);
    } else {
      const sel = el("select", { class: "field-select" });
      spec.options.forEach((opt) => {
        const o = el("option", { value: opt, text: opt });
        if (curVal === opt) o.selected = true;
        sel.append(o);
      });
      sel.addEventListener("change", () => (state.values[state.selected][colName] = sel.value));
      wrapper.append(sel);
    }
    return wrapper;
  }

  if (spec.type === "int" && Number(spec.min) === 0 && Number(spec.max) === 1) {
    wrapper.append(el("label", { class: "field-label", text: displayLabel }));
    const labels = BINARY_LABELS[colName] || { 0: "No", 1: "Yes" };
    const seg = el("div", { class: "seg-group" });
    [0, 1].forEach((val) => {
      const b = el("button", {
        type: "button",
        class: `seg-btn${Number(curVal) === val ? " active" : ""}`,
        text: labels[val],
        onclick: () => {
          state.values[state.selected][colName] = val;
          seg.querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        },
      });
      seg.append(b);
    });
    wrapper.append(seg);
    return wrapper;
  }

  const step = getStep(spec);
  const numInput = el("input", {
    type: "number",
    class: "field-num",
    min: spec.min,
    max: spec.max,
    step: step,
    value: formatNum(curVal, spec),
  });
  const slider = el("input", {
    type: "range",
    class: "field-slider",
    min: spec.min,
    max: spec.max,
    step: step,
    value: curVal,
  });
  updateSliderFill(slider);

  const commit = (raw) => {
    const parsed = spec.type === "int" ? Math.round(Number(raw)) : Number(raw);
    if (!Number.isNaN(parsed)) state.values[state.selected][colName] = parsed;
  };

  slider.addEventListener("input", () => {
    numInput.value = formatNum(slider.value, spec);
    updateSliderFill(slider);
    commit(slider.value);
  });
  numInput.addEventListener("input", () => {
    const v = Number(numInput.value);
    if (!Number.isNaN(v)) {
      slider.value = Math.min(Math.max(v, Number(spec.min)), Number(spec.max));
      updateSliderFill(slider);
      commit(v);
    }
  });

  wrapper.append(
    el("div", { class: "field-top" }, [
      el("label", { class: "field-label", text: displayLabel }),
      numInput,
    ]),
    slider
  );
  return wrapper;
}

function renderFields() {
  const container = document.getElementById("fieldsContainer");
  container.innerHTML = "";
  const items = Object.entries(state.diseases[state.selected].fields);

  if (state.selected === "breast_cancer") {
    const groups = [
      ["Mean cell features (10)", items.slice(0, 10), true],
      ["Standard error features (10)", items.slice(10, 20), false],
      ["Worst / largest features (10)", items.slice(20), false],
    ];
    groups.forEach(([title, groupItems, open]) => {
      const det = el("details", { class: "bc-group" });
      if (open) det.open = true;
      det.append(el("summary", { text: title }));
      const grid = el("div", { class: "fields-grid" });
      groupItems.forEach(([k, s]) => grid.append(buildFieldControl(k, s)));
      det.append(grid);
      container.append(det);
    });
    return;
  }

  const grid = el("div", { class: "fields-grid" });
  items.forEach(([k, s]) => grid.append(buildFieldControl(k, s)));
  container.append(grid);
}

async function applyProfile(type) {
  if (!state.samplesCache[state.selected]) {
    const res = await fetch(`/samples/${state.selected}`);
    if (res.ok) state.samplesCache[state.selected] = await res.json();
  }
  const prof = state.samplesCache[state.selected]?.profiles?.[type];
  if (prof) {
    state.values[state.selected] = { ...prof };
    renderFields();
  }
}

function showSnapshot() {
  document.getElementById("idleSnapshot").hidden = false;
  document.getElementById("liveResult").hidden = true;
  const rec = state.metrics?.diseases?.[state.selected];
  if (rec) {
    const m = rec.selected_metrics;
    document.getElementById("snapModelName").textContent = rec.best_model;
    document.getElementById("snapCv").textContent = m.cv_recall_mean.toFixed(3);
    document.getElementById("snapRec").textContent = m.test_recall.toFixed(3);
    document.getElementById("snapAuc").textContent = m.test_roc_auc.toFixed(3);
    document.getElementById("snapFn").textContent = `${m.false_negatives}/${rec.test_positive_count}`;
  }
  document.getElementById("snapNote").textContent = MODEL_NOTES[state.selected] || "";
  const globalDrivers = state.samplesCache[state.selected]?.drivers;
  if (globalDrivers) renderDrivers(globalDrivers, false);
}

async function onSubmitPredict(e) {
  e.preventDefault();
  const btn = document.getElementById("predictBtn");
  const errEl = document.getElementById("formError");
  errEl.hidden = true;
  btn.disabled = true;
  btn.querySelector(".btn-label").textContent = "Calculating…";

  try {
    const res = await fetch(`/predict/${state.selected}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.values[state.selected]),
    });
    const body = await res.json();
    if (!res.ok) {
      const detail = body?.detail?.details?.map((d) => `${d.field}: ${d.message}`).join(" · ") || body?.detail?.error || JSON.stringify(body);
      errEl.hidden = false;
      errEl.textContent = detail;
      return;
    }
    showResult(body);
  } catch (err) {
    errEl.hidden = false;
    errEl.textContent = "Network error while calling FastAPI.";
  } finally {
    btn.disabled = false;
    btn.querySelector(".btn-label").textContent = "Run prediction";
  }
}

function showResult(res) {
  document.getElementById("idleSnapshot").hidden = true;
  document.getElementById("liveResult").hidden = false;

  const risk = res.risk_level;
  const colorMap = { low: "#047857", medium: "#b45309", high: "#be123c" };
  const color = colorMap[risk] || "#0f766e";

  const badge = document.getElementById("resBadge");
  badge.className = `risk-tag ${risk}`;
  badge.textContent = `${risk.toUpperCase()} RISK`;

  document.getElementById("resLabel").textContent = res.label;
  document.getElementById("resMsg").textContent = res.risk_message;
  document.getElementById("resCaveat").textContent = MODEL_NOTES[res.disease] || res.disclaimer;

  const arc = document.getElementById("gaugeArc");
  const total = 289;
  const offset = total * (1 - Math.min(Math.max(res.probability, 0), 1));
  arc.setAttribute("stroke", color);
  requestAnimationFrame(() => arc.setAttribute("stroke-dashoffset", offset.toFixed(2)));

  const text = document.getElementById("gaugeText");
  text.textContent = `${res.probability_percent.toFixed(1)}%`;
  text.style.fill = color;

  if (res.drivers?.items?.length) renderDrivers(res.drivers, true);

  const now = new Date();
  state.history.unshift({
    time: now.toTimeString().slice(0, 8),
    name: res.display_name,
    pct: `${res.probability_percent.toFixed(1)}%`,
    risk,
  });
  state.history = state.history.slice(0, 6);
  renderHistory();
}

function renderDrivers(drivers, isPatient) {
  document.getElementById("explainTitle").textContent = isPatient ? "Key factors behind this result" : "Top model features";
  document.getElementById("explainCaption").textContent = drivers.caption || "";
  const list = document.getElementById("driverList");
  list.innerHTML = "";
  const items = drivers.items || [];
  if (!items.length) return;
  const maxAbs = Math.max(...items.map((x) => Math.abs(x.value)), 0.0001);
  items.forEach((item, idx) => {
    const pct = Math.max((Math.abs(item.value) / maxAbs) * 100, 4);
    let fillCls = idx === 0 ? "driver-fill top" : "driver-fill";
    if (drivers.mode === "signed") fillCls = item.value >= 0 ? "driver-fill pos" : "driver-fill neg";
    const valStr = drivers.mode === "signed" ? `${item.value >= 0 ? "+" : ""}${item.value.toFixed(3)}` : item.value.toFixed(3);
    list.append(
      el("div", { class: "driver-row" }, [
        el("div", { class: "driver-meta" }, [
          el("span", { class: "driver-name", text: CLEAN_LABELS[item.feature] || item.feature }),
          el("span", { class: "driver-val", text: valStr }),
        ]),
        el("div", { class: "driver-track" }, [
          el("div", { class: fillCls, style: `width:${pct.toFixed(1)}%` }),
        ]),
      ])
    );
  });
}

function renderHistory() {
  const card = document.getElementById("historyCard");
  const list = document.getElementById("historyList");
  card.hidden = state.history.length === 0;
  list.innerHTML = "";
  state.history.forEach((h) => {
    list.append(
      el("div", { class: "history-row" }, [
        el("span", { class: "h-time", text: h.time }),
        el("span", { class: "h-name", text: h.name }),
        el("span", { class: "h-pct", text: h.pct }),
        el("span", { class: `risk-tag ${h.risk}`, text: h.risk.toUpperCase(), style: "padding:2px 6px;font-size:10px;" }),
      ])
    );
  });
}

function renderMetricsView() {
  const m = state.metrics;
  document.getElementById("metricsMeta").textContent =
    `Real metrics from models/metrics.json · ${m.cv_folds}-fold CV recall · 80/20 stratified split (seed=${m.split.random_state}) · Updated ${(m.generated_at || "").slice(0, 10)}`;

  renderComparisonSvg(m.diseases);

  const grid = document.getElementById("metricsGrid");
  const tbody = document.querySelector("#summaryTable tbody");
  grid.innerHTML = "";
  tbody.innerHTML = "";

  Object.entries(m.diseases).forEach(([key, rec]) => {
    const s = rec.selected_metrics;
    grid.append(
      el("div", { class: "sheet metric-card" }, [
        el("div", { class: "mc-head" }, [
          el("div", { class: "mc-title", text: rec.display_name }),
          el("span", { class: "mc-model", text: rec.best_model }),
        ]),
        el("div", { class: "mc-stats" }, [
          el("div", { class: "mc-stat" }, [el("span", { text: "Recall" }), el("strong", { text: s.test_recall.toFixed(3) })]),
          el("div", { class: "mc-stat" }, [el("span", { text: "Prec" }), el("strong", { text: s.test_precision.toFixed(3) })]),
          el("div", { class: "mc-stat" }, [el("span", { text: "F1" }), el("strong", { text: s.test_f1.toFixed(3) })]),
          el("div", { class: "mc-stat" }, [el("span", { text: "AUC" }), el("strong", { text: s.test_roc_auc.toFixed(3) })]),
        ]),
        el("p", { class: "mc-note", text: MODEL_NOTES[key] || "" }),
        el("div", { class: "mc-foot" }, [
          el("span", { text: `CV ${s.cv_recall_mean.toFixed(3)} · FN ${s.false_negatives}/${rec.test_positive_count}` }),
          el("button", { class: "link-btn", type: "button", text: "Details →", onclick: () => openCmModal(key, rec) }),
        ]),
      ])
    );

    tbody.append(
      el("tr", {}, [
        el("td", { text: rec.display_name }),
        el("td", { text: rec.best_model }),
        el("td", { text: String(rec.rows) }),
        el("td", { text: `${(rec.positive_rate * 100).toFixed(1)}%` }),
        el("td", { text: s.cv_recall_mean.toFixed(4) }),
        el("td", { text: s.test_recall.toFixed(4) }),
        el("td", { text: s.test_precision.toFixed(4) }),
        el("td", { text: s.test_f1.toFixed(4) }),
        el("td", { text: s.test_roc_auc.toFixed(4) }),
        el("td", { text: `${s.false_negatives}/${rec.test_positive_count}` }),
      ])
    );
  });
}

function renderComparisonSvg(diseases) {
  const entries = Object.values(diseases);
  const w = 960, h = 240, padL = 44, padR = 20, padT = 16, padB = 42;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const groupW = plotW / entries.length;
  const barW = 20, gap = 6;
  const colors = ["#0F172A", "#0F766E", "#94A3B8"];

  let gridLines = "";
  [0, 0.25, 0.5, 0.75, 1].forEach((tick) => {
    const y = padT + plotH * (1 - tick);
    gridLines += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#EEF1F5" stroke-width="1" />`;
    gridLines += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-family="Inter, sans-serif" font-size="10" fill="#6B7280">${tick.toFixed(2)}</text>`;
  });

  let bars = "";
  entries.forEach((rec, i) => {
    const s = rec.selected_metrics;
    const vals = [s.cv_recall_mean, s.test_recall, s.test_roc_auc];
    const startX = padL + i * groupW + (groupW - (3 * barW + 2 * gap)) / 2;
    vals.forEach((v, j) => {
      const bh = v * plotH;
      const x = startX + j * (barW + gap);
      const y = padT + plotH - bh;
      bars += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW}" height="${bh.toFixed(1)}" rx="3" fill="${colors[j]}"><title>${rec.display_name}: ${v.toFixed(4)}</title></rect>`;
    });
    const lx = padL + i * groupW + groupW / 2;
    const shortName = rec.display_name.replace("Chronic ", "").replace(" Disease", "").replace(" Risk", "");
    bars += `<text x="${lx.toFixed(1)}" y="${h - 16}" text-anchor="middle" font-family="Inter, sans-serif" font-size="12" font-weight="500" fill="#374151">${shortName}</text>`;
  });

  document.getElementById("comparisonChart").innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Grouped bar chart comparing CV recall, test recall, and ROC-AUC">${gridLines}${bars}</svg>`;
}

function openCmModal(key, rec) {
  const cm = rec.selected_metrics.confusion_matrix;
  document.getElementById("cmModalTitle").textContent = `${rec.display_name} — ${rec.best_model}`;
  const candRows = Object.entries(rec.all_candidates)
    .map(
      ([cname, info]) =>
        `<tr><td>${cname}</td><td>${info.cv_recall_mean.toFixed(4)}</td><td>${info.test_recall.toFixed(4)}</td><td>${info.test_precision.toFixed(4)}</td><td>${info.test_f1.toFixed(4)}</td><td>${info.test_roc_auc.toFixed(4)}</td><td>${info.false_negatives}</td></tr>`
    )
    .join("");

  document.getElementById("cmModalBody").innerHTML = `
    <p class="mini-sub">${MODEL_NOTES[key] || rec.dataset_source}</p>
    <div class="cm-grid">
      <div></div>
      <div class="cm-hdr">Pred: Healthy (0)</div>
      <div class="cm-hdr">Pred: Disease (1)</div>
      <div class="cm-hdr">Actual: Healthy (0)</div>
      <div class="cm-cell cm-ok"><strong>${cm[0][0]}</strong>True Neg</div>
      <div class="cm-cell cm-bad"><strong>${cm[0][1]}</strong>False Pos</div>
      <div class="cm-hdr">Actual: Disease (1)</div>
      <div class="cm-cell cm-bad"><strong>${cm[1][0]}</strong>Missed (FN)</div>
      <div class="cm-cell cm-ok"><strong>${cm[1][1]}</strong>True Pos</div>
    </div>
    <div class="mini-title" style="margin: 14px 0 8px;">All candidate models compared</div>
    <div class="table-scroll">
      <table class="data-table">
        <thead><tr><th>Candidate</th><th>CV Recall</th><th>Test Recall</th><th>Prec</th><th>F1</th><th>AUC</th><th>FN</th></tr></thead>
        <tbody>${candRows}</tbody>
      </table>
    </div>
  `;
  document.getElementById("cmModal").hidden = false;
}

init();
