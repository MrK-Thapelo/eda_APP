const DATA = window.LOAN_EDA_DATA;

const state = {
  population: "all",
  feature: null,
  x: null,
  y: null,
  plotMode: "auto",
  approvalRate: 80,
  strategy: "balanced",
  activePanel: "overview-panel",
};

const fmtInt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const fmtPct = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });
const fmtNum = new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 });

function $(id) {
  return document.getElementById(id);
}

function segment() {
  return DATA.segments[state.population] || DATA.segments.all;
}

function featureMeta(name) {
  return segment().features[name];
}

function compactName(name) {
  return name.replaceAll("_", " ");
}

function niceValue(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "";
  if (typeof value === "number") return Math.abs(value) >= 1000 ? fmtInt.format(value) : fmtNum.format(value);
  return String(value);
}

function clear(node) {
  node.innerHTML = "";
}

function svgEl(name, attrs = {}) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", name);
  Object.entries(attrs).forEach(([key, value]) => el.setAttribute(key, value));
  return el;
}

function setOptions(select, values, selected) {
  select.innerHTML = values
    .map((value) => `<option value="${value}">${compactName(value)}</option>`)
    .join("");
  select.value = selected;
}

function filteredSample() {
  if (state.population === "all") return DATA.sampleRows;
  return DATA.sampleRows.filter((row) => row.set === state.population);
}

function renderKpis() {
  const seg = segment();
  const topIv = seg.ivLeaderboard[0];
  const items = [
    ["Rows", fmtInt.format(seg.rows)],
    ["Default rate", fmtPct.format(seg.defaultRate)],
    ["Defaults", fmtInt.format(seg.defaults)],
    ["Top IV feature", topIv ? `${compactName(topIv.feature)} (${fmtNum.format(topIv.iv)})` : "n/a"],
  ];
  $("kpi-strip").innerHTML = items
    .map(
      ([label, value]) => `
        <div class="kpi">
          <div class="label">${label}</div>
          <div class="value">${value}</div>
        </div>`
    )
    .join("");
}

function renderBars(containerId, rows, valueKey, maxRows = 14, color = "var(--teal)", formatter = fmtNum.format) {
  const node = $(containerId);
  const shown = rows.slice(0, maxRows);
  const max = Math.max(...shown.map((r) => Math.abs(r[valueKey] || 0)), 0.0001);
  node.innerHTML = shown
    .map((row) => {
      const value = row[valueKey] || 0;
      const width = Math.max(1, (Math.abs(value) / max) * 100);
      return `
        <div class="bar-row" title="${compactName(row.feature || row.bin)}">
          <div class="bar-label">${compactName(row.feature || row.bin)}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${width}%;background:${color}"></div></div>
          <div class="bar-value">${formatter(value)}</div>
        </div>`;
    })
    .join("");
}

function renderOverview() {
  renderBars("iv-bars", segment().ivLeaderboard, "iv", 16, "var(--teal)", (v) => fmtNum.format(v));
  renderCorrelation();
}

function colorScale(value, min, max) {
  if (!Number.isFinite(value)) return "#d8dde3";
  const t = max === min ? 0.5 : Math.max(0, Math.min(1, (value - min) / (max - min)));
  const low = [50, 100, 168];
  const mid = [244, 246, 247];
  const high = [194, 65, 55];
  const a = t < 0.5 ? low : mid;
  const b = t < 0.5 ? mid : high;
  const local = t < 0.5 ? t * 2 : (t - 0.5) * 2;
  const rgb = a.map((start, idx) => Math.round(start + (b[idx] - start) * local));
  return `rgb(${rgb.join(",")})`;
}

function renderCorrelation() {
  const corr = segment().correlation;
  const cols = corr.columns;
  const values = corr.matrix.flat();
  const node = $("correlation-heatmap");
  const grid = document.createElement("div");
  grid.className = "heatmap-grid";
  grid.style.gridTemplateColumns = `86px repeat(${cols.length}, 42px)`;
  grid.appendChild(document.createElement("div"));
  cols.forEach((col) => {
    const label = document.createElement("div");
    label.className = "heat-label";
    label.title = compactName(col);
    label.textContent = compactName(col).slice(0, 10);
    grid.appendChild(label);
  });
  cols.forEach((rowName, i) => {
    const rowLabel = document.createElement("div");
    rowLabel.className = "heat-label";
    rowLabel.title = compactName(rowName);
    rowLabel.textContent = compactName(rowName).slice(0, 14);
    grid.appendChild(rowLabel);
    cols.forEach((_, j) => {
      const val = corr.matrix[i][j];
      const cell = document.createElement("div");
      cell.className = "heat-cell";
      cell.style.background = colorScale(val, -1, 1);
      cell.style.color = Math.abs(val) > 0.55 ? "#fff" : "#1f2933";
      cell.title = `${compactName(rowName)} / ${compactName(cols[j])}: ${fmtNum.format(val)}`;
      cell.textContent = Math.abs(val) >= 0.995 ? "1" : fmtNum.format(val);
      grid.appendChild(cell);
    });
  });
  clear(node);
  node.appendChild(grid);
}

function drawStackedDistribution(containerId, rows) {
  const node = $(containerId);
  clear(node);
  if (!rows.length) {
    node.innerHTML = '<div class="empty">No distribution available.</div>';
    return;
  }
  const width = node.clientWidth || 640;
  const height = Math.max(320, rows.length * 24 + 48);
  const margin = { top: 10, right: 28, bottom: 30, left: 170 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;
  const rowH = innerH / rows.length;
  const maxTotal = Math.max(...rows.map((r) => r.total), 1);
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });

  rows.forEach((row, i) => {
    const y = margin.top + i * rowH + rowH * 0.22;
    const goodW = (row.good / maxTotal) * innerW;
    const badW = (row.bad / maxTotal) * innerW;
    svg.appendChild(svgEl("text", { x: 4, y: y + rowH * 0.45, class: "tick-label" })).textContent =
      row.bin.length > 24 ? `${row.bin.slice(0, 23)}...` : row.bin;
    svg.appendChild(svgEl("rect", { x: margin.left, y, width: goodW, height: rowH * 0.56, fill: "#147d7e", rx: 3 }));
    svg.appendChild(
      svgEl("rect", { x: margin.left + goodW, y, width: badW, height: rowH * 0.56, fill: "#c24137", rx: 3 })
    );
    svg.appendChild(svgEl("text", { x: margin.left + goodW + badW + 6, y: y + rowH * 0.45, class: "tick-label" }))
      .textContent = fmtInt.format(row.total);
  });
  const legend = svgEl("g", { transform: `translate(${margin.left},${height - 18})` });
  legend.appendChild(svgEl("rect", { x: 0, y: -10, width: 10, height: 10, fill: "#147d7e" }));
  legend.appendChild(svgEl("text", { x: 16, y: 0, class: "tick-label" })).textContent = "Non-default";
  legend.appendChild(svgEl("rect", { x: 108, y: -10, width: 10, height: 10, fill: "#c24137" }));
  legend.appendChild(svgEl("text", { x: 124, y: 0, class: "tick-label" })).textContent = "Default";
  svg.appendChild(legend);
  node.appendChild(svg);
}

function drawRateBars(containerId, rows, valueKey, color) {
  const node = $(containerId);
  clear(node);
  const width = node.clientWidth || 640;
  const height = Math.max(300, rows.length * 24 + 38);
  const margin = { top: 10, right: 50, bottom: 20, left: 170 };
  const innerW = width - margin.left - margin.right;
  const rowH = (height - margin.top - margin.bottom) / rows.length;
  const values = rows.map((r) => r[valueKey] || 0);
  const min = Math.min(0, ...values);
  const max = Math.max(...values, valueKey === "woe" ? 0 : 0.01);
  const zeroX = margin.left + ((0 - min) / (max - min || 1)) * innerW;
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
  if (valueKey === "woe") svg.appendChild(svgEl("line", { x1: zeroX, y1: 4, x2: zeroX, y2: height - 24, stroke: "#aeb7c2" }));
  rows.forEach((row, i) => {
    const y = margin.top + i * rowH + rowH * 0.22;
    const value = row[valueKey] || 0;
    const x = margin.left + ((Math.min(value, 0) - min) / (max - min || 1)) * innerW;
    const w = Math.abs(value / (max - min || 1)) * innerW;
    svg.appendChild(svgEl("text", { x: 4, y: y + rowH * 0.45, class: "tick-label" })).textContent =
      row.bin.length > 24 ? `${row.bin.slice(0, 23)}...` : row.bin;
    svg.appendChild(svgEl("rect", { x, y, width: Math.max(1, w), height: rowH * 0.56, fill: color(value), rx: 3 }));
    svg.appendChild(svgEl("text", { x: margin.left + innerW + 8, y: y + rowH * 0.45, class: "tick-label" })).textContent =
      valueKey === "defaultRate" ? fmtPct.format(value) : fmtNum.format(value);
  });
  node.appendChild(svg);
}

function renderUnivariate() {
  const meta = featureMeta(state.feature);
  $("distribution-title").textContent = `${compactName(state.feature)} distribution`;
  $("feature-role").textContent = meta.role;
  $("iv-pill").textContent = `IV ${fmtNum.format(meta.iv || 0)}`;
  drawStackedDistribution("univariate-chart", meta.distribution);
  drawRateBars("target-chart", meta.distribution, "defaultRate", () => "var(--amber)");
  drawRateBars("woe-chart", meta.woe, "woe", (v) => (v >= 0 ? "var(--green)" : "var(--red)"));
  renderTable("woe-table", meta.woe, [
    ["bin", "Bin"],
    ["total", "Rows", fmtInt.format, "num"],
    ["bad", "Defaults", fmtInt.format, "num"],
    ["defaultRate", "Default rate", fmtPct.format, "num"],
    ["woe", "WoE", fmtNum.format, "num"],
    ["iv", "IV", fmtNum.format, "num"],
  ]);
}

function numericExtent(rows, key) {
  const vals = rows.map((r) => Number(r[key])).filter(Number.isFinite);
  return [Math.min(...vals), Math.max(...vals)];
}

function drawScatter(rows, x, y) {
  const node = $("bivariate-chart");
  clear(node);
  const data = rows
    .filter((r) => Number.isFinite(Number(r[x])) && Number.isFinite(Number(r[y])))
    .slice(0, 5000);
  if (!data.length) {
    node.innerHTML = '<div class="empty">No numeric sample available for this pair.</div>';
    return;
  }
  const width = node.clientWidth || 980;
  const height = 520;
  const margin = { top: 18, right: 26, bottom: 54, left: 74 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;
  const [xMin, xMax] = numericExtent(data, x);
  const [yMin, yMax] = numericExtent(data, y);
  const sx = (v) => margin.left + ((v - xMin) / (xMax - xMin || 1)) * innerW;
  const sy = (v) => margin.top + innerH - ((v - yMin) / (yMax - yMin || 1)) * innerH;
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
  for (let i = 0; i <= 4; i++) {
    const xPos = margin.left + (innerW * i) / 4;
    const yPos = margin.top + (innerH * i) / 4;
    svg.appendChild(svgEl("line", { x1: xPos, y1: margin.top, x2: xPos, y2: margin.top + innerH, class: "grid-line" }));
    svg.appendChild(svgEl("line", { x1: margin.left, y1: yPos, x2: margin.left + innerW, y2: yPos, class: "grid-line" }));
  }
  data.forEach((row) => {
    svg.appendChild(
      svgEl("circle", {
        cx: sx(Number(row[x])),
        cy: sy(Number(row[y])),
        r: row.default_flag ? 2.7 : 2.2,
        fill: row.default_flag ? "#c24137" : "#147d7e",
        opacity: row.default_flag ? 0.55 : 0.22,
      })
    );
  });
  svg.appendChild(svgEl("text", { x: margin.left + innerW / 2, y: height - 12, "text-anchor": "middle", class: "tick-label" }))
    .textContent = compactName(x);
  svg.appendChild(
    svgEl("text", {
      x: 16,
      y: margin.top + innerH / 2,
      transform: `rotate(-90 16 ${margin.top + innerH / 2})`,
      "text-anchor": "middle",
      class: "tick-label",
    })
  ).textContent = compactName(y);
  svg.appendChild(svgEl("text", { x: margin.left, y: height - 34, class: "tick-label" })).textContent = niceValue(xMin);
  svg.appendChild(svgEl("text", { x: margin.left + innerW - 52, y: height - 34, class: "tick-label" })).textContent = niceValue(xMax);
  svg.appendChild(svgEl("text", { x: 24, y: margin.top + innerH, class: "tick-label" })).textContent = niceValue(yMin);
  svg.appendChild(svgEl("text", { x: 24, y: margin.top + 8, class: "tick-label" })).textContent = niceValue(yMax);
  node.appendChild(svg);
}

function binValues(rows, key, role) {
  const values = rows.map((r) => r[key]).filter((v) => v !== null && v !== undefined && v !== "");
  if (role === "numeric") {
    const nums = values.map(Number).filter(Number.isFinite).sort((a, b) => a - b);
    const cuts = [];
    for (let i = 0; i <= 8; i++) cuts.push(nums[Math.floor(((nums.length - 1) * i) / 8)]);
    const unique = [...new Set(cuts)].filter(Number.isFinite);
    return {
      labels: unique.slice(0, -1).map((v, i) => `${niceValue(v)} to ${niceValue(unique[i + 1])}`),
      get: (v) => {
        const n = Number(v);
        if (!Number.isFinite(n)) return "Missing";
        for (let i = 0; i < unique.length - 1; i++) {
          if (n <= unique[i + 1]) return `${niceValue(unique[i])} to ${niceValue(unique[i + 1])}`;
        }
        return `${niceValue(unique[unique.length - 2])} to ${niceValue(unique[unique.length - 1])}`;
      },
    };
  }
  const counts = new Map();
  values.forEach((v) => counts.set(String(v), (counts.get(String(v)) || 0) + 1));
  const labels = [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 10)
    .map(([label]) => label);
  return { labels: labels.concat(["Other"]), get: (v) => (labels.includes(String(v)) ? String(v) : "Other") };
}

function drawBivariateHeatmap(rows, x, y) {
  const node = $("bivariate-chart");
  clear(node);
  const xRole = DATA.roles[x];
  const yRole = DATA.roles[y];
  const xb = binValues(rows, x, xRole);
  const yb = binValues(rows, y, yRole);
  const cells = new Map();
  rows.forEach((row) => {
    const xLabel = xb.get(row[x]);
    const yLabel = yb.get(row[y]);
    const key = `${xLabel}|||${yLabel}`;
    const current = cells.get(key) || { total: 0, bad: 0 };
    current.total += 1;
    current.bad += Number(row.default_flag) || 0;
    cells.set(key, current);
  });
  const rates = [...cells.values()].filter((c) => c.total >= 8).map((c) => c.bad / c.total);
  const min = Math.min(...rates, 0);
  const max = Math.max(...rates, segment().defaultRate || 0.01);
  const grid = document.createElement("div");
  grid.className = "heatmap-grid bivariate-heatmap";
  grid.style.gridTemplateColumns = `150px repeat(${xb.labels.length}, minmax(78px, 1fr))`;
  grid.appendChild(document.createElement("div"));
  xb.labels.forEach((label) => {
    const el = document.createElement("div");
    el.className = "heat-label heat-col-label";
    el.title = label;
    el.textContent = label;
    grid.appendChild(el);
  });
  yb.labels.forEach((yl) => {
    const label = document.createElement("div");
    label.className = "heat-label heat-row-label";
    label.title = yl;
    label.textContent = yl;
    grid.appendChild(label);
    xb.labels.forEach((xl) => {
      const cellData = cells.get(`${xl}|||${yl}`) || { total: 0, bad: 0 };
      const rate = cellData.total ? cellData.bad / cellData.total : null;
      const cell = document.createElement("div");
      cell.className = "heat-cell";
      cell.style.minHeight = "48px";
      cell.style.background = rate === null ? "#d8dde3" : colorScale(rate, min, max);
      cell.style.color = rate !== null && rate > (min + max) / 2 ? "#fff" : "#1f2933";
      cell.title = `${xl} / ${yl}: ${cellData.total} rows, ${rate === null ? "n/a" : fmtPct.format(rate)} default rate`;
      cell.textContent = cellData.total ? fmtPct.format(rate) : "";
      grid.appendChild(cell);
    });
  });
  node.appendChild(grid);
}

function renderBivariate() {
  const rows = filteredSample();
  const xRole = DATA.roles[state.x];
  const yRole = DATA.roles[state.y];
  const mode = state.plotMode === "auto" ? (xRole === "numeric" && yRole === "numeric" ? "scatter" : "heatmap") : state.plotMode;
  $("bivariate-title").textContent = `${compactName(state.x)} by ${compactName(state.y)}`;
  $("sample-note").textContent = `${fmtInt.format(rows.length)} sampled rows`;
  if (mode === "scatter" && xRole === "numeric" && yRole === "numeric") {
    drawScatter(rows, state.x, state.y);
  } else {
    drawBivariateHeatmap(rows, state.x, state.y);
  }
}

function renderTable(tableId, rows, columns) {
  const table = $(tableId);
  const header = `<thead><tr>${columns.map(([, label, , cls]) => `<th class="${cls || ""}">${label}</th>`).join("")}</tr></thead>`;
  const body = rows
    .map(
      (row) =>
        `<tr>${columns
          .map(([key, , formatter, cls]) => `<td class="${cls || ""}">${formatter ? formatter(row[key]) : niceValue(row[key])}</td>`)
          .join("")}</tr>`
    )
    .join("");
  table.innerHTML = `${header}<tbody>${body}</tbody>`;
}

function renderQuality() {
  const rows = segment().qualityRows;
  const missingRows = [...rows].sort((a, b) => b.missingPct - a.missingPct);
  renderBars("missing-bars", missingRows, "missingPct", 14, "var(--amber)", (v) => fmtPct.format(v));
  const flags = [];
  rows.forEach((row) => {
    if (row.missingPct >= 0.25) flags.push([row.feature, `${fmtPct.format(row.missingPct)} missing; consider explicit missing binning.`]);
    if (row.unique >= 100 && row.role === "categorical") flags.push([row.feature, `${fmtInt.format(row.unique)} unique values; group rare levels before logistic modeling.`]);
    if ((row.outlierPct || 0) >= 0.05) flags.push([row.feature, `${fmtPct.format(row.outlierPct)} IQR outliers; winsorisation or capped bins may help.`]);
  });
  const highIv = segment().ivLeaderboard.filter((row) => row.iv >= 0.5).slice(0, 3);
  highIv.forEach((row) => flags.push([row.feature, `IV ${fmtNum.format(row.iv)} is very strong; check stability and leakage risk.`]));
  $("quality-flags").innerHTML = flags
    .slice(0, 9)
    .map(([name, text]) => `<div class="flag"><strong>${compactName(name)}</strong><span>${text}</span></div>`)
    .join("");
  renderTable("quality-table", rows, [
    ["feature", "Feature"],
    ["role", "Role"],
    ["missingPct", "Missing", fmtPct.format, "num"],
    ["unique", "Unique", fmtInt.format, "num"],
    ["mean", "Mean", niceValue, "num"],
    ["median", "Median", niceValue, "num"],
    ["outlierPct", "Outliers", (v) => (v === undefined ? "" : fmtPct.format(v)), "num"],
  ]);
}

function renderModel() {
  if (!window.LOAN_MODEL_DATA) return;
  const model = window.LOAN_MODEL_DATA;
  const best = model.best;
  const baseline = [...model.summary].reverse().find((row) => row.model === "baseline") || model.summary[model.summary.length - 1];
  const liftVsScriptBaseline = best.testAuc - baseline.test_auc;
  const liftVsOldBaseline = best.testAuc - 0.68;
  const gapToCeiling = 0.82 - best.testAuc;
  const kpis = [
    ["Test AUC", fmtNum.format(best.testAuc)],
    ["Test KS", fmtNum.format(best.testKs)],
    ["Lift vs old 0.68", `+${fmtNum.format(liftVsOldBaseline)}`],
    ["Gap to 0.82", fmtNum.format(gapToCeiling)],
  ];
  $("model-kpis").innerHTML = kpis
    .map(
      ([label, value]) => `
        <div class="kpi">
          <div class="label">${label}</div>
          <div class="value">${value}</div>
        </div>`
    )
    .join("");
  renderTable("model-comparison-table", model.summary, [
    ["model", "Model"],
    ["l2", "L2", fmtNum.format, "num"],
    ["n_features", "Features", fmtInt.format, "num"],
    ["test_auc", "Test AUC", fmtNum.format, "num"],
    ["test_ks", "KS", fmtNum.format, "num"],
    ["test_brier", "Brier", fmtNum.format, "num"],
  ]);
  renderBars(
    "coefficient-bars",
    model.coefficients.filter((row) => row.feature !== "intercept").slice(0, 18),
    "abs_coefficient",
    18,
    "var(--blue)",
    (v) => fmtNum.format(v)
  );
  drawDecileChart(model.deciles);
}

function nearestPolicy() {
  const policies = window.LOAN_MODEL_DATA?.policies || [];
  const target = state.approvalRate / 100;
  return policies.reduce((best, row) => {
    if (!best) return row;
    return Math.abs(row.approval_target - target) < Math.abs(best.approval_target - target) ? row : best;
  }, null);
}

function renderBusiness() {
  if (!window.LOAN_MODEL_DATA?.policies) return;
  const policy = nearestPolicy();
  if (!policy) return;
  $("approval-readout").textContent = `${Math.round(policy.approval_rate * 100)}%`;
  $("approval-slider").value = Math.round(policy.approval_target * 100);
  $("policy-cutoff").textContent = fmtNum.format(policy.threshold);
  $("policy-title").textContent =
    state.strategy === "conservative"
      ? "Conservative approval strategy"
      : state.strategy === "growth"
        ? "Growth-oriented approval strategy"
        : state.strategy === "custom"
          ? "Custom approval strategy"
          : "Balanced growth strategy";
  $("policy-narrative").textContent =
    `Approve ${fmtInt.format(policy.approved_count)} applicants at or below this risk cutoff. ` +
    `The approved book default rate is ${fmtPct.format(policy.approved_default_rate)}, while declines capture ` +
    `${fmtPct.format(policy.default_recall_declined)} of observed defaults and leave ` +
    `${fmtInt.format(policy.declined_goods)} good applicants unapproved.`;
  const kpis = [
    ["Approved volume", fmtInt.format(policy.approved_count)],
    ["Approved risk", fmtPct.format(policy.approved_default_rate)],
    ["Decline precision", fmtPct.format(policy.decline_precision)],
    ["Default recall", fmtPct.format(policy.default_recall_declined)],
    ["Missed good apps", fmtInt.format(policy.declined_goods)],
  ];
  $("policy-kpis").innerHTML = kpis
    .map(
      ([label, value]) => `
        <div class="kpi">
          <div class="label">${label}</div>
          <div class="value">${value}</div>
        </div>`
    )
    .join("");
  drawVolumeRiskChart(policy);
  drawPrecisionRecallChart(policy);
  const comparison = window.LOAN_MODEL_DATA.policies.filter((row) => Math.round(row.approval_target * 100) % 10 === 0);
  renderTable("policy-table", comparison, [
    ["approval_rate", "Approve", fmtPct.format, "num"],
    ["approved_count", "Customers", fmtInt.format, "num"],
    ["approved_default_rate", "Book risk", fmtPct.format, "num"],
    ["decline_precision", "Decline precision", fmtPct.format, "num"],
    ["default_recall_declined", "Default recall", fmtPct.format, "num"],
    ["declined_goods", "Good declined", fmtInt.format, "num"],
  ]);
}

function drawLineChart(containerId, rows, series, currentPolicy) {
  const node = $(containerId);
  clear(node);
  const width = node.clientWidth || 640;
  const height = 320;
  const margin = { top: 20, right: 34, bottom: 44, left: 58 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;
  const xVals = rows.map((row) => row.approval_rate);
  const yVals = rows.flatMap((row) => series.map((s) => row[s.key])).filter(Number.isFinite);
  const xMin = Math.min(...xVals);
  const xMax = Math.max(...xVals);
  const yMin = Math.min(0, ...yVals);
  const yMax = Math.max(...yVals, 0.01);
  const sx = (v) => margin.left + ((v - xMin) / (xMax - xMin || 1)) * innerW;
  const sy = (v) => margin.top + innerH - ((v - yMin) / (yMax - yMin || 1)) * innerH;
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
  for (let i = 0; i <= 4; i++) {
    const y = margin.top + innerH - (innerH * i) / 4;
    svg.appendChild(svgEl("line", { x1: margin.left, y1: y, x2: margin.left + innerW, y2: y, class: "grid-line" }));
    svg.appendChild(svgEl("text", { x: 8, y: y + 4, class: "tick-label" })).textContent = fmtPct.format(yMin + ((yMax - yMin) * i) / 4);
  }
  [0.25, 0.5, 0.75, 1].forEach((xTick) => {
    const x = sx(xTick);
    svg.appendChild(svgEl("text", { x, y: height - 18, "text-anchor": "middle", class: "tick-label" })).textContent = fmtPct.format(xTick);
  });
  series.forEach((s) => {
    const path = rows
      .map((row, i) => `${i === 0 ? "M" : "L"} ${sx(row.approval_rate).toFixed(2)} ${sy(row[s.key]).toFixed(2)}`)
      .join(" ");
    svg.appendChild(svgEl("path", { d: path, fill: "none", stroke: s.color, "stroke-width": 3 }));
    rows.forEach((row) => {
      svg.appendChild(svgEl("circle", { cx: sx(row.approval_rate), cy: sy(row[s.key]), r: 3, fill: s.color, opacity: 0.85 }));
    });
  });
  if (currentPolicy) {
    const x = sx(currentPolicy.approval_rate);
    svg.appendChild(svgEl("line", { x1: x, y1: margin.top, x2: x, y2: margin.top + innerH, stroke: "#1f2933", "stroke-dasharray": "4 4" }));
  }
  const legend = svgEl("g", { transform: `translate(${margin.left},${margin.top - 4})` });
  series.forEach((s, i) => {
    const x = i * 170;
    legend.appendChild(svgEl("rect", { x, y: -10, width: 10, height: 10, fill: s.color }));
    legend.appendChild(svgEl("text", { x: x + 16, y: 0, class: "tick-label" })).textContent = s.label;
  });
  svg.appendChild(legend);
  svg.appendChild(svgEl("text", { x: margin.left + innerW / 2, y: height - 2, "text-anchor": "middle", class: "tick-label" }))
    .textContent = "Approval rate";
  node.appendChild(svg);
}

function drawVolumeRiskChart(currentPolicy) {
  drawLineChart(
    "volume-risk-chart",
    window.LOAN_MODEL_DATA.policies,
    [
      { key: "approved_default_rate", label: "Approved default rate", color: "#c24137" },
      { key: "declined_default_rate", label: "Declined default rate", color: "#147d7e" },
    ],
    currentPolicy
  );
}

function drawPrecisionRecallChart(currentPolicy) {
  drawLineChart(
    "precision-recall-chart",
    window.LOAN_MODEL_DATA.policies,
    [
      { key: "decline_precision", label: "Decline precision", color: "#3264a8" },
      { key: "default_recall_declined", label: "Default recall", color: "#c77b12" },
    ],
    currentPolicy
  );
}

function drawDecileChart(rows) {
  const node = $("decile-chart");
  clear(node);
  const width = node.clientWidth || 640;
  const height = 270;
  const margin = { top: 12, right: 18, bottom: 34, left: 54 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;
  const maxRate = Math.max(...rows.map((row) => row.default_rate), 0.01);
  const ordered = [...rows].sort((a, b) => a.decile - b.decile);
  const barW = innerW / ordered.length - 6;
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
  for (let i = 0; i <= 4; i++) {
    const y = margin.top + innerH - (innerH * i) / 4;
    svg.appendChild(svgEl("line", { x1: margin.left, y1: y, x2: margin.left + innerW, y2: y, class: "grid-line" }));
    svg.appendChild(svgEl("text", { x: 6, y: y + 4, class: "tick-label" })).textContent = fmtPct.format((maxRate * i) / 4);
  }
  ordered.forEach((row, i) => {
    const h = (row.default_rate / maxRate) * innerH;
    const x = margin.left + i * (innerW / ordered.length) + 3;
    const y = margin.top + innerH - h;
    svg.appendChild(svgEl("rect", { x, y, width: barW, height: h, fill: "#c77b12", rx: 3 }));
    svg.appendChild(svgEl("text", { x: x + barW / 2, y: height - 12, "text-anchor": "middle", class: "tick-label" })).textContent =
      String(Math.round(row.decile));
  });
  svg.appendChild(svgEl("text", { x: margin.left + innerW / 2, y: height - 2, "text-anchor": "middle", class: "tick-label" }))
    .textContent = "Score decile";
  node.appendChild(svg);
}

function renderPanel(panelId = state.activePanel) {
  if (panelId === "overview-panel") renderOverview();
  if (panelId === "univariate-panel") renderUnivariate();
  if (panelId === "bivariate-panel") renderBivariate();
  if (panelId === "model-panel") renderModel();
  if (panelId === "business-panel") renderBusiness();
  if (panelId === "quality-panel") renderQuality();
}

function renderAll() {
  renderKpis();
  renderPanel();
}

function initControls() {
  const features = DATA.featureOrder;
  state.feature = features.includes("interest_rate") ? "interest_rate" : features[0];
  state.x = features.includes("annual_income") ? "annual_income" : features[0];
  state.y = features.includes("interest_rate") ? "interest_rate" : features[1];
  setOptions($("feature-select"), features, state.feature);
  setOptions($("x-select"), features, state.x);
  setOptions($("y-select"), features, state.y);

  $("population-filter").addEventListener("change", (event) => {
    state.population = event.target.value;
    renderAll();
  });
  $("feature-select").addEventListener("change", (event) => {
    state.feature = event.target.value;
    renderUnivariate();
  });
  $("x-select").addEventListener("change", (event) => {
    state.x = event.target.value;
    renderBivariate();
  });
  $("y-select").addEventListener("change", (event) => {
    state.y = event.target.value;
    renderBivariate();
  });
  $("plot-mode").addEventListener("change", (event) => {
    state.plotMode = event.target.value;
    renderBivariate();
  });
  $("strategy-select").addEventListener("change", (event) => {
    state.strategy = event.target.value;
    const strategyRates = { conservative: 65, balanced: 80, growth: 90 };
    if (strategyRates[state.strategy]) {
      state.approvalRate = strategyRates[state.strategy];
    }
    renderBusiness();
  });
  $("approval-slider").addEventListener("input", (event) => {
    state.strategy = "custom";
    state.approvalRate = Number(event.target.value);
    $("strategy-select").value = "custom";
    renderBusiness();
  });
  document.querySelectorAll(".tab").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((tab) => tab.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((panel) => panel.classList.remove("active"));
      button.classList.add("active");
      $(button.dataset.panel).classList.add("active");
      state.activePanel = button.dataset.panel;
      renderPanel(state.activePanel);
    });
  });
}

window.addEventListener("resize", () => {
  renderPanel(state.activePanel);
});

initControls();
renderAll();
