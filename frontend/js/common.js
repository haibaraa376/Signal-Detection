export const $ = (id) => document.getElementById(id);

export function element(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

export function setMessage(node, message, tone = "") {
  node.textContent = message || "";
  node.hidden = !message;
  node.dataset.tone = tone;
}

export async function api(url, options = {}) {
  const response = await fetch("/api" + url, options);
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = body?.detail;
    const message = typeof detail === "string" ? detail : detail?.map((item) => item.msg).join("；");
    throw new Error(message || "请求失败（HTTP " + response.status + "）。");
  }
  return body;
}

export function post(url, payload) {
  return api(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
}

export function upload(files, purpose) {
  const form = new FormData();
  for (const file of files) form.append("files", file);
  return api("/uploads?purpose=" + purpose, {method: "POST", body: form});
}

export function selectOptions(select, options) {
  select.replaceChildren(...options.map((item) => {
    const [value, title] = Array.isArray(item) ? item : [item, item];
    return new Option(title, value);
  }));
}

export function textValue(value) {
  return value == null ? "—" : typeof value === "object" ? JSON.stringify(value) : String(value);
}

/** 将记录作为文本写入表格，兼容模型结果和上传内容。 */
export function table(node, headers, rows, emptyText = "暂无记录。") {
  const grid = document.createElement("table");
  const titles = grid.createTHead().insertRow();
  for (const title of headers) {
    const cell = element("th", title);
    cell.scope = "col";
    titles.append(cell);
  }
  const body = grid.createTBody();
  for (const row of rows) {
    const cells = body.insertRow();
    for (const value of row) cells.append(element("td", textValue(value)));
  }
  if (!rows.length) {
    const empty = element("td", emptyText, "empty");
    empty.colSpan = headers.length;
    body.insertRow().append(empty);
  }
  node.replaceChildren(grid);
}

export function jsonText(node, value) {
  node.textContent = value == null ? "暂无记录。" : JSON.stringify(value, null, 2);
}

export function timeText(timestamp) {
  return new Date(timestamp).toLocaleString("zh-CN", {hour12: false});
}

export function logsTable(node, logs) {
  table(node, ["时间", "模块", "级别", "记录", "耗时（ms）", "输入 / 输出 / 总 Token", "错误"],
    logs.map((log) => [
      timeText(log.timestamp), log.module, log.level, log.message, log.elapsed_ms,
      log.tokens ? ["input_tokens", "output_tokens", "total_tokens"].map((key) => log.tokens[key] ?? "—").join(" / ") : null,
      log.error,
    ]));
}

export function resultLink(id) {
  return "/api/results/" + encodeURIComponent(id);
}

/** 交互图表使用本地 Plotly.js，在结果页可见时渲染。 */
export function plot(node, traces, xTitle, yTitle) {
  node.hidden = false;
  if (!window.Plotly) {
    setMessage(node, "图表组件加载失败。", "error");
    return;
  }
  return window.Plotly.react(node, traces, {
    autosize: true, margin: {l: 67, r: 32, t: 15, b: 52},
    font: {size: 13, color: "#33485a"},
    colorway: ["#285d8a", "#378570"],
    xaxis: {title: {text: xTitle}, gridcolor: "#e7ebef"},
    yaxis: {title: {text: yTitle}, gridcolor: "#e7ebef"},
    legend: {orientation: "h", y: 1.13},
    hovermode: "closest",
  }, {responsive: true, displaylogo: false, scrollZoom: true, displayModeBar: false});
}

export function lineTrace(name, x, y) {
  return {type: "scatter", mode: "lines", name, x, y, line: {width: 1.3}};
}

/** 标签页兼容键盘左右键，切换后通知页面刷新可视化。 */
function wireTabs() {
  for (const list of document.querySelectorAll('[role="tablist"]')) {
    const tabs = [...list.querySelectorAll('[role="tab"]')];
    function activate(tab, announce = true) {
      for (const button of tabs) {
        const selected = button === tab;
        button.setAttribute("aria-selected", String(selected));
        button.tabIndex = selected ? 0 : -1;
        $(button.getAttribute("aria-controls")).hidden = !selected;
      }
      if (announce) {
        const id = tab.getAttribute("aria-controls");
        document.dispatchEvent(new CustomEvent("workbench:tab", {detail: id}));
      }
    }
    for (const tab of tabs) {
      tab.addEventListener("click", () => activate(tab));
      tab.addEventListener("keydown", (event) => {
        const offset = {ArrowLeft: -1, ArrowRight: 1}[event.key];
        if (!offset) return;
        event.preventDefault();
        const next = tabs[(tabs.indexOf(tab) + offset + tabs.length) % tabs.length];
        activate(next);
        next.focus();
      });
    }
    activate(tabs[0], false);
  }
}

function wireNavigation() {
  const buttons = [...document.querySelectorAll("[data-page]")];
  function show() {
    const page = location.hash === "#tools" ? "tools" : "analysis";
    for (const button of buttons) {
      const selected = button.dataset.page === page;
      $("page-" + button.dataset.page).hidden = !selected;
      if (selected) button.setAttribute("aria-current", "page");
      else button.removeAttribute("aria-current");
    }
    document.dispatchEvent(new CustomEvent("workbench:page", {detail: page}));
  }
  for (const button of buttons) {
    button.addEventListener("click", () => { location.hash = button.dataset.page; });
  }
  window.addEventListener("hashchange", show);
  show();
}

async function start() {
  wireTabs();
  wireNavigation();
  try {
    const [config, datasets, {initAnalysis}, {initTools}] = await Promise.all([
      api("/config"), api("/datasets"), import("./analysis.js"), import("./tools.js"),
    ]);
    await Promise.all([initAnalysis(config, datasets), initTools(config, datasets)]);
  } catch (error) {
    setMessage($("startup-error"), "初始化失败 · " + error.message, "error");
  }
}

start();

