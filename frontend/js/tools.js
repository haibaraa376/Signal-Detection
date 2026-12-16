import {
  $, api, element, jsonText, lineTrace, logsTable, plot, post, resultLink,
  selectOptions, setMessage, table, upload,
} from "./common.js";

const INPUT_LABELS = {
  modulation: "调制类型", sample_rate_hz: "采样率（Hz）", num_samples: "采样点数",
  snr_db: "SNR（dB）", signal_count: "信号数量", sample_count: "样本数量", seed: "随机种子",
  input_file: "输入文件", weights: "模型权重", confidence: "置信度阈值", iou: "IoU 阈值",
  device: "推理设备", iq_file: "IQ 文件", fft_size: "FFT 大小", analysis: "分析类型",
  model: "模型", capture_file: "报文文件", display_filter: "协议显示过滤条件",
  fields: "字段（逗号分隔）", predictions: "预测结果", labels: "真实标签", metrics: "评价指标",
};
const FILE_FIELDS = {
  input_file: [".npy", ".png"], iq_file: [".npy"], capture_file: [".pcap", ".pcapng", ".cap"],
  predictions: [".json", ".txt", ".csv"], labels: [".json", ".txt", ".csv"],
};
const DEFAULTS = {
  modulation: "BPSK", num_samples: 262144, snr_db: 10, signal_count: 1, sample_count: 1,
  seed: 0, confidence: 0.25, iou: 0.45, metrics: ["Precision", "Recall", "F1"],
};
const RESULT_FIELDS = ["采样点数", "采样率（Hz）", "时长（s）", "FFT 大小"];

function compactPath(path) {
  const parts = path.split("/");
  return parts[1] === "iq" ? parts[2] + " / " + parts.at(-1) : parts.at(-1);
}

/** 文件参数可以选择样本或上传，参数读取返回原值供服务端校验。 */
function fileControl(field, id, paths) {
  const value = element("div", "", "file-value");
  const fileLabel = element("label", "选择文件", "button file-button");
  const file = document.createElement("input");
  file.type = "file";
  file.accept = FILE_FIELDS[field].join(",");
  file.id = id;
  file.setAttribute("aria-label", INPUT_LABELS[field]);
  fileLabel.append(file);
  const filename = element("span", "未选择文件", "caption file-name");
  file.addEventListener("change", () => { filename.textContent = file.files[0]?.name || "未选择文件"; });
  const uploadRow = element("div");
  uploadRow.append(fileLabel, filename);
  let select = null;
  if (paths.length) {
    select = document.createElement("select");
    select.id = id + "-path";
    select.setAttribute("aria-label", INPUT_LABELS[field]);
    selectOptions(select, [...paths.map((path) => [path, compactPath(path)]), ["", "上传文件"]]);
    select.addEventListener("change", () => { uploadRow.hidden = Boolean(select.value); });
    uploadRow.hidden = true;
    value.append(select);
  }
  value.append(uploadRow);
  return {value, inputId: select?.id || file.id, read: () => select?.value || file.files[0] || ""};
}

function makeControl(field, definition, choices, config, paths, id) {
  if (FILE_FIELDS[field]) {
    const known = ["predictions", "labels"].includes(field) ? [] : paths.filter(
      (path) => FILE_FIELDS[field].some((suffix) => path.toLowerCase().endsWith(suffix)),
    );
    return fileControl(field, id, known);
  }
  const options = choices || definition.enum;
  const initial = definition.default ?? DEFAULTS[field] ?? (field === "sample_rate_hz" ? config.sample_rate_hz : "");
  if (options) {
    const value = document.createElement("select");
    value.id = id;
    selectOptions(value, options);
    if (initial !== "") value.value = initial;
    return {value, inputId: id, read: () => definition.type === "integer" ? Number(value.value) : value.value};
  }
  if (definition.type === "array" && definition.items.enum) {
    const value = element("div", "", "check-list");
    value.id = id;
    value.setAttribute("role", "group");
    value.setAttribute("aria-label", INPUT_LABELS[field]);
    for (const item of definition.items.enum) {
      const input = document.createElement("input");
      input.type = "checkbox";
      input.value = item;
      input.checked = initial.includes(item);
      const label = document.createElement("label");
      label.append(input, document.createTextNode(" " + item));
      value.append(label);
    }
    return {value, inputId: null, read: () => [...value.querySelectorAll(":checked")].map((input) => input.value)};
  }
  const value = document.createElement("input");
  value.id = id;
  value.value = initial;
  if (definition.type === "number" || definition.type === "integer") {
    value.type = "number";
    value.step = definition.type === "integer" ? "1" : "any";
    if (definition.minimum != null || definition.exclusiveMinimum != null) {
      value.min = definition.minimum ?? definition.exclusiveMinimum;
    }
    if (definition.maximum != null) value.max = definition.maximum;
    return {value, inputId: id, read: () => value.value ? value.valueAsNumber : null};
  }
  const read = () => definition.type === "array" ? value.value.split(",").map((word) => word.trim()).filter(Boolean) : value.value.trim();
  return {value, inputId: id, read};
}

export async function initTools(config, datasets) {
  const catalog = await api("/tools");
  const paths = Object.values(datasets).flatMap((samples) =>
    samples.flatMap((ref) => [ref.iq, ref.image, ref.capture, ref.labels, ref.metadata].filter(Boolean)));
  const outputs = new Map();
  const history = new Map();
  const forms = new Map();
  const errors = new Map();
  const running = new Set();
  const nav = new Map();
  let current = catalog.find((tool) => tool.available) || catalog[0];
  const form = $("tool-form");
  // 表单放宽浏览器的原生阻止，统一由后端校验并产出工具日志。
  form.noValidate = true;

  function buildForm(tool) {
    const rows = [];
    const readers = new Map();
    for (const [field, definition] of Object.entries(tool.schema.properties)) {
      const id = "param-" + field;
      const control = makeControl(field, definition, tool.choices[field], config, paths, id);
      const title = tool.name === "SpectrumFM" && field === "analysis" ? "识别任务类型" : INPUT_LABELS[field];
      const label = element(control.inputId ? "label" : "span", title, "property-label");
      if (control.inputId) label.htmlFor = control.inputId;
      const row = element("div", "", "property-row");
      const value = element("div", "", "property-value");
      value.append(control.value);
      row.append(label, value);
      rows.push(row);
      readers.set(field, control.read);
    }
    return {rows, readers};
  }

  function drawResult() {
    const output = outputs.get(current.name);
    const chart = $("tool-chart");
    const placeholder = $("tool-preview");
    if ($("tool-result").hidden || $("page-tools").hidden) return;
    const result = output?.result;
    const active = running.has(current.name);
    chart.hidden = !result?.frequency_hz;
    placeholder.hidden = !chart.hidden;
    if (!chart.hidden) {
      void plot(chart, [lineTrace("双边幅度谱", result.frequency_hz, result.magnitude_db)], "频率（Hz）", "幅度（dB）");
    } else {
      setMessage(placeholder,
        active ? "工具执行中…" : (output?.error || errors.get(current.name) ||
          (result ? "本次分析仅计算时长。" : "运行工具后显示分析图或数据。")),
        output?.status === "失败" || errors.has(current.name) ? "error" : "");
    }
  }

  function render() {
    const output = outputs.get(current.name);
    const busy = running.has(current.name);
    const error = errors.get(current.name);
    const status = busy ? "执行中" : error ? "失败" : output?.status || "待运行";
    $("run-tool").disabled = busy;
    $("export-tool").disabled = busy || output?.status !== "成功";
    setMessage($("tool-status"), status, status === "成功" ? "success" : status === "失败" ? "error" : "");
    setMessage($("tool-name"), current.name);
    setMessage($("tool-elapsed"), output && !busy ? "耗时 " + output.elapsed_ms + " ms" : "");
    setMessage($("tool-error"), error || "", "error");
    jsonText($("tool-output"), output);
    logsTable($("tool-log-table"), history.get(current.name) || []);
    const result = output?.result;
    table($("tool-data"), current.available ? RESULT_FIELDS : ["执行结果"],
      result ? [[result.sample_count, result.sample_rate_hz, result.duration_s, result.fft_size]] : [],
      current.available ? "暂无结果。" : "该工具未接入。");
    drawResult();
  }

  function choose(tool) {
    current = tool;
    for (const [name, button] of nav) {
      if (tool.name === name) button.setAttribute("aria-current", "true");
      else button.removeAttribute("aria-current");
    }
    $("tool-title").textContent = "参数配置 · " + tool.name;
    $("tool-description").textContent = tool.available ? "请按所选 IQ 文件的实际采样率配置。" : "未接入 · 可检查参数配置。";
    if (!forms.has(tool.name)) forms.set(tool.name, buildForm(tool));
    form.replaceChildren(...forms.get(tool.name).rows);
    render();
  }

  for (const tool of catalog) {
    const group = element("section", "", "tool-group");
    const button = element("button", tool.name);
    button.type = "button";
    button.addEventListener("click", () => choose(tool));
    nav.set(tool.name, button);
    group.append(element("h3", tool.category), button);
    $("tool-list").append(group);
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const name = current.name;
    if (running.has(name)) return;
    const parameters = {};
    const files = [];
    for (const [field, read] of forms.get(name).readers) {
      const value = read();
      if (value instanceof File) files.push([field, value]);
      else parameters[field] = value;
    }
    running.add(name);
    errors.delete(name);
    outputs.delete(name);
    render();
    try {
      const request = {tool_name: name, parameters};
      if (files.length) {
        const batch = await upload(files.map(([, file]) => file), "tool");
        request.upload_id = batch.id;
        for (const [index, [field]] of files.entries()) parameters[field] = batch.files[index];
      }
      const output = await post("/tools/run", request);
      outputs.set(name, output);
      const logs = await api("/logs?operation_id=" + encodeURIComponent(output.request.task_id)).catch(() => [output.log]);
      history.set(name, [...(history.get(name) || []), ...logs].slice(-50));
    } catch (error) {
      errors.set(name, error.message);
    } finally {
      running.delete(name);
      if (current.name === name) render();
    }
  });
  $("reset-tool").addEventListener("click", () => {
    forms.delete(current.name);
    choose(current);
  });
  $("export-tool").addEventListener("click", () => {
    const output = outputs.get(current.name);
    if (output?.status === "成功") location.assign(resultLink(output.request.task_id));
  });
  document.addEventListener("workbench:tab", ({detail}) => { if (detail === "tool-result") drawResult(); });
  document.addEventListener("workbench:page", ({detail}) => { if (detail === "tools") drawResult(); });
  if (current) choose(current);
}

