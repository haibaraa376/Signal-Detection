import {
  $, api, element, jsonText, lineTrace, logsTable, plot, post, resultLink,
  selectOptions, setMessage, table, upload,
} from "./common.js";

export const INPUT_LABELS = {
  modulation: "调制类型", sample_rate_hz: "采样率（Hz）", num_samples: "采样点数",
  snr_db: "SNR（dB）", signal_count: "信号数量", sample_count: "样本数量", seed: "随机种子",
  input_file: "输入文件", weights: "模型权重", confidence: "置信度阈值", iou: "IoU 阈值",
  device: "推理设备", iq_file: "IQ 文件", fft_size: "FFT 大小", analysis: "分析类型",
  model: "模型", capture_file: "报文文件", display_filter: "协议显示过滤条件",
  fields: "字段（逗号分隔）", predictions: "预测结果", labels: "真实标签", metrics: "评价指标",
  evaluation_iou: "评价 IoU 阈值", evaluation_confidence: "评价置信度阈值", preview_limit: "报文预览数量",
};
const FILE_FIELDS = {
  input_file: [".npy", ".png"], iq_file: [".npy"], capture_file: [".pcap", ".pcapng", ".cap"],
  predictions: [".json"], labels: [".txt"],
};
const DEFAULTS = {
  modulation: "BPSK", num_samples: 262144, snr_db: 10, signal_count: 1, sample_count: 1,
  seed: 0, confidence: 0.25, iou: 0.45, metrics: ["Precision", "Recall", "F1", "mAP50", "mAP50-95", "推理耗时"],
};
const RESULT_FIELDS = ["采样点数", "采样率（Hz）", "时长（s）", "FFT 大小"];
const IQ_TOOL = "NumPy / SciPy";
const GENERATOR = "TorchSig";
const DETECTOR = "YOLO11n";
const METRICS = "Detection Metrics";
const TSHARK = "TShark";
const FILE_LABELS = {
  iq: "IQ 数据", spectrogram: "时频图", labels: "真实标签", metadata: "元数据",
  detection_image: "检测图", predictions: "预测结果", evaluation: "评价报告", protocol_analysis: "协议分析报告",
};
export const IQ_VIEWS = {waveform: "时域曲线", frequency_hz: "双边频谱", spectrogram: "时频图"};
export const artifactUrl = (path) => "/api/tools/artifact?path=" + encodeURIComponent(path);

function compactPath(path) {
  const parts = path.split("/");
  if (parts[0] === "results") {
    const run = parts.find((part) => /^D-[a-f0-9]{32}$/.test(part));
    if (!run) return parts.at(-1);
    return "工具输出 " + run.slice(2, 10) + " / " + parts.at(-1);
  }
  return parts[1] === "iq" ? parts[2] + " / " + parts.at(-1) : parts.at(-1);
}

/** 文件参数可以选择样本或上传，参数读取返回原值供服务端校验。 */
function fileControl(field, id, paths, empty = false) {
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
  const select = document.createElement("select");
  select.id = id + "-path";
  select.setAttribute("aria-label", INPUT_LABELS[field]);
  select.addEventListener("change", () => { uploadRow.hidden = Boolean(select.value); });
  function refresh(available, preserve = true) {
    const previous = select.value;
    selectOptions(select, [...available.map((path) => [path, compactPath(path)]),
      ["", field === "labels" ? "自动匹配，或上传对应标签" : "上传文件"]]);
    if (preserve && (available.includes(previous) || !previous)) select.value = previous;
    select.hidden = !available.length;
    uploadRow.hidden = Boolean(select.value);
  }
  refresh(paths, false);
  if (empty) {
    select.value = "";
    uploadRow.hidden = false;
  }
  value.append(select);
  value.append(uploadRow);
  return {value, inputId: paths.length ? select.id : file.id, refresh,
    read: () => select.value || file.files[0] || ""};
}

/** 每个文件控件代表一个配对顺序，支持混合选择已有文件和上传。 */
function multiFileControl(field, id, paths) {
  const wrapper = element("div", "", "file-value");
  const rows = element("div", "", "file-value");
  const entries = [];
  let serial = 0;
  let available = paths;
  function addRow() {
    const row = element("div", "", "file-value");
    const control = fileControl(field, id + "-" + serial++, available, field === "labels" || entries.length > 0);
    const remove = element("button", "移除此项");
    remove.type = "button";
    const entry = {row, control};
    remove.addEventListener("click", () => {
      entries.splice(entries.indexOf(entry), 1);
      row.remove();
      if (!entries.length) addRow();
    });
    row.append(control.value);
    if (entries.length) row.append(remove);
    entries.push(entry);
    rows.append(row);
  }
  const add = element("button", "再加一项");
  add.type = "button";
  add.addEventListener("click", addRow);
  wrapper.append(rows, add);
  addRow();
  return {value: wrapper, inputId: entries[0].control.inputId,
    refresh: (next) => { available = next; for (const entry of entries) entry.control.refresh(available); },
    read: () => {
      const files = entries.map((entry) => entry.control.read());
      return field === "labels" && files.every((file) => !file) ? [] : files;
    }};
}

function makeControl(field, schema, choices, config, paths, id) {
  if (field === "predictions" || field === "labels") return multiFileControl(field, id, paths);
  if (FILE_FIELDS[field]) return fileControl(field, id, paths);
  const definition = schema.anyOf?.find((option) => option.type !== "null") || schema;
  const options = choices || definition.enum || (definition.const ? [definition.const] : null);
  const initial = Object.hasOwn(schema, "default") ? schema.default ?? "" :
    DEFAULTS[field] ?? (field === "sample_rate_hz" ? config.sample_rate_hz : "");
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
    if (field === "sample_rate_hz" && schema.anyOf) value.placeholder = "可选，优先使用样本元数据";
    return {value, inputId: id, read: () => value.value ? value.valueAsNumber : null};
  }
  const read = () => definition.type === "array" ? value.value.split(",").map((word) => word.trim()).filter(Boolean) : value.value.trim();
  return {value, inputId: id, read};
}

export function showFiles(node, files, previewContent = false) {
  const links = element("div", "", "download-links");
  node.replaceChildren();
  for (const file of files) {
    const link = element("a", "下载" + FILE_LABELS[file.kind]);
    link.href = artifactUrl(file.path) + "&download=true";
    links.append(link);
  }
  if (links.childElementCount) node.append(links);
  if (!previewContent) return;
  for (const file of files.filter((item) => ["labels", "metadata"].includes(item.kind))) {
    const details = document.createElement("details");
    const content = element("pre", "正在读取…");
    details.append(element("summary", FILE_LABELS[file.kind]), content);
    details.addEventListener("toggle", async () => {
      if (!details.open || details.dataset.loaded) return;
      details.dataset.loaded = "true";
      try {
        const response = await fetch(artifactUrl(file.path));
        if (!response.ok) throw new Error("文件读取失败。");
        content.textContent = file.kind === "metadata" ?
          JSON.stringify(await response.json(), null, 2) : await response.text();
      } catch (error) {
        content.textContent = error.message;
        delete details.dataset.loaded;
      }
    });
    node.append(details);
  }
}

export function drawIQ(chart, result, view) {
  if (view === "waveform") {
    const wave = result.waveform;
    void plot(chart, [lineTrace("I", wave.x, wave.i), lineTrace("Q", wave.x, wave.q)], "时间（s）", "IQ 幅度");
  } else if (view === "frequency_hz") {
    void plot(chart, [lineTrace("双边频谱", result.frequency_hz, result.magnitude_db)],
      "基带频率（Hz）", "幅度（dB，相对 1 IQ 单位）");
  } else {
    void plot(chart, [{type: "heatmap", ...result.spectrogram, colorscale: "Viridis",
      colorbar: {title: {text: "dB（相对 1 IQ 单位）"}}}], "时间（s）", "基带频率（Hz）");
  }
}

function interval(values, digits = 6) {
  return values?.map((value) => Number(value.toPrecision(digits))).join(" ～ ") ?? "—";
}

function boxCoordinates([x1, y1, x2, y2], digits) {
  const point = (x, y) => "(" + x.toFixed(digits) + ", " + y.toFixed(digits) + ")";
  return point(x1, y1) + " → " + point(x2, y2);
}

export function renderMetrics(node, result) {
  const overview = element("div");
  table(overview, ["样本数", "真值数", "预测数", "参与阈值统计", "TP", "FP", "FN", "平均推理耗时（ms）"],
    [[result.sample_count, result.truth_count, result.prediction_count, result.evaluated_count,
      result.tp, result.fp, result.fn, result.mean_inference_ms?.toFixed(3) ?? "不可用"]]);
  node.append(overview);
  if (Object.keys(result.metrics).length) {
    const scores = element("div");
    table(scores, Object.keys(result.metrics),
      [Object.values(result.metrics).map((value) => value?.toFixed(4) ?? "不可用")]);
    node.append(scores);
  }
  const details = element("div");
  table(details, ["样本", "标签来源", "真值", "预测", "TP", "FP", "FN", "Precision", "Recall", "F1"],
    result.samples.map((row) => [row.sample_id, compactPath(row.labels), row.truth_count, row.prediction_count,
      row.tp, row.fp, row.fn, row.Precision.toFixed(4), row.Recall.toFixed(4), row.F1.toFixed(4)]));
  node.append(details);
  for (const note of result.notes) node.append(element("p", note, "notice"));
}

export function renderCapture(node, result) {
  node.append(element("p", result.parse_status + " · " + result.capture_format +
    " · 文件报文 " + result.packet_count + " · 匹配 " + result.matched_count +
    " · 预览 " + result.preview_count + " · " + result.statistics_scope, "notice"));
  const stats = element("div");
  table(stats, ["协议 / 帧类型", "数量"], [
    ...Object.entries(result.protocol_counts), ...Object.entries(result.frame_type_counts),
    ...Object.entries(result.frame_subtype_counts).map(([key, count]) => ["帧类型/子类型 " + key, count]),
  ]);
  node.append(stats);
  const packets = element("div");
  table(packets, ["序号", "相对时间（s）", "源地址", "目的地址", "长度（字节）", "协议"],
    result.packets.map((entry) => [entry.number, entry.time_s, entry.source, entry.destination, entry.length, entry.protocol]),
    "没有匹配报文。");
  node.append(packets);
  if (result.packets.length) {
    const label = element("label", "查看报文字段", "field notice");
    const select = document.createElement("select");
    const details = element("pre");
    selectOptions(select, result.packets.map((packet, index) => [index, "报文 " + packet.number]));
    const show = () => jsonText(details, result.packets[Number(select.value)].fields);
    select.addEventListener("change", show);
    label.append(select);
    node.append(label, details);
    show();
  }
  for (const note of result.notes) node.append(element("p", note, "notice"));
}

export function renderDetections(node, result) {
  const headers = ["类别", "置信度", "像素框", "归一化框"];
  if (result) {
    node.append(element("p", "检测数量 " + result.detection_count +
      " · 模型推理 " + result.inference_ms + " ms" +
      " · " + (result.coordinate_system === "image_only" ?
        "仅图像坐标，缺少可信采样率或坐标映射" : "时间及基带频率为估算值"), "notice"));
  }
  const grid = element("div", "", "detection-table");
  node.append(grid);
  const physical = result?.coordinate_system === "relative_baseband";
  if (physical) headers.push("时间（s）", "基带范围（Hz）", "带宽（Hz）");
  table(grid, headers, (result?.detections || []).map((box) => {
    const row = [box.class_id, box.confidence.toFixed(3), boxCoordinates(box.xyxy_pixels, 1),
      boxCoordinates(box.xyxy_normalized, 3)];
    if (physical) row.push(interval(box.time_range_s, 4), interval(box.baseband_frequency_range_hz, 5),
      Math.round(box.bandwidth_hz));
    return row;
  }), result ? "模型未检测到目标。" : "暂无结果。");
}

export async function initTools(config, datasets) {
  const [catalog, published] = await Promise.all([api("/tools"), api("/tools/files")]);
  const paths = Object.values(datasets).flatMap((samples) =>
    samples.flatMap((ref) => [ref.iq, ref.image, ref.capture, ref.labels, ref.metadata].filter(Boolean)));
  const availableFiles = new Map(published.map((item) => [item.path, item]));
  const outputs = new Map();
  const history = new Map();
  const forms = new Map();
  const errors = new Map();
  const running = new Set();
  const nav = new Map();
  let current = catalog.find((tool) => tool.name === IQ_TOOL) || catalog[0];
  const form = $("tool-form");
  // 表单放宽浏览器的原生阻止，统一由后端校验并产出工具日志。
  form.noValidate = true;

  function inputPaths(field) {
    const kinds = {input_file: ["iq", "spectrogram"], iq_file: ["iq"], labels: ["labels"],
      predictions: ["predictions"], capture_file: []};
    const candidates = field === "predictions" ? [] : paths;
    const generated = [...availableFiles.values()].filter((item) => kinds[field].includes(item.kind))
      .map((item) => item.path);
    return [...candidates, ...generated].filter(
      (path) => FILE_FIELDS[field].some((suffix) => path.toLowerCase().endsWith(suffix)));
  }

  function buildForm(tool) {
    const rows = [];
    const readers = new Map();
    const selectors = new Map();
    for (const [field, definition] of Object.entries(tool.schema.properties)) {
      const id = "param-" + field;
      const control = makeControl(field, definition, tool.choices[field], config,
        FILE_FIELDS[field] ? inputPaths(field) : [], id);
      const title = tool.name === "SpectrumFM" && field === "analysis" ? "识别任务类型" : INPUT_LABELS[field];
      const label = element(control.inputId ? "label" : "span", title, "property-label");
      if (control.inputId) label.htmlFor = control.inputId;
      const row = element("div", "", "property-row");
      const value = element("div", "", "property-value");
      value.append(control.value);
      row.append(label, value);
      rows.push(row);
      readers.set(field, control.read);
      if (control.refresh) selectors.set(field, control.refresh);
    }
    if (tool.name === IQ_TOOL) {
      const rate = rows.flatMap((row) => [...row.querySelectorAll("input")])
        .find((input) => input.id === "param-sample_rate_hz");
      const fileRow = rows.find((row) => row.querySelector("#param-iq_file"));
      let edited = false;
      function useDefault() {
        const path = readers.get("iq_file")();
        if (!edited) rate.value = typeof path === "string" && path.startsWith("data/iq/") ?
          config.sample_rate_hz || "" : "";
      }
      rate.addEventListener("input", () => { edited = Boolean(rate.value); });
      fileRow.addEventListener("change", useDefault);
      useDefault();
    }
    return {rows, readers, selectors};
  }

  function refreshSelectors(saved) {
    for (const [field, refresh] of saved.selectors) refresh(inputPaths(field));
  }

  function drawResult() {
    const output = outputs.get(current.name);
    const chart = $("tool-chart");
    const placeholder = $("tool-preview");
    if ($("tool-result").hidden || $("page-tools").hidden) return;
    const result = output?.result;
    const active = running.has(current.name);
    const image = $("tool-image");
    const views = result && current.name === IQ_TOOL ? Object.keys(IQ_VIEWS).filter((key) => result[key]) : [];
    const samples = current.name === GENERATOR ? result?.samples || [] : [];
    const view = $("tool-view");
    const sample = $("tool-sample");
    const previousView = view.value;
    const previousSample = sample.value;
    selectOptions(view, views.map((key) => [key, IQ_VIEWS[key]]));
    selectOptions(sample, samples.map((item) => [item.sample.name, item.sample.name]));
    if (views.includes(previousView)) view.value = previousView;
    if (samples.some((item) => item.sample.name === previousSample)) sample.value = previousSample;
    $("tool-view-field").hidden = views.length === 0;
    $("tool-sample-field").hidden = samples.length === 0;
    const files = output?.artifacts || [];
    const shownFiles = samples.length ? files.filter((item) => item.sample_id === sample.value) : files;
    const picture = shownFiles.find((item) => item.kind === (samples.length ? "spectrogram" : "detection_image"));
    showFiles($("tool-files"), shownFiles, samples.length > 0);
    image.hidden = !picture;
    if (picture) image.src = artifactUrl(picture.path);
    if (current.name === METRICS && result?.pr_curve) {
      void plot(chart, [lineTrace("PR 曲线（IoU 0.50）", result.pr_curve.recall, result.pr_curve.precision)],
        "召回率", "精确率");
      placeholder.hidden = true;
      return;
    }
    if (current.name === TSHARK && result?.matched_count) {
      const counts = Object.entries(result.protocol_counts).sort((a, b) => b[1] - a[1]);
      void plot(chart, [{type: "bar", x: counts.map(([name]) => name), y: counts.map(([, count]) => count)}],
        "协议", "报文数");
      placeholder.hidden = true;
      return;
    }
    chart.hidden = views.length === 0;
    if (views.length) drawIQ(chart, result, view.value);
    if (picture || views.length) {
      placeholder.hidden = true;
      return;
    }
    setMessage(placeholder,
      active ? "工具执行中…" : (output?.error || errors.get(current.name) ||
        (result ? "本次分析无图形输出，请查看分析数据。" : "运行工具后显示分析图或数据。")),
      output?.status === "失败" || errors.has(current.name) ? "error" : "");
  }

  function renderData(result) {
    const node = $("tool-data");
    node.replaceChildren();
    if (current.name === IQ_TOOL) {
      table(node, [...RESULT_FIELDS, "平均功率", "峰值功率", "功率单位"],
        result ? [[result.sample_count, result.sample_rate_hz, result.duration_s, result.fft_size,
          result.average_power, result.peak_power, result.power_unit]] : []);
    } else if (current.name === GENERATOR) {
      table(node, ["样本编号", "采样点数", "调制类型", "SNR 设定（dB）", "实际信号数", "生成尝试"],
        (result?.samples || []).map((row) => [row.sample.name, result.parameters.num_samples,
          result.parameters.modulation, result.parameters.snr_db, row.actual_signal_count, row.attempts]));
    } else if (current.name === DETECTOR) {
      renderDetections(node, result);
    } else if (current.name === METRICS && result) {
      renderMetrics(node, result);
    } else if (current.name === TSHARK && result) {
      renderCapture(node, result);
    } else {
      table(node, ["执行结果"], [], "该工具未接入。");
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
    renderData(output?.result);
    drawResult();
  }

  function choose(tool) {
    current = tool;
    for (const [name, button] of nav) {
      if (tool.name === name) button.setAttribute("aria-current", "true");
      else button.removeAttribute("aria-current");
    }
    $("tool-title").textContent = "参数配置 · " + tool.name;
    const descriptions = {
      [IQ_TOOL]: "请按所选 IQ 文件的实际采样率配置。",
      [GENERATOR]: "生成离线 IQ、时频图和单类别检测标签。",
      [DETECTOR]: "宽带单类别检测。缺少可信坐标映射时仅显示图像坐标。",
      [METRICS]: "标签留空时按来源自动关联；手动选择多组文件时按条目顺序配对。",
      [TSHARK]: "离线读取报文文件；统计覆盖过滤后全量报文，列表仅展示预览。",
      SpectrumFM: "暂未接入，计划在第四阶段验证。",
    };
    $("tool-description").textContent = descriptions[tool.name] || "未接入 · 可检查参数配置。";
    if (!forms.has(tool.name)) forms.set(tool.name, buildForm(tool));
    const saved = forms.get(tool.name);
    refreshSelectors(saved);
    form.replaceChildren(...saved.rows);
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
      else if (Array.isArray(value)) {
        parameters[field] = value.map((item, offset) => {
          if (!(item instanceof File)) return item;
          files.push([field, item, offset]);
          return null;
        });
      }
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
        for (const [index, [field, , offset]] of files.entries()) {
          if (offset === undefined) parameters[field] = batch.files[index];
          else parameters[field][offset] = batch.files[index];
        }
      }
      const output = await post("/tools/run", request);
      outputs.set(name, output);
      for (const item of output.artifacts || []) availableFiles.set(item.path, item);
      if (output.artifacts?.length) refreshSelectors(forms.get(current.name));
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
  $("tool-view").addEventListener("change", drawResult);
  $("tool-sample").addEventListener("change", drawResult);
  document.addEventListener("workbench:tab", ({detail}) => { if (detail === "tool-result") drawResult(); });
  document.addEventListener("workbench:page", ({detail}) => { if (detail === "tools") drawResult(); });
  if (current) choose(current);
}

