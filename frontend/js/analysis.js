import {
  $, api, element, jsonText, lineTrace, logsTable, plot, post, resultLink,
  selectOptions, setMessage, table, textValue, timeText, upload,
} from "./common.js";
import {artifactUrl, drawIQ, INPUT_LABELS, IQ_VIEWS, renderCapture,
  renderDetections, renderMetrics, showFiles} from "./tools.js";

const FIELD_NAMES = {iq: "IQ 数据", image: "时频图", labels: "真实标签", metadata: "元数据", capture: "协议报文"};
const SESSION_KEY = "workbench.tasks";
const locatorQuery = (locator) => new URLSearchParams(locator).toString();

/** 智能分析页面维护当前样本、任务记录和独立的数据/绘图请求。 */
export async function initAnalysis(config, datasets) {
  let batch = null;
  let usedBatch = false;
  let staging = false;
  let submitting = false;
  let sampleRevision = 0;
  let uploadRevision = 0;
  let iqRevision = 0;
  let detail = null;
  let iq = null;
  let taskHistory = JSON.parse(sessionStorage.getItem(SESSION_KEY) || "[]");
  let taskLogs = [];
  let connectionLogs = [];
  let selectedStatus = 0;
  let pollTimer;
  const results = new Map();

  selectOptions($("task-type"), config.task_types);
  selectOptions($("source"), config.sources);
  selectOptions($("dataset"), Object.keys(datasets));
  $("attachments").accept = config.accept.join(",");
  $("model-name").textContent = config.model;
  logsTable($("connection-log-table"), connectionLogs);

  function locator() {
    if ($("source").value === "已有测试数据" && $("dataset").value && $("sample").value) {
      return {dataset: $("dataset").value, sample: $("sample").value};
    }
    if ($("source").value === "文件导入" && batch) return {upload_id: batch.id, index: $("import-sample").value || 0};
    return null;
  }

  function syncControls() {
    const existing = $("source").value === "已有测试数据";
    $("dataset-field").hidden = !existing;
    $("sample-field").hidden = !existing;
    $("import-field").hidden = $("source").value !== "文件导入";
    $("import-sample-field").hidden = !batch || batch.samples.length < 2;
    $("submit-task").disabled = submitting || (staging && $("source").value === "文件导入");
  }

  function showDatasetSamples() {
    selectOptions($("sample"), (datasets[$("dataset").value] || []).map((ref) => ref.name));
  }

  function renderAttachments(node, includeImage) {
    node.replaceChildren();
    if (!detail) {
      node.append(element("p", "暂无样本。", "caption"));
      return;
    }
    const links = element("div", "", "download-links");
    const url = "/api/samples/file?" + locatorQuery(detail.locator) + "&field=";
    for (const [key, label] of Object.entries(FIELD_NAMES)) {
      if (!detail.sample[key]) continue;
      const link = element("a", "下载" + label);
      link.href = url + key;
      if (key === "image") link.download = detail.sample.image.split("/").at(-1);
      links.append(link);
    }
    if (includeImage && detail.sample.image) {
      const image = element("img", "", "data-image");
      image.src = url + "image";
      image.alt = detail.sample.name + " 时频图";
      node.append(image);
    }
    if (links.childElementCount) node.append(links);
    for (const key of ["labels", "metadata"]) {
      if (detail[key] === null) continue;
      const disclosure = document.createElement("details");
      const content = element("pre", key === "metadata" ? JSON.stringify(detail[key], null, 2) : detail[key]);
      disclosure.append(element("summary", FIELD_NAMES[key]), content);
      node.append(disclosure);
    }
    for (const warning of detail.warnings) node.append(element("p", warning, "caption error"));
  }

  function drawIq() {
    const chart = $("signal-chart");
    const preview = $("analysis-attachments");
    if ($("analysis").hidden || $("page-analysis").hidden) return;
    const mode = $("signal-view").value;
    const showOriginal = mode === "spectrogram" && Boolean(detail?.sample.image);
    renderAttachments(preview, showOriginal || !detail?.sample.iq);
    if (showOriginal || !iq) {
      chart.hidden = true;
      return;
    }
    if (mode === "waveform") {
      const wave = iq.waveform;
      void plot(chart, [lineTrace("I", wave.x, wave.i), lineTrace("Q", wave.x, wave.q)],
        iq.time_unit === "s" ? "时间（s）" : "采样点", "幅度");
    } else if (mode === "spectrum") {
      void plot(chart, [lineTrace("双边频谱", iq.spectrum.frequency, iq.spectrum.magnitude_db)],
        "频率（" + iq.frequency_unit + "）", "幅度（dB）");
    } else if (iq.spectrogram) {
      void plot(chart, [{type: "heatmap", ...iq.spectrogram, colorscale: "Viridis", colorbar: {title: {text: "dB"}}}],
        iq.time_unit === "s" ? "时间（s）" : "采样点", "频率（" + iq.frequency_unit + "）");
    }
  }

  async function refreshIq() {
    if (!detail?.sample.iq || $("analysis").hidden || $("page-analysis").hidden) return;
    const revision = ++iqRevision;
    const rawRate = $("preview-rate").value;
    if (!rawRate || !$("preview-rate").validity.valid) {
      setMessage($("preview-note"), "请输入有效采样率。未知时可填 0 使用归一化坐标。", "error");
      return;
    }
    $("refresh-iq").disabled = true;
    setMessage($("preview-note"), "正在读取 IQ 数据…");
    try {
      const payload = await api("/samples/iq?" + locatorQuery(detail.locator) + "&sample_rate=" + encodeURIComponent(rawRate));
      if (revision !== iqRevision) return;
      iq = payload;
      setMessage($("preview-note"), iq.sample_count.toLocaleString("zh-CN") +
        " 个 IQ 采样点 · 波形与频谱使用前 " + iq.waveform.x.length.toLocaleString("zh-CN") + " 点");
      drawIq();
    } catch (error) {
      if (revision === iqRevision) {
        iq = null;
        setMessage($("preview-note"), error.message, "error");
        drawIq();
      }
    } finally {
      if (revision === iqRevision) $("refresh-iq").disabled = false;
    }
  }

  async function selectSample() {
    const revision = ++sampleRevision;
    ++iqRevision;
    detail = null;
    iq = null;
    $("signal-chart").hidden = true;
    $("signal-controls").hidden = true;
    $("preview-note").hidden = true;
    renderAttachments($("generation-preview"), false);
    renderAttachments($("analysis-attachments"), false);
    const reference = locator();
    if (!reference) return;
    try {
      const payload = await api("/samples/detail?" + locatorQuery(reference));
      if (revision !== sampleRevision) return;
      detail = {...payload, locator: reference};
      $("preview-rate").value = reference.dataset ? config.sample_rate_hz : 0;
      $("signal-controls").hidden = !detail.sample.iq;
      $("refresh-iq").disabled = false;
      renderAttachments($("generation-preview"), true);
      renderAttachments($("analysis-attachments"), !detail.sample.iq);
      await refreshIq();
    } catch (error) {
      if (revision !== sampleRevision) return;
      setMessage($("preview-note"), error.message, "error");
      $("generation-preview").replaceChildren(element("p", error.message, "caption error"));
    }
  }

  async function stageFiles() {
    const revision = ++uploadRevision;
    const files = [...$("attachments").files];
    batch = null;
    usedBatch = false;
    staging = Boolean(files.length);
    syncControls();
    void selectSample();
    if (!files.length) return;
    setMessage($("task-error"), "正在导入附件…");
    try {
      const uploaded = await upload(files, "task");
      if (revision !== uploadRevision) return;
      batch = uploaded;
      selectOptions($("import-sample"), batch.samples.map((ref, index) => [index, ref.name]));
      setMessage($("task-error"), "已导入 " + files.length + " 个文件。提交时处理整批附件。", "success");
      void selectSample();
    } catch (error) {
      if (revision === uploadRevision) setMessage($("task-error"), error.message, "error");
    } finally {
      if (revision === uploadRevision) {
        staging = false;
        syncControls();
      }
    }
  }

  function renderHistory(selection) {
    selectOptions($("task-history"), taskHistory.map((item) => [item.id, item.label]));
    $("history-field").hidden = !taskHistory.length;
    if (selection) $("task-history").value = selection;
  }

  function renderResults(tab) {
    const targets = {
      generation: ["generation-parameters", "generation-samples", "generation-checks"],
      analysis: ["detector-table", "iq-results", "capture-results"],
      report: ["metrics-table", "pr-results"],
    };
    for (const id of targets[tab] || []) $(id).replaceChildren();
    const panels = {
      TorchSig: ["generation", "generation-samples"], YOLO11n: ["analysis", "detector-table"],
      "NumPy / SciPy": ["analysis", "iq-results"], TShark: ["analysis", "capture-results"],
      "Detection Metrics": ["report", "metrics-table"],
    };
    for (const output of results.values()) {
      const [section, target] = panels[output.request.tool_name];
      if (section !== tab) continue;
      const {result, artifacts} = output;
      const group = element("div", "", "notice");
      group.append(element("p", "运行 " + output.request.task_id));
      $(target).append(group);
      if (!result) {
        group.append(element("p", output.error || "结果读取失败。", "error"));
        continue;
      }
      const files = element("div");
      group.append(files);
      showFiles(files, output.request.tool_name === "TorchSig" ? [] : artifacts);
      const link = element("a", "下载运行结果");
      link.href = resultLink(output.request.task_id);
      files.append(link);
      if (target === "generation-samples") {
        const params = element("div");
        $("generation-parameters").append(params);
        table(params, ["参数", "取值"], Object.entries(result.parameters)
          .map(([key, value]) => [INPUT_LABELS[key] || key, value]));
        for (const row of result.samples) {
          const sample = element("details");
          sample.append(element("summary", row.sample.name + " · " + row.actual_signal_count + " 个信号"));
          const image = element("img", "", "data-image");
          image.src = artifactUrl(row.sample.image);
          image.alt = row.sample.name + " 时频图";
          image.loading = "lazy";
          const links = element("div");
          showFiles(links, artifacts.filter((item) => item.sample_id === row.sample.name), true);
          sample.append(image, links);
          group.append(sample);
        }
        $("generation-checks").append(element("p", "工具已保存并校验 " + result.sample_count +
          " 个样本，共 " + result.signal_count + " 个信号。调制类型为生成设定。", "caption"));
      } else if (target === "detector-table") {
        group.append(element("p", result.sample_id));
        const image = element("img", "", "data-image");
        image.src = artifactUrl(result.detection_image);
        image.alt = result.sample_id + " 检测图";
        image.loading = "lazy";
        group.append(image);
        renderDetections(group, result);
      } else if (target === "iq-results") {
        const grid = element("div");
        group.append(grid);
        table(grid, ["采样点数", "采样率（Hz）", "时长（s）", "平均功率", "峰值功率", "功率单位"],
          [[result.sample_count, result.sample_rate_hz, result.duration_s, result.average_power,
            result.peak_power, result.power_unit]]);
        const views = Object.keys(IQ_VIEWS).filter((key) => result[key]);
        if (views.length) {
          const label = element("label", "分析图表", "field");
          const select = element("select");
          const chart = element("div", "", "chart");
          selectOptions(select, views.map((key) => [key, IQ_VIEWS[key]]));
          label.append(select);
          group.append(label, chart);
          select.addEventListener("change", () => drawIQ(chart, result, select.value));
          drawIQ(chart, result, select.value);
        }
      } else if (target === "capture-results") {
        renderCapture(group, result);
      } else {
        renderMetrics(group, result);
        group.append(element("p", "评价 IoU " + result.parameters.evaluation_iou +
          " · 评价置信度 " + result.parameters.evaluation_confidence, "caption"));
        if (result.pr_curve?.recall.length && result.pr_curve.recall.length === result.pr_curve.precision.length) {
          const chart = element("div", "", "chart");
          $("pr-results").append(chart);
          void plot(chart, [lineTrace("PR 曲线（IoU 0.50）", result.pr_curve.recall, result.pr_curve.precision)],
            "召回率", "精确率");
        }
      }
    }
    for (const id of targets[tab] || []) {
      if (!$(id).childElementCount) $(id).append(element("p", "暂无结果。", "caption"));
    }
  }

  function activeTab() {
    return ["generation", "analysis", "report"].find((tab) => !$(tab).hidden);
  }

  function showTask(state) {
    const status = state?.status || "待提交";
    const tone = status === "失败" ? "error" : ["已完成", "解析完成"].includes(status) ? "success" : "";
    setMessage($("task-status"), status, tone);
    setMessage($("task-state"), "当前状态 · " + status, tone);
    setMessage($("task-id"), state ? "任务编号 " + state.request.task_id : "");
    taskLogs = [...(state?.logs || []), ...(state?.tool_calls || []).map((call) => call.log)]
      .sort((a, b) => Date.parse(a.timestamp) - Date.parse(b.timestamp));
    const elapsed = taskLogs.map((log) => log.elapsed_ms).filter((value) => value != null);
    setMessage($("task-elapsed"), elapsed.length ? "耗时 " + elapsed.reduce((a, b) => a + b, 0).toFixed(2) + " ms" : "");
    const analysis = state?.analysis;
    if (analysis) {
      table($("parsed-task"), ["字段", "提取结果"], [
        ["任务类型", analysis.task_type], ["目标", analysis.objective],
        ...Object.entries(analysis.parameters),
        ...(analysis.missing_information.length ? [["待确认", analysis.missing_information.join("；")]] : []),
      ]);
    } else {
      $("parsed-task").replaceChildren(element("p", "暂无解析结果。", "caption"));
    }
    table($("plan-table"), ["步骤", "子任务", "执行智能体", "工具", "执行状态"],
      (state?.plan || []).map((step) => [step.step, step.subtask, step.agent, step.tool, step.status]),
      "暂无计划。");
    const active = [state?.current_agent, state?.current_tool, state?.current_run].filter(Boolean).join(" · ");
    table($("step-detail"), ["步骤", "前置步骤", "详情", "工具运行"],
      (state?.plan || []).map((step) => [step.step, step.depends_on?.join("、") || null,
        step.step === state.current_step ? active : step.detail,
        state.tool_calls.filter((call) => call.plan_step === step.step).map((call) => call.request.task_id).join("、")]));
    $("plan-changes").replaceChildren(...(state?.plan_changes?.length ? state.plan_changes : ["暂无记录。"])
      .map((change) => element("p", change, "caption")));
    $("activity-list").replaceChildren(...taskLogs.map((log) => {
      const row = element("li");
      row.append(element("strong", log.module));
      const details = element("ul");
      const elapsedText = log.elapsed_ms == null ? "" : " · " + textValue(log.elapsed_ms) + " ms";
      details.append(element("li", log.message + elapsedText, "caption"));
      if (log.error) details.append(element("li", log.error, "caption error"));
      row.append(details);
      return row;
    }));
    $("empty-activity").hidden = Boolean(taskLogs.length);
    logsTable($("task-log-table"), taskLogs);
    jsonText($("task-input"), state?.request);
    jsonText($("task-output"), state?.final_result || (status === "解析完成" ? analysis : null));
    $("report-conclusion").replaceChildren(...(state?.final_result?.conclusion || "暂无结论。").split("\n")
      .map((line) => element("p", line)));
    for (const id of ["task-download", "report-download"]) {
      $(id).hidden = !state || status === "执行中";
      if (state) $(id).href = resultLink(state.request.task_id);
    }
  }

  function changeTask() {
    clearTimeout(pollTimer);
    results.clear();
    renderResults(activeTab());
    showTask(null);
    return ++selectedStatus;
  }

  async function followTask(state, revision) {
    if (revision !== selectedStatus) return;
    showTask(state);
    const newCalls = state.tool_calls.filter((call) => call.status === "成功" && !results.has(call.request.task_id));
    const loaded = await Promise.all(newCalls.map(async (call) => {
      try {
        return await api("/results/" + encodeURIComponent(call.request.task_id));
      } catch (error) {
        return {...call, error: error.message};
      }
    }));
    if (revision !== selectedStatus) return;
    for (const output of loaded) results.set(output.request.task_id, output);
    if (loaded.length) renderResults(activeTab());
    if (state.status === "执行中") {
      pollTimer = setTimeout(() => fetchTask(state.request.task_id, revision, true), 1000);
    }
  }

  async function fetchTask(id, revision, retry = false) {
    try {
      const state = await api("/tasks/" + encodeURIComponent(id));
      if (revision !== selectedStatus) return;
      setMessage($("task-error"), "");
      await followTask(state, revision);
    } catch (error) {
      if (revision !== selectedStatus) return;
      setMessage($("task-error"), error.message, "error");
      if (retry) pollTimer = setTimeout(() => fetchTask(id, revision, true), 1000);
    }
  }

  async function loadTask(id) {
    await fetchTask(id, changeTask());
  }

  async function runTask() {
    if (submitting) return;
    const instruction = $("instruction").value.trim();
    const source = $("source").value;
    if (!instruction) {
      setMessage($("task-error"), "请输入任务指令。", "error");
      $("instruction").focus();
      return;
    }
    if (source !== "运行时生成" && !locator()) {
      setMessage($("task-error"), "请选择样本或导入所需文件。", "error");
      return;
    }
    const body = {instruction, source, task_type: $("task-type").value, ...locator()};
    const revision = changeTask();
    const files = [...$("attachments").files];
    submitting = true;
    syncControls();
    setMessage($("task-error"), "");
    setMessage($("task-state"), "当前状态 · 正在解析任务");
    setMessage($("task-status"), "执行中");
    $("task-id").hidden = true;
    $("task-elapsed").hidden = true;
    $("task-download").hidden = true;
    try {
      if (body.upload_id && usedBatch) {
        const uploaded = await upload(files, "task");
        body.upload_id = uploaded.id;
      }
      if (body.upload_id && batch?.id === body.upload_id) usedBatch = true;
      const state = await post("/tasks", body);
      const id = state.request.task_id;
      taskHistory = [{id, label: id.slice(0, 10) + " · " + state.request.task_type}, ...taskHistory].slice(0, 30);
      sessionStorage.setItem(SESSION_KEY, JSON.stringify(taskHistory));
      if (revision === selectedStatus) {
        renderHistory(id);
        void followTask(state, revision);
      } else {
        renderHistory($("task-history").value);
      }
    } catch (error) {
      if (revision === selectedStatus) {
        showTask(null);
        setMessage($("task-status"), "提交失败", "error");
        setMessage($("task-state"), "当前状态 · 提交失败", "error");
        setMessage($("task-error"), error.message, "error");
      }
    } finally {
      submitting = false;
      syncControls();
    }
  }

  function showConnections() {
    const latest = connectionLogs.at(-1);
    if (latest) setMessage($("model-status"), latest.message, latest.error ? "error" : "success");
    logsTable($("connection-log-table"), connectionLogs);
  }

  $("test-model").addEventListener("click", async () => {
    $("test-model").disabled = true;
    setMessage($("model-status"), "正在测试…");
    try {
      connectionLogs.push(await post("/model/test", {}));
      showConnections();
    } catch (error) {
      setMessage($("model-status"), error.message, "error");
    } finally {
      $("test-model").disabled = false;
    }
  });
  $("source").addEventListener("change", () => { syncControls(); void selectSample(); });
  $("dataset").addEventListener("change", () => { showDatasetSamples(); void selectSample(); });
  for (const key of ["sample", "import-sample"]) $(key).addEventListener("change", selectSample);
  $("attachments").addEventListener("change", stageFiles);
  $("signal-view").addEventListener("change", drawIq);
  $("refresh-iq").addEventListener("click", refreshIq);
  $("submit-task").addEventListener("click", runTask);
  $("task-history").addEventListener("change", () => loadTask($("task-history").value));
  function showPreview() { if (iq) drawIq(); else void refreshIq(); }
  document.addEventListener("workbench:tab", ({detail: tab}) => {
    if (tab === "analysis") showPreview();
    renderResults(tab);
  });
  document.addEventListener("workbench:page", ({detail: page}) => {
    if (page === "analysis") {
      showPreview();
      renderResults(activeTab());
    }
  });
  showDatasetSamples();
  syncControls();
  showTask(null);
  renderHistory(taskHistory[0]?.id);
  if (taskHistory.length) void loadTask(taskHistory[0].id);
  void selectSample();
  const serverLogs = await api("/logs").catch(() => []);
  const byTime = new Map([...serverLogs, ...connectionLogs].map((log) => [log.timestamp, log]));
  connectionLogs = [...byTime.values()].sort((a, b) => a.timestamp.localeCompare(b.timestamp));
  showConnections();
}

