"""三个智能体的结构化决策与受控工具适配。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from src.data import new_task_id, published_run, sample_context
from src.llm import structured_decision
from src.records import record
from src.schemas import DataReference, LogRecord, TaskAnalysis, ToolInput
from src.tools import FILE_PARAMETERS, TOOLS, _failure_details, run_tool

SUPERVISOR = "评估调度智能体"
GENERATION = "信号生成智能体"
ANALYSIS = "信号分析智能体"
TOOL_OWNER = {
    "TorchSig": GENERATION,
    "NumPy / SciPy": ANALYSIS,
    "YOLO11n": ANALYSIS,
    "Detection Metrics": ANALYSIS,
    "TShark": ANALYSIS,
}
MAX_CALLS = 20
MAX_REPLANS = 2
FORMAT_RETRIES = 1
PARAMETER_RETRIES = 1
GRAPH_RECURSION_LIMIT = 2 * (len(TOOL_OWNER) * 2 + MAX_REPLANS) + 8
ToolName = Literal["TorchSig", "NumPy / SciPy", "YOLO11n", "Detection Metrics", "TShark"]
RECOGNITION_NOTE = "SpectrumFM 暂未接入。当前 YOLO11n 只做单类别宽带信号检测。"


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlannedTool(Decision):
    tool: ToolName
    subtask: str = Field(max_length=200)
    source: Literal["任务附件", "生成样本"] = "任务附件"
    detection_input: Literal["自动", "IQ", "时频图"] = "自动"


class InitialPlan(Decision):
    analysis: TaskAnalysis
    steps: list[PlannedTool] = Field(max_length=10)
    modulation_recognition: bool = False


class Review(Decision):
    next_step: int | None = None
    additions: list[PlannedTool] = Field(default_factory=list, max_length=3)
    reason: str = Field(default="", max_length=240)
    focus: list[int] = Field(default_factory=list, max_length=10)


class ToolDecision(Decision):
    tool: ToolName
    parameters: dict[str, JsonValue] = Field(default_factory=dict)


def decide(role, prompt, context, schema, task):
    return structured_decision(role, prompt, context, schema, task.logs,
                               format_retries=FORMAT_RETRIES)


def initial_plan(task):
    request = task.request
    return decide(SUPERVISOR + "规划",
                  "规划离线无线信号任务。用户指令决定目标，任务类型和数据来源只提供背景。"
                  "仅安排指令明确要求的操作及其必需前置步骤。需要区分生成参数与分析目标，"
                  "例如“生成3个SNR为10 dB的QPSK样本”的唯一工具步骤是 TorchSig，"
                  "其中调制类型和信噪比只是生成参数。独立检测也不需要额外安排 IQ 分析。"
                  "除非用户要求评价、比较检测性能或计算指标，否则不安排 Detection Metrics。"
                  "明确选定的任务类型应保留。"
                  "TorchSig 生成样本，NumPy / SciPy 分析 IQ，YOLO11n 检测，"
                  "Detection Metrics 评价、须依赖对应来源的 YOLO11n，TShark 离线解析报文。"
                  "生成后检测或分析应选生成样本。已有或上传样本选任务附件。先列前置步骤。"
                  "用户明确指定 YOLO 输入 IQ 或时频图时设置 detection_input，否则保留自动。"
                  "工具有默认值时无需询问，未知采样率不要猜测。调制识别需求标记 modulation_recognition，"
                  "不可用检测或生成标签替代识别，若只请求识别则 steps 为空。"
                  "如需检测性能评价，即使没有标签也可以先完成检测并说明缺失信息。"
                  '仅生成任务的响应示例为 {"analysis":{"task_type":"离线信号生成与性能测试",'
                  '"objective":"生成 QPSK 样本","parameters":{"modulation":"QPSK"},"missing_information":[]},'
                  '"steps":[{"tool":"TorchSig","subtask":"生成 QPSK 样本","source":"任务附件"}],'
                  '"modulation_recognition":false}。按实际用户要求填写，不照抄示例参数。',
                  {"指令": request.instruction, "任务类型": request.task_type, "来源": request.source,
                   "样本附件类型": [list(ref.model_dump(exclude={"name"}, exclude_none=True))
                                    for ref in request.data], "工具": list(TOOL_OWNER)},
                  InitialPlan, task)


def review_plan(task, ready, summaries, *, allow_changes):
    return decide(SUPERVISOR + "复核",
                  "根据真实步骤状态和结果摘要选择一个可调度步骤编号。"
                  "仅在用户原目标确有需要时追加步骤，先写前置步骤并填写具体调整原因。"
                  "已有成功结果应保留。禁止重复安排同一工具及来源。所有目标无法继续时不追加。"
                  "可在 focus 提供适合综合报告优先展示的成功步骤编号。不要编写指标或推测结果。",
                  {"指令": task.request.instruction, "计划": [step.model_dump() for step in task.plan],
                   "可调度编号": ready, "可调整计划": allow_changes, "工具": list(TOOL_OWNER),
                   "结果摘要": summaries}, Review, task)


def generated_samples(task, depends_on):
    samples = []
    for call in task.tool_calls:
        if call.plan_step in depends_on and call.request.tool_name == "TorchSig" and call.status == "成功":
            output = published_run(call.request.task_id)
            if output:
                samples.extend(DataReference.model_validate(row["sample"])
                               for row in output.result["samples"])
    return samples


def step_inputs(task, step):
    """程序绑定真实样本及标签，模型没有文件参数权限。"""
    if step.tool == "TorchSig":
        return [{}], []
    if step.tool == "Detection Metrics":
        predictions, labels, missing = [], [], []
        for call in task.tool_calls:
            if call.plan_step not in step.depends_on or call.request.tool_name != "YOLO11n" or call.status != "成功":
                continue
            sample, _, _ = sample_context(call.request.parameters["input_file"], task=task.request)
            prediction = next((item.path for item in call.artifacts if item.kind == "predictions"), None)
            if prediction and sample and sample.labels:
                predictions.append(prediction)
                labels.append(sample.labels)
            else:
                missing.append(f"{sample.name if sample else call.request.task_id}缺少配对的真实标签。")
        return ([{"predictions": predictions, "labels": labels}] if predictions else []), missing
    samples = (generated_samples(task, step.depends_on) if step.source == "生成样本"
               else task.request.data)
    inputs, missing = [], []
    for sample in samples:
        if step.tool == "YOLO11n" and (sample.image or sample.iq):
            source = {"自动": sample.image or sample.iq, "IQ": sample.iq,
                      "时频图": sample.image}[step.detection_input]
            if source:
                inputs.append({"input_file": source})
            else:
                missing.append(f"{sample.name}缺少指定的{step.detection_input}输入。")
        elif step.tool == "NumPy / SciPy" and sample.iq:
            inputs.append({"iq_file": sample.iq})
        elif step.tool == "TShark" and sample.capture:
            inputs.append({"capture_file": sample.capture})
    if not inputs and not missing:
        missing.append({"YOLO11n": "请提供 IQ 文件或 PNG 时频图。",
                        "NumPy / SciPy": "请提供 IQ 文件。",
                        "TShark": "请提供离线 PCAP、PCAPNG 或 CAP 文件。"}[step.tool])
    return inputs, missing


def choose_parameters(task, step, inputs, *, error=None, previous=None):
    """专业智能体根据注册表定义自动配置非文件参数。"""
    schema = TOOLS[step.tool].parameters.model_json_schema()
    fields = {key: value for key, value in schema["properties"].items() if key not in FILE_PARAMETERS}
    role_prompt = {
        GENERATION: "你负责 TorchSig 离线生成。提取调制方式、信噪比、样本数等明确要求。",
        ANALYSIS: "你负责离线信号和报文分析。使用已分派工具。未知采样率时留空，不能猜测。"
                  "若后续需要评价，检测可使用较低的置信度阈值，用户明确给出时优先遵守。"
                  "评价时只有用户明确列出了指标名称才填写 metrics，否则保留工具的全部默认指标。",
    }[step.agent]
    decision = decide(step.agent, role_prompt +
                      "仅提交工具允许的非文件参数，未指定项沿用工具默认值。"
                      "收到纠正请求时修正提取、类型或单位错误，不擅自更改用户明确要求。",
                      {"指令": task.request.instruction, "子任务": step.subtask,
                       "分派工具": step.tool, "参数定义": fields, "样本数量": len(inputs),
                       "用于评价": any(item.tool == "Detection Metrics" and step.step in item.depends_on
                                    for item in task.plan),
                       "校验错误": error, "上次参数": previous}, ToolDecision, task)
    if decision is None:
        raise ValueError(task.logs[-1].error or "无法获取工具参数。")
    if decision.tool != step.tool or TOOL_OWNER[decision.tool] != step.agent:
        raise ValueError("模型选择了未分派的工具。")
    if decision.parameters.keys() - fields.keys():
        raise ValueError("模型返回了未注册或受程序控制的参数。")
    return decision.parameters


def validated_parameters(task, step, parameters, files):
    try:
        model = TOOLS[step.tool].parameters.model_validate({**parameters, **files})
    except ValidationError as exc:
        raise ValueError(_failure_details(exc)) from exc
    if step.tool in ("NumPy / SciPy", "YOLO11n") and model.sample_rate_hz is not None:
        reference = files.get("iq_file") or files["input_file"]
        _, rate, _ = sample_context(reference, task=task.request)
        if rate and abs(model.sample_rate_hz - rate) > rate * 1e-9:
            raise ValueError(f"采样率与样本元数据不符（{rate:g} Hz）。")
    return model.model_dump(mode="json")


def invoke_tool(task, step, parameters, persist):
    """为实际调用创建 D 记录并关联步骤，完整结果仅在 D 清单和工具记录保存。"""
    if TOOL_OWNER.get(step.tool) != step.agent:
        raise ValueError("当前智能体没有调用该工具的权限。")
    request = ToolInput(task_id=new_task_id("D"), tool_name=step.tool, parameters=parameters)
    record("tool", request.task_id, {"status": "执行中", "request": request.model_dump()}, create=True)
    task.current_run = request.task_id
    persist(task)
    output = run_tool(request, task=task.request)
    output.plan_step = step.step
    record("tool", request.task_id, output)
    task.tool_calls.append(output.model_copy(update={"result": None}))
    task.current_run = None
    persist(task)
    return output


SUMMARY_FIELDS = {
    "TorchSig": ("sample_count", "signal_count", "parameters"),
    "YOLO11n": ("sample_id", "detection_count", "coordinate_system", "inference_ms"),
    "NumPy / SciPy": ("sample_count", "sample_rate_hz", "duration_s", "average_power", "peak_power"),
    "TShark": ("packet_count", "matched_count", "parse_status", "preview_count"),
    "Detection Metrics": ("sample_count", "truth_count", "tp", "fp", "fn", "metrics", "parameters"),
}


def summarize_calls(task):
    rows = []
    for call in task.tool_calls:
        tool = call.request.tool_name
        output = published_run(call.request.task_id) if call.status == "成功" else None
        result = (output.result or {}) if output else {}
        rows.append({"步骤": call.plan_step, "工具": tool, "运行": call.request.task_id,
                     "状态": call.status, "错误": call.error[:240] if call.error else None,
                     "结果": {key: result[key] for key in SUMMARY_FIELDS[tool] if key in result}})
    return rows


def log_agent(task, agent, message, error=None):
    task.logs.append(LogRecord(module=agent, message=message, error=error,
                               level="WARNING" if error else "INFO"))
