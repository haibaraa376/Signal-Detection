"""本地单机任务图。每次专业步骤结束后返回评估调度节点。"""

from typing import TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from src.agents import (ANALYSIS, GENERATION, GRAPH_RECURSION_LIMIT, MAX_CALLS, MAX_REPLANS,
                        PARAMETER_RETRIES, RECOGNITION_NOTE, SUPERVISOR, TOOL_OWNER,
                        choose_parameters, initial_plan, invoke_tool, log_agent, review_plan,
                        step_inputs, summarize_calls, validated_parameters)
from src.data import project_path, published_run, sample_context, save_output
from src.records import get_record, record, unfinished_tasks
from src.schemas import PlanStep, TaskState


class WorkflowState(TypedDict, total=False):
    task: TaskState
    route: str
    recognition: bool
    focus: list[int]


def persist(task):
    record("task", task.request.task_id, task)


def append_steps(task, definitions):
    """按来源建立可追溯的依赖，禁止重复工具和循环依赖。"""
    added = []
    for item in definitions:
        source = "任务附件" if item.tool in ("TorchSig", "TShark") else item.source
        if any(step.tool == item.tool and step.source == source for step in task.plan):
            continue
        number = len(task.plan) + 1
        task.plan.append(PlanStep(step=number, subtask=item.subtask, tool=item.tool,
                                  agent=TOOL_OWNER[item.tool], status="待执行", source=source,
                                  detection_input=item.detection_input))
        added.append(number)
    for step in task.plan:
        if step.status != "待执行" and not step.detail.startswith("缺少同一数据来源"):
            continue
        predecessor = ("YOLO11n" if step.tool == "Detection Metrics"
                       else "TorchSig" if step.source == "生成样本" else None)
        if predecessor:
            step.depends_on = [item.step for item in task.plan if item.tool == predecessor
                               and (predecessor == "TorchSig" or item.source == step.source)]
            step.status = "待执行" if step.depends_on else "跳过"
            step.detail = "" if step.depends_on else f"缺少同一数据来源的 {predecessor} 前置步骤。"
    return added


def ready_steps(task):
    ready = []
    successful = {call.plan_step for call in task.tool_calls if call.status == "成功"}
    for step in task.plan:
        if step.status != "待执行":
            continue
        dependencies = [task.plan[index - 1] for index in step.depends_on]
        if any(item.status in ("待执行", "执行中") for item in dependencies):
            continue
        failed = [item.step for item in dependencies if item.step not in successful]
        if failed:
            step.status = "跳过"
            step.detail = "前置步骤未产生可用结果：" + "、".join(map(str, failed))
            continue
        ready.append(step.step)
    return ready


def supervisor(state):
    task = state["task"]
    task.current_agent = SUPERVISOR
    log_agent(task, SUPERVISOR, "复核计划" if task.analysis else "理解任务并制定计划")
    persist(task)
    update = {"task": task}
    chosen = None
    if task.analysis is None:
        decision = initial_plan(task)
        if decision is None:
            return {**update, "route": "finish"}
        task.analysis = decision.analysis
        if task.request.task_type != "自动识别":
            task.analysis.task_type = task.request.task_type
        update["recognition"] = decision.modulation_recognition
        append_steps(task, decision.steps)
        if decision.modulation_recognition:
            log_agent(task, SUPERVISOR, RECOGNITION_NOTE)
    else:
        ready = ready_steps(task)
        can_adjust = (len(task.plan_changes) < MAX_REPLANS and len(task.tool_calls) < MAX_CALLS
                      and any(step.status != "成功" for step in task.plan))
        review = review_plan(task, ready, summarize_calls(task), allow_changes=can_adjust)
        if review:
            if can_adjust and review.reason.strip():
                added = append_steps(task, review.additions)
                if added:
                    task.plan_changes.append(f"{review.reason}（新增步骤 {'、'.join(map(str, added))}）")
            chosen = review.next_step
            update["focus"] = review.focus
    ready = ready_steps(task)
    if not ready:
        persist(task)
        return {**update, "route": "finish"}
    step = task.plan[(chosen if chosen in ready else ready[0]) - 1]
    if len(task.tool_calls) >= MAX_CALLS:
        for pending in task.plan:
            if pending.status == "待执行":
                pending.status = "跳过"
                pending.detail = f"已达到单任务 {MAX_CALLS} 次工具调用上限。"
        persist(task)
        return {**update, "route": "finish"}
    step.status = "执行中"
    task.current_step = step.step
    task.current_agent = step.agent
    task.current_tool = step.tool
    log_agent(task, step.agent, f"开始步骤 {step.step} · {step.tool}")
    persist(task)
    return {**update, "route": "generate" if step.agent == GENERATION else "analyze"}


def execute_step(state, agent):
    task = state["task"]
    step = task.plan[task.current_step - 1]
    if step.agent != agent or TOOL_OWNER[step.tool] != agent:
        raise ValueError("步骤和智能体权限不匹配。")
    inputs, missing = step_inputs(task, step)
    errors = []
    parameters = None
    if not inputs:
        missing = missing or ["没有可配对的检测预测和真实标签。"]
    else:
        for attempt in range(PARAMETER_RETRIES + 1):
            try:
                parameters = choose_parameters(task, step, inputs,
                                               error=errors[-1] if errors else None, previous=parameters)
                batch = [validated_parameters(task, step, parameters, files) for files in inputs]
                errors.clear()
                break
            except ValueError as exc:
                errors.append(str(exc))
                if task.logs[-1].module == "Qwen API" and task.logs[-1].error:
                    break
        if not errors:
            for index, values in enumerate(batch):
                if len(task.tool_calls) >= MAX_CALLS:
                    errors.append(f"已达到 {MAX_CALLS} 次调用上限，剩余 {len(batch) - index} 个输入未处理。")
                    break
                references = inputs[index].values()
                paths = [path for value in references for path in (value if isinstance(value, list) else [value])]
                if any(not project_path(path).is_file() for path in paths):
                    missing.append("步骤所需文件已不存在，请重新导入或生成。")
                    continue
                if step.tool == "NumPy / SciPy" and values["sample_rate_hz"] is None:
                    _, rate, _ = sample_context(values["iq_file"], task=task.request)
                    if rate is None:
                        missing.append("IQ 文件缺少可信采样率，请在指令中填写或提供元数据。")
                        continue
                output = invoke_tool(task, step, values, persist)
                if output.status != "成功":
                    errors.append(f"{output.request.task_id} · {output.error}")
                if step.tool == "TShark" and (output.result or {}).get("parse_status") == "部分解析":
                    errors.extend(output.result.get("notes") or ["报文仅部分解析。"])
    step.status = "失败" if errors else "跳过" if missing else "成功"
    step.detail = "；".join(dict.fromkeys([*missing, *errors])) or "工具结果已保存。"
    log_agent(task, agent, f"步骤 {step.step} · {step.status}", step.detail if missing or errors else None)
    task.current_step = task.current_tool = task.current_run = None
    persist(task)
    return {"task": task}


def finish(state, *, error=None):
    task = state["task"]
    if error and task.current_run and task.current_step:
        settle_current_run(task, error)
    summaries = summarize_calls(task)
    completed = [row for row in summaries if row["状态"] == "成功" and row["结果"]]
    if error:
        log_agent(task, SUPERVISOR, "工作流中止", error)
        for step in task.plan:
            if step.status in ("执行中", "待执行"):
                step.status = "失败" if step.status == "执行中" else "跳过"
                step.detail = error
    unsuccessful = [step for step in task.plan if step.status != "成功"]
    missing = (task.analysis.missing_information if task.analysis and not task.plan else [])
    recognition = state.get("recognition", False)
    if completed:
        task.status = "部分完成" if unsuccessful or recognition or error else "已完成"
    elif error or not task.analysis or recognition or any(item.status == "失败" for item in unsuccessful):
        task.status = "失败"
    elif unsuccessful or missing:
        task.status = "待补充信息"
    else:
        task.status = "失败"
    focus = state.get("focus", [])
    completed.sort(key=lambda row: focus.index(row["步骤"]) if row["步骤"] in focus else len(focus))
    conclusion = [f"{row['工具']}已完成 {sum(item['工具'] == row['工具'] for item in completed)} 次运行。"
                  for row in completed]
    conclusion = list(dict.fromkeys(conclusion))
    for row in completed:
        item = row["结果"]
        if row["工具"] == "Detection Metrics":
            scores = "，".join(f"{name} {value:.4f}" if value is not None else f"{name} 不可用"
                              for name, value in item["metrics"].items())
            conclusion.append(f"对 {item['sample_count']} 个配对样本评价。"
                              f"TP {item['tp']}，FP {item['fp']}，FN {item['fn']}。{scores}")
        elif row["工具"] == "TorchSig":
            settings = item["parameters"]
            conclusion.append(f"已生成 {item['sample_count']} 个 {settings['modulation']} 样本，"
                              f"设定 SNR 为 {settings['snr_db']} dB。")
        elif row["工具"] == "YOLO11n":
            conclusion.append(f"{item['sample_id']}检测到 {item['detection_count']} 个宽带目标。")
        elif row["工具"] == "TShark":
            conclusion.append(f"报文解析状态为{item['parse_status']}，读取 {item['packet_count']} 帧，"
                              f"匹配 {item['matched_count']} 帧。")
        elif row["工具"] == "NumPy / SciPy":
            conclusion.append(f"分析了 {item['sample_count']} 个 IQ 采样点，"
                              f"时长 {item['duration_s']:.6g} 秒，平均功率 {item['average_power']:.6g} IQ 数值单位²。")
    conclusion.extend(f"步骤 {step.step}（{step.tool}）{step.status}。{step.detail}" for step in unsuccessful)
    conclusion.extend(missing)
    if recognition:
        conclusion.append(RECOGNITION_NOTE)
    if error:
        conclusion.append(error)
    if not task.analysis and not error:
        conclusion.append(next((log.error for log in reversed(task.logs) if log.error), "无法解析任务。"))
    task.final_result = {
        "conclusion": "\n".join(conclusion) or "没有可执行的专业步骤，请补充具体目标。",
        "runs": summaries,
    }
    task.current_step = task.current_agent = task.current_tool = task.current_run = None
    log_agent(task, SUPERVISOR, task.status)
    try:
        save_output(task.request.task_id, task)
    except OSError:
        log_agent(task, SUPERVISOR, "任务结果文件保存失败", "请检查结果目录。")
    persist(task)
    return {"task": task}


def build_graph():
    graph = StateGraph(WorkflowState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("generate", lambda state: execute_step(state, GENERATION))
    graph.add_node("analyze", lambda state: execute_step(state, ANALYSIS))
    graph.add_node("finish", finish)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", lambda state: state["route"],
                                {name: name for name in ("generate", "analyze", "finish")})
    graph.add_edge("generate", "supervisor")
    graph.add_edge("analyze", "supervisor")
    graph.add_edge("finish", END)
    return graph.compile()


GRAPH = build_graph()


def run_task(task):
    """后台入口。异常时保留已发布结果，并写入可轮询终态。"""
    try:
        GRAPH.invoke({"task": task}, config={"recursion_limit": GRAPH_RECURSION_LIMIT})
    except GraphRecursionError:
        finish({"task": task}, error="已达到工作流调度上限。")
    except Exception as exc:
        finish({"task": task}, error=f"工作流执行异常（{type(exc).__name__}）。")


def settle_current_run(task, error):
    """任务中断时补录已发布的运行，或为遗留的 D 记录写入终态。"""
    output = published_run(task.current_run)
    if output:
        output.plan_step = task.current_step
        record("tool", task.current_run, output)
        if all(call.request.task_id != task.current_run for call in task.tool_calls):
            task.tool_calls.append(output.model_copy(update={"result": None}))
    else:
        entry = get_record("tool", task.current_run)
        if entry and entry["status"] == "执行中":
            log_agent(task, task.current_tool or SUPERVISOR, "执行中断", error)
            record("tool", task.current_run, {**entry, "status": "失败", "error": error,
                                              "log": task.logs[-1].model_dump(mode="json")})


def recover_interrupted_tasks():
    """启动时结算上次退出遗留的任务。"""
    for payload in unfinished_tasks():
        finish({"task": TaskState.model_validate(payload)},
               error="上次服务退出时任务仍在执行，请重新提交未完成的工作。")
