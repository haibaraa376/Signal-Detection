import json
import os
from time import perf_counter

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from src.data import ROOT
from src.schemas import LogRecord, TaskAnalysis, TaskInput

load_dotenv(ROOT / ".env")


def model_name():
    return os.environ.get("LLM_MODEL") or "未配置模型"


def call_text(messages, *, json_output=False):
    """复用现有百炼连接配置，按需执行一次文本调用。"""
    llm = ChatOpenAI(
        model=os.environ["LLM_MODEL"],
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.environ["LLM_BASE_URL"],
        temperature=0,
        max_tokens=1024,
        timeout=60,
        max_retries=1,
        extra_body={"enable_thinking": False},
    )
    client = llm.bind(response_format={"type": "json_object"}) if json_output else llm
    response = client.invoke(messages)
    return response.content, response.usage_metadata


def structured_decision(role, prompt, context, schema, logs, *, format_retries):
    """校验结构化决策，记录每次实际 API 调用，避免保存第三方响应正文。"""
    messages = [
        ("system", f"{prompt}\n只返回符合该 JSON Schema 的对象："
         + json.dumps(schema.model_json_schema(), ensure_ascii=False)),
        ("human", json.dumps(context, ensure_ascii=False)),
    ]
    for attempt in range(format_retries + 1):
        started = perf_counter()
        tokens = None
        error = None
        retry = False
        decision = None
        problems = ""
        try:
            content, tokens = call_text(messages, json_output=True)
            try:
                decision = schema.model_validate_json(content)
            except ValidationError as exc:
                problems = "；".join(
                    f"{'.'.join(map(str, item['loc'])) or '根对象'} ({item['type']})"
                    for item in exc.errors(include_input=False)[:6]
                )[:300]
                error = "模型返回的 JSON 未通过结构校验。"
                retry = True
            except (ValueError, TypeError):
                error = "模型返回的 JSON 未通过结构校验。"
                retry = True
        except KeyError:
            error = "请检查 .env 中的模型配置。"
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            status = f"（HTTP {code}）" if isinstance(code, int) else ""
            error = f"{type(exc).__name__}{status}，请检查模型连接配置及网络。"
        logs.append(LogRecord(
            module="Qwen API", message=f"{role} · {'失败' if error else '成功'}",
            level="ERROR" if error else "INFO", error=error,
            elapsed_ms=round((perf_counter() - started) * 1000, 2),
            tokens={key: tokens[key] for key in ("input_tokens", "output_tokens", "total_tokens")
                    if key in tokens} if tokens else None,
        ))
        if not retry or attempt == format_retries:
            return decision
        messages.append(("human", "请修正校验问题并完整返回原任务的 JSON 决策。"
                         f"校验位置及类型为 {problems or '根对象格式无效'}。"))


def _task_prompt(task):
    # 模型只接收任务描述及附件类型，文件内容和本地路径保留在工作台。
    return [
        ("system", "你负责无线信号测试任务的意图解析。仅返回一个 JSON 对象，"
         "字段为 task_type、objective、parameters、missing_information。"
         "task_type 必须为 自动识别、静态信号检测与分析、协议数据分析、"
         "离线信号生成与性能测试 之一；如果用户选择自动识别则判断实际类型，"
         "否则沿用已选类型。objective 为字符串，parameters 为 JSON 对象，"
         "missing_information 为字符串数组。保留明确给出的数值和单位，"
         "缺失项列入 missing_information。只提取参数，不执行任务或生成分析结果。"),
        ("human", json.dumps({
            "instruction": task.instruction,
            "task_type": task.task_type,
            "source": task.source,
            "attachments": [list(ref.model_dump(exclude={"name"}, exclude_none=True))
                            for ref in task.data],
        }, ensure_ascii=False)),
    ]


def invoke_model(task: TaskInput | None = None):
    """任务提交返回结构化解析，连接测试返回实际 API 日志。"""
    started = perf_counter()
    action = "任务解析" if task else "连接测试"
    analysis = None
    tokens = None
    error = None
    try:
        messages = _task_prompt(task) if task else "请仅回复 OK。"
        content, tokens = call_text(messages, json_output=task is not None)
        if task:
            try:
                analysis = TaskAnalysis.model_validate_json(content)
            except (ValueError, TypeError):
                error = "API 已响应，但返回内容无法通过任务解析结构校验。"
        elif not content:
            error = "API 返回空响应。"
    except KeyError:
        error = "请检查 .env 中的 LLM_API_KEY、LLM_BASE_URL 和 LLM_MODEL。"
    except Exception as exc:
        # 避免把第三方异常的请求头、响应正文或完整 URL 写入界面和磁盘。
        status_code = getattr(exc, "status_code", None)
        status = f"（HTTP {status_code}）" if isinstance(status_code, int) else ""
        error = f"{type(exc).__name__}{status}，请检查模型连接配置及网络。"
    log = LogRecord(
        module="Qwen API", level="ERROR" if error else "INFO",
        message=f"{action}{'失败' if error else '成功'}",
        elapsed_ms=round((perf_counter() - started) * 1000, 2),
        tokens={key: tokens[key] for key in ("input_tokens", "output_tokens", "total_tokens")
                if key in tokens} if tokens else None,
        error=error,
    )
    return analysis, log

