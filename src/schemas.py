from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, JsonValue

TaskKind = Literal["自动识别", "静态信号检测与分析", "协议数据分析", "离线信号生成与性能测试"]
TaskStatus = Literal["执行中", "解析完成", "已完成", "部分完成", "待补充信息", "失败"]
ToolStatus = Literal["成功", "失败", "未接入"]


class DataReference(BaseModel):
    """用于关联同一样本的本地文件引用。"""

    name: str
    iq: str | None = None
    image: str | None = None
    labels: str | None = None
    metadata: str | None = None
    capture: str | None = None


class TaskInput(BaseModel):
    """任务提交时的数据快照。"""

    task_id: str
    instruction: str
    task_type: TaskKind
    source: str
    data: list[DataReference] = Field(default_factory=list)


class TaskAnalysis(BaseModel):
    """模型从任务指令中提取的目标、参数及待确认项。"""

    task_type: TaskKind
    objective: str
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    missing_information: list[str] = Field(default_factory=list)


class PlanStep(BaseModel):
    """供后续调度流程使用的计划步骤。"""

    step: int
    subtask: str
    agent: str
    tool: str
    status: str
    depends_on: list[int] = Field(default_factory=list)
    source: Literal["任务附件", "生成样本"] = "任务附件"
    detection_input: Literal["自动", "IQ", "时频图"] = "自动"
    detail: str = ""


class ToolInput(BaseModel):
    """调试页面和后续智能体共享的工具请求。"""

    task_id: str
    tool_name: str
    parameters: dict[str, JsonValue]


class LogRecord(BaseModel):
    """统一记录时间、模块、级别及调用信息。"""

    timestamp: datetime = Field(default_factory=lambda: datetime.now().astimezone())
    module: str
    level: Literal["INFO", "WARNING", "ERROR"] = "INFO"
    message: str
    elapsed_ms: float | None = None
    tokens: dict[str, int] | None = None
    error: str | None = None


class ToolArtifact(BaseModel):
    """已发布的工具结果文件，可用于预览、下载或后续调用。"""

    path: str
    kind: Literal["iq", "spectrogram", "labels", "metadata", "detection_image", "predictions",
                  "evaluation", "protocol_analysis"]
    sample_id: str


class ToolOutput(BaseModel):
    """工具执行响应，携带原请求便于复现和审计。"""

    request: ToolInput
    status: ToolStatus
    result: dict[str, JsonValue] | None = None
    elapsed_ms: float
    error: str | None = None
    log: LogRecord
    artifacts: list[ToolArtifact] = Field(default_factory=list)
    plan_step: int | None = None


class TaskState(BaseModel):
    """任务状态，可直接序列化供后续共享状态使用。"""

    request: TaskInput
    status: TaskStatus = "执行中"
    analysis: TaskAnalysis | None = None
    plan: list[PlanStep] = Field(default_factory=list)
    tool_calls: list[ToolOutput] = Field(default_factory=list)
    final_result: dict[str, JsonValue] | None = None
    logs: list[LogRecord] = Field(default_factory=list)
    current_step: int | None = None
    current_agent: str | None = None
    current_tool: str | None = None
    current_run: str | None = None
    plan_changes: list[str] = Field(default_factory=list)

