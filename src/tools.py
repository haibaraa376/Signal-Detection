from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from src.data import DATA, datasets, find_artifact, project_path, save_output, task_upload_path, tool_run_path
from src.detection_metrics import METRICS, evaluate_detections, references
from src.protocol_analysis import analyze_capture
from src.schemas import LogRecord, ToolInput, ToolOutput
from src.signal_detection import WEIGHT_NAME, detect_signals
from src.signal_generation import generate_signals
from src.signal_processing import analyze_iq

FFT_SIZES = (256, 512, 1024, 2048, 4096, 8192)
FILE_PARAMETERS = {
    "input_file": {".npy", ".png"}, "iq_file": {".npy"},
    "capture_file": {".pcap", ".pcapng", ".cap"},
    "labels": {".txt"}, "predictions": {".json"},
}
ARTIFACT_KINDS = {
    "input_file": {"iq", "spectrogram"}, "iq_file": {"iq"},
    "labels": {"labels"}, "predictions": {"predictions"}, "capture_file": set(),
}
PARAMETER_LABELS = {
    "iq_file": "IQ 文件", "input_file": "输入文件", "sample_rate_hz": "采样率",
    "fft_size": "FFT 大小", "analysis": "分析类型", "confidence": "置信度阈值",
    "iou": "NMS IoU 阈值", "device": "推理设备", "weights": "宽带模型权重",
    "modulation": "调制类型", "num_samples": "采样点数", "signal_count": "每样本信号数量",
    "sample_count": "生成样本数量", "snr_db": "SNR", "seed": "随机种子",
    "predictions": "预测结果", "labels": "真实标签", "evaluation_iou": "评价 IoU",
    "evaluation_confidence": "评价置信度", "metrics": "评价指标",
    "capture_file": "报文文件", "display_filter": "显示过滤条件", "fields": "提取字段",
    "preview_limit": "预览数量",
}


class GenerationParameters(BaseModel):
    """TorchSig 离线宽带生成配置。"""

    modulation: Literal["BPSK", "QPSK", "16QAM"] = "BPSK"
    sample_rate_hz: float = Field(10_000_000, ge=1, le=1e12, allow_inf_nan=False)
    num_samples: int = Field(262144, ge=512, le=2**22)
    snr_db: float = Field(10.0, allow_inf_nan=False)
    signal_count: int = Field(1, ge=1, le=32)
    sample_count: int = Field(1, ge=1, le=64)
    seed: int = Field(0, ge=0, le=2**32 - 1)

    @model_validator(mode="after")
    def check_total_points(self):
        if self.num_samples * self.sample_count > 2**25:
            raise ValueError("单次生成的 IQ 总采样点数不能超过 33554432。")
        return self


class DetectionParameters(BaseModel):
    input_file: str = Field(min_length=1)
    weights: Literal["yolo11n_wideband_v1.0.0.pt"] = WEIGHT_NAME
    confidence: float = Field(0.25, ge=0, le=1, allow_inf_nan=False)
    iou: float = Field(0.45, ge=0, le=1, allow_inf_nan=False)
    device: Literal["cpu", "cuda:0"] = "cpu"
    sample_rate_hz: float | None = Field(None, ge=1e-9, le=1e12, allow_inf_nan=False)


class IQParameters(BaseModel):
    iq_file: str = Field(min_length=1)
    sample_rate_hz: float | None = Field(None, ge=1e-9, le=1e12, allow_inf_nan=False)
    fft_size: int = 2048
    analysis: Literal["完整分析", "时长与频谱", "时长", "频谱", "时域", "时频", "基础特征"] = "完整分析"

    @field_validator("fft_size")
    @classmethod
    def check_fft_size(cls, value):
        if value not in FFT_SIZES:
            raise ValueError("FFT 大小不受支持。")
        return value


class RecognitionParameters(BaseModel):
    iq_file: str = Field(min_length=1)
    model: str = Field(min_length=1)
    analysis: Literal["信号分类", "调制识别"]


class ProtocolParameters(BaseModel):
    capture_file: str = Field(min_length=1)
    display_filter: str = Field("", max_length=2048)
    fields: list[str] = Field(default_factory=list, max_length=24)
    preview_limit: int = Field(50, ge=1, le=250)


class MetricParameters(BaseModel):
    predictions: str | list[str]
    labels: str | list[str] = Field(default_factory=list)
    evaluation_iou: float = Field(0.5, gt=0, le=1, allow_inf_nan=False)
    evaluation_confidence: float = Field(0.25, ge=0, le=1, allow_inf_nan=False)
    metrics: list[Literal["Precision", "Recall", "F1", "mAP50", "mAP50-95", "推理耗时"]] = Field(
        default_factory=lambda: list(METRICS), min_length=1)

    @field_validator("predictions")
    @classmethod
    def check_predictions(cls, value):
        if not references(value) or not all(ref.strip() for ref in references(value)):
            raise ValueError("请选择至少一个预测结果。")
        return value


@dataclass(frozen=True)
class Tool:
    """注册工具分类、参数模型及实际处理函数。"""

    category: str
    parameters: type[BaseModel]
    handler: Callable | None = None


TOOLS = {
    "TorchSig": Tool("信号生成", GenerationParameters, generate_signals),
    "YOLO11n": Tool("信号检测", DetectionParameters, detect_signals),
    "NumPy / SciPy": Tool("信号特征分析", IQParameters, analyze_iq),
    "SpectrumFM": Tool("信号识别", RecognitionParameters),
    "TShark": Tool("协议分析", ProtocolParameters, analyze_capture),
    "Detection Metrics": Tool("性能评价", MetricParameters, evaluate_detections),
}


def validate_tool_files(request, fields, uploaded_files=(), *, task=None):
    """执行前检查文件白名单，静态文件不能借用模型目录或越界路径。"""
    static = {value for refs in datasets().values() for ref in refs
              for value in ref.model_dump(exclude={"name"}, exclude_none=True).values()}
    upload_dir = (tool_run_path(request.task_id) / "uploads").resolve()
    task_refs = {value for ref in task.data
                 for value in ref.model_dump(exclude={"name"}, exclude_none=True).values()} if task else set()
    for field in FILE_PARAMETERS.keys() & fields.keys():
        value = request.parameters.get(field)
        entries = value if field in ("labels", "predictions") and isinstance(value, list) else [value]
        label = PARAMETER_LABELS.get(field, field)
        for reference in entries:
            if reference is None or reference == "":
                continue
            if not isinstance(reference, str) or Path(reference).suffix.lower() not in FILE_PARAMETERS[field]:
                raise ValueError(f"{label}的文件类型或引用无效。")
            path = project_path(reference).resolve()
            if not path.is_file():
                raise ValueError(f"{label}不存在，请重新选择。")
            if reference in static and path.is_relative_to(DATA.resolve()):
                continue
            if (reference in uploaded_files and path.parent == upload_dir
                    and upload_dir.parent == tool_run_path(request.task_id)):
                continue
            if reference in task_refs and task_upload_path(task.task_id, reference):
                continue
            published = find_artifact(reference)
            if published and published[1].kind in ARTIFACT_KINDS[field]:
                continue
            raise ValueError(f"{label}未包含在允许的数据、上传文件或已发布的工具输出中。")


def _failure_details(exc):
    fields = []
    details = []
    for item in exc.errors(include_input=False):
        if item["loc"]:
            key = str(item["loc"][0])
            label = PARAMETER_LABELS.get(key, key)
            if label not in fields:
                fields.append(label)
        elif item.get("ctx", {}).get("error"):
            details.append(str(item["ctx"]["error"]))
    return "；".join(details) if details else f"请检查必填参数及取值范围（{'、'.join(fields)}）。"


def _response(request, started, status, result=None, files=(), error=None):
    elapsed_ms = round((perf_counter() - started) * 1000, 2)
    log = LogRecord(module=request.tool_name, message=f"工具调用 · {status}",
                    level={"成功": "INFO", "失败": "ERROR", "未接入": "WARNING"}[status],
                    elapsed_ms=elapsed_ms, error=error)
    return ToolOutput(request=request, status=status, result=result, artifacts=list(files),
                      elapsed_ms=elapsed_ms, error=error, log=log)


def run_tool(request: ToolInput, *, uploaded_files=(), task=None):
    """校验、独立执行并保存统一结果，成功清单发布后文件才可复用。"""
    started = perf_counter()
    try:
        directory = tool_run_path(request.task_id)
        directory.mkdir(parents=True, exist_ok=True)
        lock = directory / ".running"
        with lock.open("x"):
            pass
    except FileExistsError:
        return _response(request, started, "失败", error="此工具运行编号正在使用。")
    except (ValueError, OSError) as exc:
        return _response(request, started, "失败", error=f"无法创建工具运行目录：{exc}")
    try:
        if (directory / "result.json").exists():
            return _response(request, started, "失败", error="此工具运行编号已使用。")
        try:
            tool = TOOLS.get(request.tool_name)
            if tool is None:
                raise ValueError("工具未注册。")
            params = tool.parameters.model_validate(request.parameters)
            validate_tool_files(request, tool.parameters.model_fields, uploaded_files, task=task)
            if tool.handler is None:
                output = _response(request, started, "未接入", error="参数检查通过，该工具尚未接入。")
            else:
                context = {"task": task} if request.tool_name in {
                    "NumPy / SciPy", "YOLO11n", "Detection Metrics"} else {}
                result, files = tool.handler(params, directory / "outputs", **context)
                output = _response(request, started, "成功", result, files)
        except ValidationError as exc:
            output = _response(request, started, "失败", error=_failure_details(exc))
        except (ValueError, OSError) as exc:
            output = _response(request, started, "失败", error=str(exc))
        except Exception as exc:
            output = _response(request, started, "失败", error=f"工具执行异常（{type(exc).__name__}）：{exc}")
        try:
            save_output(request.task_id, output)
        except (OSError, ValueError):
            original = f" 原执行信息：{output.error}" if output.error else ""
            return _response(request, started, "失败", error="工具结果保存失败。" + original)
        return output
    finally:
        lock.unlink(missing_ok=True)

