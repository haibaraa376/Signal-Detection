from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator

from src.data import project_path
from src.schemas import LogRecord, ToolInput, ToolOutput

FFT_SIZES = (256, 512, 1024, 2048, 4096, 8192)


class GenerationParameters(BaseModel):
    modulation: Literal["BPSK", "QPSK", "16QAM"]
    sample_rate_hz: float = Field(gt=0, allow_inf_nan=False)
    num_samples: int = Field(ge=1)
    snr_db: float = Field(allow_inf_nan=False)
    signal_count: int = Field(ge=1)
    sample_count: int = Field(ge=1)
    seed: int = Field(ge=0)


class DetectionParameters(BaseModel):
    input_file: str = Field(min_length=1)
    weights: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    iou: float = Field(ge=0, le=1)
    device: Literal["cpu", "cuda:0"]


class IQParameters(BaseModel):
    iq_file: str = Field(min_length=1)
    sample_rate_hz: float = Field(gt=0, allow_inf_nan=False)
    fft_size: int = 2048
    analysis: Literal["时长与频谱", "时长", "频谱"]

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
    display_filter: str
    fields: list[str]


class MetricParameters(BaseModel):
    predictions: str = Field(min_length=1)
    labels: str = Field(min_length=1)
    metrics: list[Literal["Precision", "Recall", "F1", "mAP50", "mAP50-95", "推理耗时"]] = Field(min_length=1)


def load_iq(path):
    """读取一维复数 IQ 或双通道实数 IQ，禁用 pickle。"""
    try:
        samples = np.load(path, allow_pickle=False)
    except (OSError, TypeError, ValueError, EOFError) as exc:
        raise ValueError("无法读取 IQ 文件，请选择有效的 NPY 文件。") from exc
    if not isinstance(samples, np.ndarray):
        samples.close()
        raise ValueError("IQ 文件必须为 NPY 数组。")
    if samples.dtype.kind in "fiu" and samples.ndim == 2:
        if samples.shape[-1] != 2 and samples.shape[0] == 2:
            samples = samples.T
        if samples.shape[-1] == 2:
            samples = samples[:, 0].astype(np.float64) + 1j * samples[:, 1]
    if samples.ndim != 1 or not np.iscomplexobj(samples) or not samples.size:
        raise ValueError("IQ 文件须包含非空的一维复数或双通道实数数组。")
    if not np.isfinite(samples).all():
        raise ValueError("IQ 数据含有非有限数值。")
    return samples


def spectrum(samples, fft_size, sample_rate):
    """对前一帧 IQ 加窗后计算双边幅度谱，短帧补零。"""
    frame = samples[:fft_size]
    window = np.hanning(len(frame)) if len(frame) > 2 else np.ones(len(frame))
    amplitude = np.abs(np.fft.fftshift(np.fft.fft(frame * window, fft_size))) / window.sum()
    frequencies = np.fft.fftshift(np.fft.fftfreq(fft_size, d=1 / (sample_rate or 1)))
    magnitude = 20 * np.log10(np.maximum(amplitude, 1e-12))
    return frequencies, magnitude


def analyze_iq(parameters: IQParameters):
    """返回真实的采样点数、时长及可选双边频谱。"""
    samples = load_iq(project_path(parameters.iq_file))
    rate = parameters.sample_rate_hz
    result = {"sample_count": samples.size, "sample_rate_hz": rate}
    if parameters.analysis != "频谱":
        result["duration_s"] = samples.size / rate
    if parameters.analysis != "时长":
        frequencies, magnitude = spectrum(samples, parameters.fft_size, rate)
        result.update(fft_size=parameters.fft_size, frequency_hz=frequencies.tolist(),
                      magnitude_db=magnitude.tolist())
    return result


@dataclass(frozen=True)
class Tool:
    """注册工具分类、参数模型及实际处理函数。"""

    category: str
    parameters: type[BaseModel]
    handler: Callable | None = None


TOOLS = {
    "TorchSig": Tool("信号生成", GenerationParameters),
    "YOLO11n": Tool("信号检测", DetectionParameters),
    "NumPy / SciPy": Tool("信号特征分析", IQParameters, analyze_iq),
    "SpectrumFM": Tool("信号识别", RecognitionParameters),
    "TShark": Tool("协议分析", ProtocolParameters),
    "Detection Metrics": Tool("性能评价", MetricParameters),
}


def run_tool(request: ToolInput):
    """统一校验并调用注册工具，保留真实执行状态。"""
    started = perf_counter()
    tool = TOOLS.get(request.tool_name)
    result = None
    error = None
    status = "失败"
    try:
        if tool is None:
            raise ValueError("工具未注册。")
        params = tool.parameters.model_validate(request.parameters)
        if tool.handler is None:
            status = "未接入"
            error = "参数检查通过，第一阶段尚未接入该工具。"
        else:
            result = tool.handler(params)
            status = "成功"
    except ValidationError as exc:
        fields = "、".join(".".join(map(str, item["loc"])) for item in exc.errors())
        error = f"请检查必填参数及取值范围（{fields}）。"
    except (ValueError, OSError) as exc:
        error = str(exc)
    except Exception as exc:
        error = f"工具执行异常（{type(exc).__name__}）。"
    elapsed_ms = round((perf_counter() - started) * 1000, 2)
    log = LogRecord(module=request.tool_name, message=f"工具调用 · {status}",
                    level={"成功": "INFO", "失败": "ERROR", "未接入": "WARNING"}[status],
                    elapsed_ms=elapsed_ms, error=error)
    return ToolOutput(request=request, status=status, result=result,
                      elapsed_ms=elapsed_ms, error=error, log=log)

