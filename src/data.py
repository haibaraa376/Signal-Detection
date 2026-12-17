import json
import re
from math import isfinite
from pathlib import Path
from shutil import copyfileobj
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from src.schemas import DataReference, ToolArtifact, ToolOutput

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FILE_FIELDS = {
    ".npy": "iq", ".png": "image", ".txt": "labels", ".json": "metadata",
    ".pcap": "capture", ".pcapng": "capture", ".cap": "capture",
}
UPLOAD_TYPES = [suffix[1:] for suffix in FILE_FIELDS]


def project_path(path):
    """将项目内文件引用转换为可读取路径。"""
    return ROOT / path


def datasets():
    """按数据集、样本编号和验证集目录配对已有文件。"""
    groups = {}
    for directory in sorted((DATA / "iq").glob("*")):
        samples = []
        for iq in sorted(directory.glob("iq/*.npy")):
            metadata = directory / "metadata" / f"{iq.stem}.json"
            paths = {
                "iq": iq,
                "image": directory / "images" / "val" / f"{iq.stem}.png",
                "labels": directory / "labels" / "val" / f"{iq.stem}.txt",
                "metadata": metadata if metadata.is_file() else directory / "metadate" / f"{iq.stem}.json",
            }
            samples.append(DataReference(name=iq.stem, **{
                key: path.relative_to(ROOT).as_posix()
                for key, path in paths.items() if path.is_file()
            }))
        if samples:
            groups[directory.name] = samples
    captures = [
        DataReference(name=path.name, capture=path.relative_to(ROOT).as_posix())
        for path in sorted((DATA / "wifi").glob("*"))
        if path.is_file() and FILE_FIELDS.get(path.suffix.lower()) == "capture"
    ]
    if captures:
        groups["Wi-Fi 协议报文"] = captures
    return groups


def iq_paths():
    """为工具表单提供可直接选择的 IQ 文件。"""
    return [sample.iq for group in datasets().values() for sample in group if sample.iq]


def sample_rate_default():
    """读取现有任务集的采样率参考值。"""
    path = DATA / "task" / "M3_agent_test_tasks.json"
    try:
        return float(json.loads(path.read_text(encoding="utf-8-sig"))["defaults"]["fs_hz"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0


def new_task_id(prefix="T"):
    """为每次提交或工具调用分配独立目录。"""
    return f"{prefix}-{uuid4().hex}"


def tool_run_path(run_id: str):
    """仅允许在 results 下操作独立的工具运行目录。"""
    if not re.fullmatch(r"D-[a-f0-9]{32}", run_id):
        raise ValueError("工具运行编号无效。")
    directory = (RESULTS / run_id).resolve()
    if directory.parent != RESULTS.resolve() or directory.name != run_id:
        raise ValueError("工具运行目录无效。")
    return directory


def artifact(path: Path, kind, sample_id: str):
    return ToolArtifact(path=path.relative_to(ROOT).as_posix(), kind=kind, sample_id=sample_id)


def published_run(run_id: str):
    """结果 JSON 是发布清单，只有完整保存的成功结果可复用。"""
    try:
        directory = tool_run_path(run_id)
        manifest = (directory / "result.json").resolve()
        if manifest.parent != directory:
            return None
        output = ToolOutput.model_validate_json(manifest.read_bytes())
    except (OSError, ValueError, ValidationError):
        return None
    return output if output.status == "成功" and output.request.task_id == run_id else None


def _artifact_path(reference: str):
    try:
        absolute = (ROOT / reference).resolve()
        relative = absolute.relative_to(RESULTS.resolve())
    except (ValueError, OSError):
        return None
    if len(relative.parts) < 3 or relative.parts[1] != "outputs" or not absolute.is_file():
        return None
    return absolute, relative.parts[0]


def find_artifact(reference: str):
    """解析已发布的精确文件引用，并校验真实路径仍位于输出目录。"""
    location = _artifact_path(reference)
    if location is None:
        return None
    path, run_id = location
    output = published_run(run_id)
    if output:
        for item in output.artifacts:
            if item.path == reference:
                return path, item, output
    return None


def list_artifacts():
    """列出已完成的文件，不读取未发布的中间输出。"""
    for folder in sorted(RESULTS.glob("D-*/outputs")):
        output = published_run(folder.parent.name)
        if output:
            for item in output.artifacts:
                location = _artifact_path(item.path)
                if location and location[1] == folder.parent.name:
                    yield item, output


def _sample_geometry(metadata):
    """只采用明示的采样率和坐标映射，兼容旧数据的信号记录列表。"""
    if not isinstance(metadata, dict):
        return None, None
    parameters = metadata.get("parameters")
    rate = metadata.get("sample_rate_hz", parameters.get("sample_rate_hz") if isinstance(parameters, dict) else None)
    if not isinstance(rate, (int, float)) or isinstance(rate, bool) or not isfinite(rate) or rate <= 0:
        rate = None
    geometry = metadata.get("spectrogram")
    if (not isinstance(geometry, dict) or geometry.get("frequency_direction") != "high_to_low"
            or geometry.get("time_direction") != "left_to_right"
            or any(type(geometry.get(k)) is not int or geometry[k] <= 0
                   for k in ("sample_count", "time_axis_samples", "image_width", "image_height"))
            or geometry["time_axis_samples"] < geometry["sample_count"]):
        geometry = None
    return rate, geometry


def task_upload_path(task_id, reference):
    """解析已授权的任务附件，拒绝跨任务目录和符号链接越界。"""
    if not re.fullmatch(r"T-[a-f0-9]{32}", task_id):
        return None
    directory = RESULTS.resolve() / task_id / "uploads"
    path = project_path(reference).resolve()
    return path if path.parent == directory and path.is_file() else None


def sample_context(reference: str, seen=frozenset(), *, task=None):
    """按完整文件引用追溯原始样本，跨运行保留标签、采样率和成图信息。"""
    if reference in seen:
        return None, None, None
    published = find_artifact(reference)
    if published:
        _, file, output = published
        result = output.result or {}
        if output.request.tool_name == "TorchSig":
            for entry in result.get("samples", []):
                sample = DataReference.model_validate(entry["sample"])
                if file.path in (sample.iq, sample.image):
                    return sample, *_sample_geometry(result)
        elif output.request.tool_name == "YOLO11n":
            sample, _, _ = sample_context(result["input_file"], seen | {reference}, task=task)
            return sample, *_sample_geometry(result)
    groups = [task.data, *datasets().values()] if task else datasets().values()
    for group in groups:
        for sample in group:
            if reference not in (sample.iq, sample.image):
                continue
            if not sample.metadata:
                return sample, None, None
            path = project_path(sample.metadata).resolve()
            try:
                allowed = path.is_relative_to(DATA.resolve()) or (
                    task and task_upload_path(task.task_id, sample.metadata))
                metadata = json.loads(path.read_text(encoding="utf-8-sig")) if allowed else None
            except (OSError, ValueError):
                metadata = None
            return sample, *_sample_geometry(metadata)
    return None, None, None


def store_upload(task_id, name, stream, index):
    """使用序号和文件基名保存上传内容，防止路径穿越或同名覆盖。"""
    name = Path(name.replace(chr(92), "/")).name
    directory = RESULTS / task_id / "uploads"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{index:02d}_{name}"
    with path.open("xb") as file:
        stream.seek(0)
        copyfileobj(stream, file)
    return path.relative_to(ROOT).as_posix()


def store_attachments(task_id, uploads):
    """按主名配对附件，同名同类型冲突时保留文件并取消该组自动配对。"""
    groups = {}
    for index, (filename, stream) in enumerate(uploads, 1):
        name = Path(filename)
        field = FILE_FIELDS.get(name.suffix.lower())
        if field is None:
            raise ValueError("文件类型不受支持。")
        groups.setdefault(name.stem, []).append((field, store_upload(task_id, filename, stream, index)))
    samples = []
    for name, entries in groups.items():
        fields = dict(entries)
        if len(fields) == len(entries):
            samples.append(DataReference(name=name, **fields))
        else:
            samples.extend(DataReference(name=f"{name} ({index})", **{field: path})
                           for index, (field, path) in enumerate(entries, 1))
    return samples


def save_output(task_id: str, output: BaseModel):
    """原子写入结构化输出，避免留下半写入的结果文件。"""
    directory = RESULTS / task_id
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "result.tmp"
    temporary.write_text(output.model_dump_json(indent=2), encoding="utf-8")
    temporary.replace(directory / "result.json")

