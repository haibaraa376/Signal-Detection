import json
from pathlib import Path
from shutil import copyfileobj
from uuid import uuid4

from pydantic import BaseModel

from src.schemas import DataReference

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
            paths = {
                "iq": iq,
                "image": directory / "images" / "val" / f"{iq.stem}.png",
                "labels": directory / "labels" / "val" / f"{iq.stem}.txt",
                "metadata": directory / "metadate" / f"{iq.stem}.json",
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
    """按文件主名合并导入的配套文件，重复类型保留为独立引用。"""
    groups = {}
    for index, (filename, stream) in enumerate(uploads, 1):
        name = Path(filename)
        field = FILE_FIELDS.get(name.suffix.lower())
        if field is None:
            raise ValueError("文件类型不受支持。")
        key = (name.stem, 0)
        while field in groups.get(key, {}):
            key = (key[0], key[1] + 1)
        groups.setdefault(key, {})[field] = store_upload(task_id, filename, stream, index)
    return [
        DataReference(name=f"{name} ({index + 1})" if index else name, **paths)
        for (name, index), paths in groups.items()
    ]


def save_output(task_id: str, output: BaseModel):
    """原子写入结构化输出，避免留下半写入的结果文件。"""
    directory = RESULTS / task_id
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "result.tmp"
    temporary.write_text(output.model_dump_json(indent=2), encoding="utf-8")
    temporary.replace(directory / "result.json")

