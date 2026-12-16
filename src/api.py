import json
import re
from pathlib import Path
from math import isfinite
from typing import Annotated, Literal, get_args

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, JsonValue

from src.data import (DATA, FILE_FIELDS, RESULTS, datasets, find_artifact, list_artifacts, new_task_id,
                      project_path, published_run, sample_rate_default, save_output, store_attachments,
                      store_upload)
from src.llm import invoke_model, model_name
from src.preview import iq_preview
from src.records import get_record, recent, record
from src.schemas import DataReference, LogRecord, TaskInput, TaskKind, TaskState, ToolInput
from src.tools import FFT_SIZES, TOOLS, run_tool, validate_tool_files

router = APIRouter(prefix="/api")
SOURCE = Literal["已有测试数据", "文件导入", "运行时生成"]
SAMPLE_FIELD = Literal["iq", "image", "labels", "metadata", "capture"]
MAX_UPLOAD_BYTES = 200 * 1024 * 1024


class TaskSubmission(BaseModel):
    """客户端只提供已有样本标识或服务端分配的上传编号。"""

    instruction: str = Field(min_length=1, max_length=12000)
    task_type: TaskKind
    source: SOURCE
    dataset: str | None = None
    sample: str | None = None
    upload_id: str | None = None


class ToolSubmission(BaseModel):
    tool_name: str
    parameters: dict[str, JsonValue]
    upload_id: str | None = None


def _known_sample(dataset, sample):
    match = next((ref for ref in datasets().get(dataset, []) if ref.name == sample), None)
    if match is None:
        raise HTTPException(404, "样本不存在。")
    return match


def _upload_batch(upload_id, purpose):
    batch = get_record("upload", upload_id)
    if not batch or batch["purpose"] != purpose:
        raise HTTPException(404, "上传批次不存在。")
    return batch


def _reference(dataset, sample, upload_id, index):
    if upload_id is None:
        return _known_sample(dataset, sample)
    refs = _upload_batch(upload_id, "task")["samples"]
    if index >= len(refs):
        raise HTTPException(404, "上传样本不存在。")
    return DataReference.model_validate(refs[index])


def _checked_path(reference):
    """仅访问数据目录或本服务保存的结果目录，拒绝越界和不存在的文件。"""
    path = project_path(reference).resolve()
    if not path.is_file() or not any(path.is_relative_to(base.resolve()) for base in (DATA, RESULTS)):
        raise HTTPException(404, "文件不存在。")
    return path


@router.get("/config")
def configuration():
    return {"model": model_name(), "task_types": get_args(TaskKind), "sources": get_args(SOURCE),
            "sample_rate_hz": sample_rate_default(), "accept": list(FILE_FIELDS)}


@router.post("/model/test")
def test_connection():
    _, log = invoke_model()
    record("connection", new_task_id("C"), log, create=True)
    return log


@router.get("/datasets")
def list_datasets():
    """返回服务器已配对的样本，供两页选择。"""
    return datasets()


@router.post("/uploads", status_code=201)
def upload_files(files: Annotated[list[UploadFile], File()],
                 purpose: Literal["task", "tool"] = "task"):
    """先校验整批文件，再以对应的任务或调试编号保存。"""
    allowed = set(FILE_FIELDS) | ({".csv"} if purpose == "tool" else set())
    if not 1 <= len(files) <= 32:
        raise HTTPException(422, "每批请选择 1 至 32 个文件。")
    items = []
    for file in files:
        name = Path((file.filename or "").replace(chr(92), "/")).name
        if Path(name).suffix.lower() not in allowed or ":" in name or len(name) > 180:
            raise HTTPException(422, "存在不支持的文件名或文件格式。")
        if not file.size or file.size > MAX_UPLOAD_BYTES:
            raise HTTPException(422, "上传文件必须非空且不超过 200 MB。")
        items.append((name, file.file))
    upload_id = new_task_id("T" if purpose == "task" else "D")
    batch = {"id": upload_id, "purpose": purpose, "samples": [], "files": []}
    try:
        if purpose == "task":
            batch["samples"] = [ref.model_dump() for ref in store_attachments(upload_id, items)]
        else:
            batch["files"] = [
                store_upload(upload_id, name, stream, index)
                for index, (name, stream) in enumerate(items, 1)
            ]
    except OSError as exc:
        raise HTTPException(500, "上传文件保存失败，请检查结果目录。") from exc
    record("upload", upload_id, batch, create=True)
    return batch


@router.get("/samples/detail")
def sample_detail(dataset: str | None = None, sample: str | None = None,
                  upload_id: str | None = None, index: int = Query(0, ge=0)):
    ref = _reference(dataset, sample, upload_id, index)
    details = {"sample": ref, "metadata": None, "labels": None, "warnings": []}
    for field in ("metadata", "labels"):
        name = getattr(ref, field)
        if name:
            try:
                path = _checked_path(name)
                if path.stat().st_size > 2 * 1024 * 1024:
                    raise ValueError("预览文件过大")
                content = path.read_text(encoding="utf-8-sig")
                if field == "metadata":
                    # JSON 原文仍可下载，预览必须符合浏览器的 JSON 数值范围。
                    value = json.loads(content)
                    json.dumps(value, allow_nan=False)
                    details[field] = value
                else:
                    details[field] = content
            except (HTTPException, OSError, ValueError):
                label = "元数据" if field == "metadata" else "标签"
                details["warnings"].append(f"无法预览{label}，可下载原文件。")
    return details


@router.get("/samples/file")
def sample_file(field: SAMPLE_FIELD, dataset: str | None = None, sample: str | None = None,
                upload_id: str | None = None, index: int = Query(0, ge=0)):
    reference = getattr(_reference(dataset, sample, upload_id, index), field)
    if reference is None:
        raise HTTPException(404, "此样本没有该文件。")
    path = _checked_path(reference)
    if field == "image":
        return FileResponse(path, media_type="image/png")
    return FileResponse(path, media_type="application/octet-stream", filename=path.name)


@router.get("/samples/iq")
def sample_iq(dataset: str | None = None, sample: str | None = None,
              upload_id: str | None = None, index: int = Query(0, ge=0),
              sample_rate: float = Query(0, ge=0, le=1e12)):
    ref = _reference(dataset, sample, upload_id, index)
    if ref.iq is None:
        raise HTTPException(404, "此样本没有 IQ 文件。")
    if not isfinite(sample_rate) or (sample_rate and sample_rate < 1e-9):
        raise HTTPException(422, "请输入有效的采样率。")
    try:
        return iq_preview(_checked_path(ref.iq), sample_rate, compute_spectrogram=not ref.image)
    except (OSError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/tasks", status_code=201)
def submit_task(body: TaskSubmission):
    """登记任务和提交日志，调用现有模型解析，保存最终状态及文件。"""
    instruction = body.instruction.strip()
    if not instruction:
        raise HTTPException(422, "请输入任务指令。")
    task_id = new_task_id()
    data = []
    if body.source == "已有测试数据":
        data = [_known_sample(body.dataset, body.sample)]
    if body.source == "文件导入":
        batch = _upload_batch(body.upload_id, "task")
        task_id, data = batch["id"], batch["samples"]
    state = TaskState(request=TaskInput(task_id=task_id, instruction=instruction,
                                       task_type=body.task_type, source=body.source, data=data))
    state.logs.append(LogRecord(module="智能分析", message="已提交任务"))
    if not record("task", task_id, state, create=True):
        raise HTTPException(409, "同一批附件已提交任务，请重新选择附件。")
    state.analysis, log = invoke_model(state.request)
    state.logs.append(log)
    state.status = "解析完成" if state.analysis else "失败"
    try:
        save_output(task_id, state)
    except OSError:
        state.logs.append(LogRecord(module="结果保存", level="ERROR", message="任务记录保存失败"))
    record("task", task_id, state)
    return state


@router.get("/tasks/{task_id}")
def task_status(task_id: str):
    state = get_record("task", task_id)
    if state is None:
        raise HTTPException(404, "任务不存在。")
    return state


@router.get("/tools")
def tool_catalog():
    """直接公开注册工具的 Pydantic 参数定义与接入状态。"""
    return [{"name": name, "category": tool.category, "available": tool.handler is not None,
             "schema": tool.parameters.model_json_schema(),
             "choices": {"fft_size": FFT_SIZES} if name == "NumPy / SciPy" else {}}
            for name, tool in TOOLS.items()]


@router.post("/tools/run", status_code=201)
def execute_tool(body: ToolSubmission):
    """校验文件引用后通过现有统一工具接口运行。"""
    tool = TOOLS.get(body.tool_name)
    if tool is None:
        raise HTTPException(404, "工具未注册。")
    run_id = new_task_id("D")
    uploads = []
    if body.upload_id:
        batch = _upload_batch(body.upload_id, "tool")
        run_id = batch["id"]
        uploads = batch["files"]
    request = ToolInput(task_id=run_id, tool_name=body.tool_name, parameters=body.parameters)
    try:
        validate_tool_files(request, tool.parameters.model_fields, uploads)
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    if not record("tool", run_id, {"status": "执行中", "request": request.model_dump()}, create=True):
        raise HTTPException(409, "同一批附件已运行工具，请重新上传。")
    output = run_tool(request, uploaded_files=uploads)
    record("tool", run_id, output)
    return output


@router.get("/tools/files")
def available_tool_files():
    """输出已发布的结果引用，供工具参数选择使用。"""
    return [{**file.model_dump(), "run_id": output.request.task_id, "tool_name": output.request.tool_name}
            for file, output in list_artifacts()]


@router.get("/tools/artifact")
def serve_tool_artifact(path: str, download: bool = False):
    """仅提供成功运行清单中的文件；IQ 等二进制数据默认下载。"""
    located = find_artifact(path)
    if located is None:
        raise HTTPException(404, "工具输出文件不存在或尚未发布。")
    file, manifest, _ = located
    media_type = {".png": "image/png", ".json": "application/json", ".txt": "text/plain"}.get(
        file.suffix.lower(), "application/octet-stream")
    attachment = download or manifest.kind == "iq"
    return FileResponse(file, media_type=media_type, filename=file.name if attachment else None)


@router.get("/logs")
def execution_logs(operation_id: str | None = None):
    if operation_id is None:
        return list(reversed(recent("connection")))
    task = get_record("task", operation_id)
    if task:
        return task["logs"] + [call["log"] for call in task["tool_calls"]]
    tool = get_record("tool", operation_id)
    if tool:
        logs = [tool["log"]] if "log" in tool else []
        storage_error = get_record("storage", operation_id)
        return [*logs, storage_error] if storage_error else logs
    direct_run = published_run(operation_id)
    if direct_run:
        return [direct_run.log]
    raise HTTPException(404, "运行记录不存在。")


@router.get("/results/{operation_id}")
def download_result(operation_id: str):
    if not re.fullmatch(r"[TD]-[a-f0-9]{32}", operation_id):
        raise HTTPException(404, "结果文件不存在。")
    if not (get_record("task", operation_id) or get_record("tool", operation_id) or published_run(operation_id)):
        raise HTTPException(404, "结果文件不存在。")
    path = _checked_path(RESULTS / operation_id / "result.json")
    return FileResponse(path, media_type="application/json", filename=f"{operation_id}.json")

