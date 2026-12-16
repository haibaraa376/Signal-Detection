import csv
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

from src.data import artifact, project_path

_SUMMARY = ("frame.number", "frame.protocols", "_ws.col.protocol", "frame.encap_type",
            "frame.len", "frame.cap_len", "wlan.fc.type", "wlan.fc.subtype", "_ws.malformed")
_PREVIEW = ("frame.number", "frame.time_relative", "_ws.col.def_src", "_ws.col.def_dst",
            "frame.len", "_ws.col.protocol", "wlan.fc.type", "wlan.fc.subtype", "wlan.sa", "wlan.da")
_FRAME_TYPES = {"0": "管理帧", "1": "控制帧", "2": "数据帧", "3": "扩展帧"}


def _tshark_path():
    """优先使用配置，其次查找 PATH 和本机 Wireshark 目录。"""
    configured = os.getenv("TSHARK_PATH")
    if configured:
        path = Path(configured).expanduser()
        if path.is_file() and path.name.lower() in ("tshark.exe", "tshark"):
            return path.resolve()
        raise ValueError("TSHARK_PATH 无效，请指定本机 tshark.exe 的完整路径。")
    found = shutil.which("tshark")
    if found:
        return Path(found).resolve()
    for directory in (Path("D:/wireshark"), Path(os.getenv("ProgramFiles", "C:/Program Files")) / "Wireshark"):
        if (directory / "tshark.exe").is_file():
            return directory / "tshark.exe"
    raise ValueError("未找到 TShark，请安装官方 Wireshark 或配置 TSHARK_PATH。")


def _scan(executable, capture, fields, display_filter, handler, *, last_frame=None):
    """只允许固定的离线读盘选项，逐行消费字段结果以限制内存。"""
    args = [str(executable), "-n", "-r", str(capture), "-T", "fields",
            "-E", "separator=/t", "-E", "quote=d", "-E", "occurrence=f"]
    if display_filter:
        args.extend(("-Y", display_filter))
    if last_frame:
        args.extend(("-c", str(last_frame)))
    for field in fields:
        args.extend(("-e", field))
    with tempfile.TemporaryFile() as output:
        try:
            process = subprocess.run(args, stdout=output, stderr=subprocess.PIPE, timeout=25, check=False)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("TShark 离线解析超时，请缩小报文文件或简化显示过滤条件。") from exc
        output.seek(0)
        count = 0
        with io.TextIOWrapper(output, encoding="utf-8", errors="replace", newline="") as text:
            for values in csv.reader(text, delimiter="\t"):
                if values and values[0].isdigit():
                    handler(dict(zip(fields, values)))
                    count += 1
    message = process.stderr.decode("utf-8", errors="replace").strip()[:900]
    if process.returncode and not count:
        raise ValueError(f"TShark 无法解析：{message or '退出码 ' + str(process.returncode)}")
    return message, bool(process.returncode)


def _capture_format(capture):
    """识别文件头的容器格式，实际链路封装由 TShark 提取。"""
    with capture.open("rb") as stream:
        magic = stream.read(4)
    if magic == bytes.fromhex("0a0d0d0a"):
        return "PCAPNG"
    if magic.hex() in {"a1b2c3d4", "d4c3b2a1", "a1b23c4d", "4d3cb2a1"}:
        return "PCAP"
    return "其他（TShark 自动识别）"


def analyze_capture(parameters, output_dir):
    """统计完整文件及过滤结果，并提取有限条数的报文详情。"""
    started = perf_counter()
    executable = _tshark_path()
    capture = project_path(parameters.capture_file)
    if any(not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", field) for field in parameters.fields):
        raise ValueError("字段应为 TShark 字段名，例如 wlan.sa 或 ip.src。")
    requested = list(dict.fromkeys(parameters.fields))
    display_filter = parameters.display_filter.strip()
    encap, protocols, frame_types, frame_subtypes = Counter(), Counter(), Counter(), Counter()
    layers = set()
    file_count = matched = truncated = malformed = 0
    last_frame = None
    messages = []
    partial = False

    def collect(row):
        nonlocal matched, truncated, malformed, last_frame
        matched += 1
        protocols[row["_ws.col.protocol"] or "未知"] += 1
        layers.update(row["frame.protocols"].split(":"))
        if row["wlan.fc.type"]:
            kind = row["wlan.fc.type"]
            frame_types[_FRAME_TYPES.get(kind, kind)] += 1
            if row["wlan.fc.subtype"]:
                frame_subtypes[f'{kind}/{row["wlan.fc.subtype"]}'] += 1
        truncated += int(row["frame.cap_len"]) < int(row["frame.len"])
        malformed += bool(row["_ws.malformed"])
        if matched <= parameters.preview_limit:
            last_frame = int(row["frame.number"])

    def collect_file(row):
        nonlocal file_count
        file_count += 1
        if row["frame.encap_type"]:
            encap[row["frame.encap_type"]] += 1
        if not display_filter:
            collect(row)

    def scan(fields, condition, handler, stop=None):
        nonlocal partial
        message, failed = _scan(executable, capture, fields, condition, handler, last_frame=stop)
        partial |= failed
        if message and message not in messages:
            messages.append(message)

    scan(("frame.number", "frame.encap_type") if display_filter else _SUMMARY, "", collect_file)
    if display_filter:
        scan(_SUMMARY, display_filter, collect)

    packets = []
    shortened = 0
    if last_frame is not None or requested:
        # 无匹配报文时仍让 TShark 校验所选字段；此时最多读取一帧。
        preview_filter = display_filter if last_frame is not None else "frame.number == 0"
        def preview(row):
            nonlocal shortened
            values = {}
            for key, value in row.items():
                if key in requested or key.startswith("wlan."):
                    if len(value) > 256:
                        value = value[:256] + "…"
                        shortened += 1
                    values[key] = value or None
            packets.append({
                "number": int(row["frame.number"]), "time_s": row["frame.time_relative"] or None,
                "source": row["_ws.col.def_src"] or None, "destination": row["_ws.col.def_dst"] or None,
                "length": int(row["frame.len"]), "protocol": row["_ws.col.protocol"] or None,
                "fields": values,
            })
        scan(tuple(dict.fromkeys((*_PREVIEW, *requested))), preview_filter, preview, last_frame or 1)
    if matched and "wlan" not in layers:
        messages.append("匹配报文中未观察到 802.11 层；Wi-Fi 字段可能为空。")
    if truncated or malformed:
        messages.append("发现抓包截断或解码异常；字段按实际可解码内容返回。")
    if not matched:
        messages.append("没有匹配报文。")
    if shortened:
        messages.append(f"预览中有 {shortened} 个长字段仅显示前 256 个字符。")
    result = {
        "capture_file": parameters.capture_file, "capture_format": _capture_format(capture),
        "parse_status": "部分解析" if partial else "已解析",
        "encapsulation_counts": dict(encap), "protocols": sorted(layers - {""}),
        "packet_count": file_count, "matched_count": matched, "preview_count": len(packets),
        "preview_limit": parameters.preview_limit, "statistics_scope": "过滤后全量可读报文" if display_filter else "文件全量可读报文",
        "protocol_counts": dict(protocols), "frame_type_counts": dict(frame_types),
        "frame_subtype_counts": dict(frame_subtypes), "truncated_count": truncated, "malformed_count": malformed,
        "display_filter": display_filter, "requested_fields": requested, "packets": packets, "notes": messages,
        "analysis_elapsed_ms": round((perf_counter() - started) * 1000, 2),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report = output_dir / "protocol_analysis.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result, [artifact(report, "protocol_analysis", capture.stem)]

