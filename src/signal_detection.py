import json
from functools import lru_cache
from threading import Lock
from time import perf_counter

import numpy as np

from src.data import DATA, artifact, find_artifact, project_path
from src.signal_processing import MODEL_IMAGE_SIZE, load_iq, model_spectrogram, write_png

WEIGHT_NAME = "yolo11n_wideband_v1.0.0.pt"
_MODEL_LOCK = Lock()


@lru_cache(maxsize=2)
def _load_model(path, _mtime, device):
    """每个设备复用已加载权重，预加载至相应设备。"""
    import torch
    from ultralytics import YOLO

    if device == "cuda:0" and not torch.cuda.is_available():
        raise ValueError("当前环境无法使用 CUDA，请选择 cpu。")
    model = YOLO(str(path), task="detect")
    if set(model.names) != {0}:
        raise ValueError("权重类别与单类别宽带检测模型不一致。")
    model.to(device)
    return model


def _weight_path(weights):
    models = (DATA / "models").resolve()
    weight = (models / WEIGHT_NAME).resolve()
    if weights != WEIGHT_NAME or weight.parent != models or not models.is_relative_to(DATA.resolve()):
        raise ValueError("请选择受控的本地宽带权重。")
    if not weight.is_file():
        raise ValueError(f"宽带权重缺失，请将 {WEIGHT_NAME} 放入 data/models。")
    return weight


def _source_context(reference):
    """仅从发布清单取得已有工具输出的坐标映射和采样率。"""
    published = find_artifact(reference)
    if published is None:
        return None, None, None
    _, file, output = published
    result = output.result or {}
    if output.request.tool_name == "TorchSig":
        rate = result["parameters"]["sample_rate_hz"]
    else:
        rate = result.get("sample_rate_hz")
    return file.sample_id, rate, result.get("spectrogram")


def _coordinates(box, rate, mapping):
    """转换模型输入图坐标，频率仅表示相对基带，框边界为估算值。"""
    if not rate or not mapping:
        return {}
    left, top, right, bottom = box
    duration = mapping["sample_count"] / rate
    axis_duration = mapping["time_axis_samples"] / rate
    start, stop = left * axis_duration, min(right * axis_duration, duration)
    f_low, f_high = (0.5 - bottom) * rate, (0.5 - top) * rate
    return {"time_range_s": [start, stop] if start < stop else None,
            "baseband_frequency_range_hz": [f_low, f_high], "bandwidth_hz": f_high - f_low}


def detect_signals(parameters, output_dir):
    """使用 Ultralytics 运行离线单类检测并保存检测图及预测清单。"""
    import cv2

    weight = _weight_path(parameters.weights)
    source = project_path(parameters.input_file)
    sample_id, known_rate, mapping = _source_context(parameters.input_file)
    sample_id = sample_id or source.stem
    rate = parameters.sample_rate_hz
    is_iq = source.suffix.lower() == ".npy"
    if is_iq:
        if rate and known_rate and not np.isclose(rate, known_rate, rtol=1e-9, atol=0):
            raise ValueError(f"输入采样率与样本元数据不符（{known_rate:g} Hz）。")
        rate = rate or known_rate
        image, mapping = model_spectrogram(load_iq(source))
    else:
        image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("无法解码输入 PNG 时频图。")
        rate = known_rate if mapping else None
    try:
        # predictor 保存设备和参数状态，避免多个请求交叉修改。
        with _MODEL_LOCK:
            model = _load_model(weight, weight.stat().st_mtime_ns, parameters.device)
            started = perf_counter()
            prediction = model.predict(image, imgsz=MODEL_IMAGE_SIZE, conf=parameters.confidence,
                                       iou=parameters.iou, device=parameters.device, save=False,
                                       verbose=False)[0]
            predict_ms = round((perf_counter() - started) * 1000, 2)
    except ValueError:
        raise
    except (OSError, RuntimeError, ImportError, AttributeError, TypeError) as exc:
        raise ValueError(f"宽带模型加载或推理失败（{type(exc).__name__}）：{exc}") from exc

    boxes = []
    for item in prediction.boxes.cpu():
        normalized = item.xyxyn[0].tolist()
        boxes.append({
            "class_id": int(item.cls.item()), "confidence": float(item.conf.item()),
            "xyxy_pixels": item.xyxy[0].tolist(), "xyxy_normalized": normalized,
            "xywh_normalized": item.xywhn[0].tolist(), **_coordinates(normalized, rate, mapping),
        })
    inference_ms = round(float(prediction.speed["inference"]), 3)
    output_dir.mkdir(parents=True, exist_ok=True)
    marked = output_dir / "detections.png"
    write_png(marked, prediction.plot(labels=False, conf=False))
    files = [artifact(marked, "detection_image", sample_id)]
    if is_iq:
        model_input = output_dir / "model_input.png"
        write_png(model_input, image)
        files.append(artifact(model_input, "spectrogram", sample_id))
    result = {
        "model": WEIGHT_NAME, "sample_id": sample_id, "input_file": parameters.input_file,
        "input_kind": "iq" if is_iq else "image", "device": parameters.device,
        "image_width": image.shape[1], "image_height": image.shape[0],
        "detection_count": len(boxes), "detections": boxes,
        "inference_ms": inference_ms, "predict_elapsed_ms": predict_ms,
        "sample_rate_hz": rate, "spectrogram": mapping,
        "coordinate_system": "relative_baseband" if rate and mapping else "image_only",
        "detection_image": files[0].path,
    }
    predictions = output_dir / "predictions.json"
    predictions.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    files.append(artifact(predictions, "predictions", sample_id))
    return result, files

