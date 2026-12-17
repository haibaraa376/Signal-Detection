import json
from math import isfinite

import numpy as np

from src.data import artifact, project_path, sample_context

AP_THRESHOLDS = np.linspace(0.50, 0.95, 10)
METRICS = ("Precision", "Recall", "F1", "mAP50", "mAP50-95", "推理耗时")


def references(value):
    """兼容单文件与按顺序配对的文件列表。"""
    return [value] if isinstance(value, str) else value or []


def _xyxy(box):
    coords = np.asarray(box, dtype=float)
    if (coords.shape != (4,) or not np.isfinite(coords).all()
            or np.any(coords < -1e-6) or np.any(coords > 1 + 1e-6)
            or np.any(coords[2:] <= coords[:2])):
        raise ValueError("检测框必须是图像范围内有效的归一化坐标。")
    coords = np.clip(coords, 0, 1)
    if np.any(coords[2:] <= coords[:2]):
        raise ValueError("裁剪后检测框面积必须大于零。")
    return coords


def _read_labels(reference):
    """读取单类别 YOLO TXT 真值，空文件代表该样本没有标注目标。"""
    boxes = []
    for index, line in enumerate(project_path(reference).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            category, x, y, width, height = map(float, line.split())
            if category != 0:
                raise ValueError
            boxes.append(_xyxy((x - width / 2, y - height / 2, x + width / 2, y + height / 2)))
        except ValueError as exc:
            raise ValueError(f"真实标签第 {index} 行不是有效的单类别 YOLO 标注。") from exc
    return np.asarray(boxes).reshape(-1, 4)


def _read_predictions(reference):
    """校验预测包含置信度及类别 0，避免将标签文件用作模型预测。"""
    try:
        payload = json.loads(project_path(reference).read_text(encoding="utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("无法读取预测文件，预期为 UTF-8 JSON。") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("detections"), list):
        raise ValueError("预测文件必须为包含 detections 列表的 YOLO11n JSON。")
    parsed = []
    for detection in payload["detections"]:
        try:
            confidence = detection["confidence"]
            if (detection["class_id"] != 0 or not isinstance(confidence, (int, float))
                    or isinstance(confidence, bool) or not 0 <= confidence <= 1):
                raise ValueError
            parsed.append((confidence, _xyxy(detection["xyxy_normalized"])))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("预测目标必须包含类别 0、有效置信度和归一化 xyxy 坐标。") from exc
    return payload, sorted(parsed, key=lambda row: row[0], reverse=True)


def _matches(predictions, truth, thresholds):
    """按置信度从高到低，在每个 IoU 阈值下独立匹配尚未使用的真值。"""
    matches = np.zeros((len(predictions), len(thresholds)), dtype=bool)
    if not len(truth):
        return matches
    used = np.zeros((len(thresholds), len(truth)), dtype=bool)
    true_areas = np.prod(truth[:, 2:] - truth[:, :2], axis=1)
    for index, (_, box) in enumerate(predictions):
        intersection = np.maximum(np.minimum(truth[:, 2:], box[2:]) - np.maximum(truth[:, :2], box[:2]), 0)
        overlap = np.prod(intersection, axis=1)
        iou = overlap / (true_areas + np.prod(box[2:] - box[:2]) - overlap)
        for column, threshold in enumerate(thresholds):
            available = np.where(used[column], -1, iou)
            best = int(available.argmax())
            if available[best] >= threshold:
                matches[index, column] = used[column, best] = True
    return matches


def _score(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn,
            "Precision": tp / (tp + fp) if tp + fp else 0.0,
            "Recall": tp / (tp + fn) if tp + fn else 0.0,
            "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def _ap(matches, confidence, target_count):
    """将所有样本的预测按置信度排序，再采用 Ultralytics 的 101 点 AP。"""
    from ultralytics.utils.metrics import compute_ap

    if not target_count:
        return [None] * len(AP_THRESHOLDS), None
    if not len(confidence):
        return [0.0] * len(AP_THRESHOLDS), None
    order = np.argsort(-np.asarray(confidence), kind="stable")
    tp = np.cumsum(matches[order], axis=0)
    recall = tp / target_count
    precision = tp / np.arange(1, len(confidence) + 1)[:, None]
    result = [float(compute_ap(recall[:, idx], precision[:, idx])[0]) for idx in range(len(AP_THRESHOLDS))]
    points = np.linspace(0, len(confidence) - 1, min(len(confidence), 400), dtype=int)
    return result, {"recall": recall[points, 0].tolist(), "precision": precision[points, 0].tolist()}


def evaluate_detections(parameters, output_dir, *, task=None):
    """校验配对，计算固定阈值统计和基于已保留预测的全局 AP。"""
    prediction_refs, label_refs = references(parameters.predictions), references(parameters.labels)
    if label_refs and len(prediction_refs) != len(label_refs):
        raise ValueError("预测和标签列表长度必须相同，请按列表顺序配对。")
    if len(set(prediction_refs)) != len(prediction_refs):
        raise ValueError("评价列表中存在重复预测文件。")
    rows, flags, confidence, latencies, detection_thresholds = [], [], [], [], []
    paired = set()
    for index, prediction_ref in enumerate(prediction_refs):
        prediction, boxes = _read_predictions(prediction_ref)
        source = prediction.get("input_file")
        sample, _, _ = sample_context(source, task=task) if isinstance(source, str) else (None, None, None)
        provided = label_refs[index] if label_refs else None
        expected = sample.labels if sample else None
        if provided and expected and provided != expected:
            source_path = project_path(provided)
            # 上传的真值副本可复用，目录中的另一条样本仍按完整引用判定。
            if (source_path.parent.name != "uploads"
                    or not np.array_equal(_read_labels(provided), _read_labels(expected))):
                raise ValueError(f"第 {index + 1} 对标签与预测的来源样本不一致。应为：{expected}")
        label = provided or expected
        if not label:
            raise ValueError(f"第 {index + 1} 个预测缺少真实标签，请显式选择对应的 YOLO TXT。")
        identity = expected or label
        if identity in paired:
            raise ValueError("同一真实样本不能重复计入一次评价。")
        paired.add(identity)
        truth = _read_labels(label)
        scores = [score for score, _ in boxes]
        kept = sum(score >= parameters.evaluation_confidence for score in scores)
        matched = _matches(boxes, truth, [parameters.evaluation_iou, *AP_THRESHOLDS])
        tp = int(matched[:kept, 0].sum())
        flags.append(matched[:, 1:])
        confidence.extend(scores)
        elapsed = prediction.get("inference_ms")
        elapsed = elapsed if type(elapsed) in (int, float) and isfinite(elapsed) and elapsed >= 0 else None
        if elapsed is not None:
            latencies.append(elapsed)
        threshold = prediction.get("detection_confidence_threshold")
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            threshold = None
        detection_thresholds.append(threshold)
        rows.append({
            "sample_id": sample.name if sample else prediction.get("sample_id") or project_path(label).stem,
            "predictions": prediction_ref, "labels": label, "truth_count": len(truth),
            "prediction_count": len(boxes), "evaluated_count": kept, "inference_ms": elapsed,
            "detection_confidence_threshold": threshold, "nms_iou_threshold": prediction.get("nms_iou_threshold"),
            **_score(tp, kept - tp, len(truth) - tp),
        })
    count = sum(row["truth_count"] for row in rows)
    totals = _score(*(sum(row[key] for row in rows) for key in ("tp", "fp", "fn")))
    metrics = {name: totals[name] for name in ("Precision", "Recall", "F1") if name in parameters.metrics}
    notes = ["TP/FP/FN 使用评价置信度与 IoU 阈值；分母为零时 Precision、Recall、F1 记为 0。"]
    pr = None
    if any(name in parameters.metrics for name in ("mAP50", "mAP50-95")):
        aps, pr = _ap(np.concatenate(flags), confidence, count)
        if "mAP50" in parameters.metrics:
            metrics["mAP50"] = aps[0]
        if "mAP50-95" in parameters.metrics:
            metrics["mAP50-95"] = float(np.mean(aps)) if count else None
        notes.append("mAP 在所有样本的保留预测上按置信度排序，使用 IoU 0.50 至 0.95；不应用固定评价置信度。")
        if any(threshold is None or threshold > 0.01 for threshold in detection_thresholds):
            notes.append("部分检测阈值高于 0.01 或未知，低置信度预测可能已被截断；正式评价宜重新低阈值推理。")
        if not count:
            notes.append("所选标签均无真实目标，mAP 不可用。")
    mean_inference = float(np.mean(latencies)) if latencies else None
    if not latencies:
        notes.append("预测文件没有可用的模型推理耗时。")
    result = {
        "sample_count": len(rows), "truth_count": count, "prediction_count": len(confidence),
        "evaluated_count": sum(row["evaluated_count"] for row in rows),
        **{key: totals[key] for key in ("tp", "fp", "fn")}, "metrics": metrics,
        "mean_inference_ms": mean_inference, "inference_sample_count": len(latencies),
        "parameters": {"evaluation_iou": parameters.evaluation_iou,
                       "evaluation_confidence": parameters.evaluation_confidence,
                       "metrics": parameters.metrics},
        "samples": rows, "pr_curve": pr, "notes": notes,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "evaluation.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return result, [artifact(output, "evaluation", "evaluation")]

