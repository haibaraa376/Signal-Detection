import json

import numpy as np

from src.data import artifact
from src.schemas import DataReference
from src.signal_processing import MODEL_FFT_SIZE, model_spectrogram, write_png


def _make_dataset(parameters):
    """配置 TorchSig 官方信号生成器及旧实验的宽带放置规则。"""
    from torchsig.datasets.datasets import TorchSigIterableDataset
    from torchsig.utils.defaults import TorchSigDefaults

    rate, count = parameters.sample_rate_hz, parameters.num_samples
    minimum_duration = max(32, int(count * 0.05))
    metadata = TorchSigDefaults().default_dataset_metadata
    metadata.update(
        num_iq_samples_dataset=count, num_signals_min=parameters.signal_count,
        num_signals_max=parameters.signal_count, fft_size=MODEL_FFT_SIZE, fft_stride=MODEL_FFT_SIZE,
        sample_rate=rate, noise_power_db=0.0, snr_db_min=parameters.snr_db,
        snr_db_max=parameters.snr_db, cochannel_overlap_probability=0.0,
        signal_duration_in_samples_min=minimum_duration,
        signal_duration_in_samples_max=max(minimum_duration + 1, int(count * 0.15)),
        bandwidth_min=rate * 0.01, bandwidth_max=rate * 0.2,
        signal_center_freq_min=-rate * 0.4, signal_center_freq_max=rate * 0.4,
        frequency_min=-rate * 0.5, frequency_max=rate * 0.4999999,
    )
    return TorchSigIterableDataset(metadata=metadata, signal_generators=[parameters.modulation.lower()],
                                   target_labels=None)


def _labels(sample, time_scale):
    """读取官方 YOLO 标注，将横坐标映射至可能补零的模型图像。"""
    from torchsig.transforms.metadata_transforms import YOLOLabel

    components = YOLOLabel()(sample).component_signals
    records = []
    for signal in components:
        _, x, y, width, height = map(float, signal["yolo_label"])
        x *= time_scale
        width *= time_scale
        edges = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
        if (not np.isfinite(edges).all() or min(edges) < -1e-7 or max(edges) > 1 + 1e-7
                or width <= 0 or height <= 0):
            raise ValueError("TorchSig 返回了超出时频图边界的真实标注。")
        x1, y1, x2, y2 = np.clip(edges, 0, 1).tolist()
        records.append({
            "class_id": 0, "class_name": str(signal.class_name),
            "center_frequency_hz": float(signal.center_freq), "bandwidth_hz": float(signal.bandwidth),
            "snr_target_db": float(signal.snr_db),
            "yolo_box": [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1],
        })
    return records


def generate_signals(parameters, output_dir):
    """生成配对文件，只接受实际信号数量及标签通过检查的样本。"""
    try:
        dataset = _make_dataset(parameters)
    except ImportError as exc:
        raise ValueError("无法加载 TorchSig 或其依赖。") from exc
    paths = {"iq": output_dir / "iq", "image": output_dir / "images" / "val",
             "labels": output_dir / "labels" / "val", "metadata": output_dir / "metadata"}
    generated, files = [], []
    settings = parameters.model_dump()
    signal_total = 0
    for index in range(parameters.sample_count):
        name = f"{index:06d}"
        for attempt in range(1, 4):
            # 每条样本的独立派生种子可复现，重试同样有明确上限。
            seed = int(np.random.SeedSequence([parameters.seed, index, attempt - 1]).generate_state(1)[0])
            dataset.seed(seed)
            sample = next(dataset)
            actual_count = len(sample.component_signals)
            if actual_count == parameters.signal_count:
                break
        else:
            raise ValueError(f"样本 {name} 重试 3 次后实际放置 {actual_count} 条信号，预期 {parameters.signal_count} 条。")
        iq = np.asarray(sample.data, dtype=np.complex64)
        if iq.shape != (parameters.num_samples,) or not np.isfinite(iq).all():
            raise ValueError(f"样本 {name} 的 IQ 长度或数值无效。")
        image, conversion = model_spectrogram(iq)
        signals = _labels(sample, iq.size / conversion["time_axis_samples"])
        sample_paths = {key: paths[key] / (name + suffix) for key, suffix in
                        (("iq", ".npy"), ("image", ".png"), ("labels", ".txt"), ("metadata", ".json"))}
        metadata = {
            "sample_id": name, "parameters": settings, "actual_seed": seed, "attempts": attempt,
            "actual_signal_count": len(signals), "spectrogram": conversion, "signals": signals,
        }
        for path in paths.values():
            path.mkdir(parents=True, exist_ok=True)
        np.save(sample_paths["iq"], iq, allow_pickle=False)
        write_png(sample_paths["image"], image)
        sample_paths["labels"].write_text(
            "".join("0 " + " ".join(f"{v:.8f}" for v in entry["yolo_box"]) + "\n" for entry in signals),
            encoding="utf-8",
        )
        sample_paths["metadata"].write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
                                            encoding="utf-8")
        manifest = {}
        for key, kind in (("iq", "iq"), ("image", "spectrogram"), ("labels", "labels"), ("metadata", "metadata")):
            path = sample_paths[key]
            if path.stat().st_size == 0:
                raise ValueError(f"样本 {name} 的 {key} 文件未正确保存。")
            file = artifact(path, kind, name)
            files.append(file)
            manifest[key] = file.path
        generated.append({"sample": DataReference(name=name, **manifest).model_dump(exclude_none=True),
                          "actual_signal_count": len(signals), "actual_seed": seed, "attempts": attempt})
        signal_total += len(signals)
    return {"parameters": settings, "samples": generated, "sample_count": len(generated),
            "signal_count": signal_total, "spectrogram": conversion}, files

