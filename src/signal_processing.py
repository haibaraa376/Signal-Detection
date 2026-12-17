from pathlib import Path

import numpy as np
from scipy import fft

from src.data import project_path, sample_context

MODEL_FFT_SIZE = 512
MODEL_IMAGE_SIZE = 512


def load_iq(path):
    """读取一维复数 IQ 或双通道实数 NPY，禁用 pickle。"""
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


def _amplitude_db(frames, fft_size):
    """Hann 窗双边幅度谱，参考幅度为 1 IQ 数值单位。"""
    length = frames.shape[-1]
    window = np.hanning(length) if length > 2 else np.ones(length)
    amplitude = np.abs(fft.fftshift(fft.fft(frames * window, fft_size, axis=-1), axes=-1)) / window.sum()
    if not np.isfinite(amplitude).all():
        raise ValueError("IQ 幅度超出可计算范围。")
    return 20 * np.log10(np.maximum(amplitude, 1e-12))


def spectrum(samples, fft_size, sample_rate):
    """对首帧加窗并计算双边频谱，支持归一化频率。"""
    frequencies = fft.fftshift(fft.fftfreq(fft_size, d=1 / (sample_rate or 1)))
    return frequencies, _amplitude_db(samples[:fft_size], fft_size)


def waveform(samples, rate):
    """返回首段 I/Q 曲线，用有限采样点保留时域细节。"""
    wave = samples[:2048]
    return {"x": (np.arange(wave.size) / (rate or 1)).tolist(),
            "i": wave.real.tolist(), "q": wave.imag.tolist()}


def stft_preview(samples, fft_size, rate):
    """按半窗步长取 STFT 帧，预览最多 160 帧和 256 个频点。"""
    length = min(fft_size, samples.size)
    hop = max(1, fft_size // 2)
    frame_count = 1 + (samples.size - length) // hop
    offsets = np.linspace(0, frame_count - 1, min(160, frame_count), dtype=int) * hop
    frames = samples[offsets[:, None] + np.arange(length)]
    frequencies = fft.fftshift(fft.fftfreq(fft_size, 1 / (rate or 1)))
    bins = np.linspace(0, fft_size - 1, min(256, fft_size), dtype=int)
    return {"x": ((offsets + (length - 1) / 2) / (rate or 1)).tolist(),
            "y": frequencies[bins].tolist(), "z": _amplitude_db(frames, fft_size)[:, bins].T.tolist()}


def analyze_iq(parameters, _output_dir, *, task=None):
    """分析类型控制可视化，统计始终基于完整 IQ 记录。"""
    samples = load_iq(project_path(parameters.iq_file))
    _, known_rate, _ = sample_context(parameters.iq_file, task=task)
    rate = parameters.sample_rate_hz
    if rate and known_rate and not np.isclose(rate, known_rate, rtol=1e-9, atol=0):
        raise ValueError(f"输入采样率与样本元数据不符（{known_rate:g} Hz）。")
    rate = known_rate or rate
    if rate is None:
        raise ValueError("该 IQ 文件缺少可信采样率，请手动填写。")
    mode = parameters.analysis
    with np.errstate(over="ignore"):
        power = np.square(np.abs(samples.astype(np.complex128, copy=False)))
        average, peak = float(power.mean()), float(power.max())
    if not np.isfinite([average, peak]).all():
        raise ValueError("IQ 功率超出可计算范围。")
    result = {"sample_count": samples.size, "sample_rate_hz": rate, "duration_s": samples.size / rate,
              "average_power": average, "peak_power": peak, "power_unit": "IQ 数值单位²"}
    if mode in ("完整分析", "时域"):
        result["waveform"] = waveform(samples, rate)
    if mode in ("完整分析", "时长与频谱", "频谱"):
        frequencies, magnitude = spectrum(samples, parameters.fft_size, rate)
        result.update(fft_size=parameters.fft_size, frequency_hz=frequencies.tolist(),
                      magnitude_db=magnitude.tolist())
    if mode in ("完整分析", "时频"):
        result["fft_size"] = parameters.fft_size
        result["spectrogram"] = stft_preview(samples, parameters.fft_size, rate)
    return result, []


def model_spectrogram(samples):
    """沿用旧宽带实验的 Blackman 窗、无重叠、反色灰度和高频在上。"""
    import cv2
    from torchsig.transforms.functional import spectrogram

    size = MODEL_FFT_SIZE
    padding = (-samples.size) % size
    padded = np.pad(samples.astype(np.complex64, copy=False), (0, padding)) if padding else samples
    if np.any(padded):
        db = spectrogram(padded, size, size).astype(np.float32, copy=False)
        if not np.isfinite(db).all():
            raise ValueError("无法生成有限数值的模型时频图。")
        grayscale = cv2.bitwise_not(cv2.normalize(db, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8))
    else:
        grayscale = np.full((size, padded.size // size), 255, dtype=np.uint8)
    if grayscale.shape[1] != MODEL_IMAGE_SIZE:
        method = cv2.INTER_AREA if grayscale.shape[1] > MODEL_IMAGE_SIZE else cv2.INTER_LINEAR
        grayscale = cv2.resize(grayscale, (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE), interpolation=method)
    return cv2.cvtColor(grayscale, cv2.COLOR_GRAY2BGR), {
        "fft_size": size, "hop_samples": size, "window": "Blackman",
        "image_width": MODEL_IMAGE_SIZE, "image_height": MODEL_IMAGE_SIZE,
        "sample_count": samples.size, "time_axis_samples": padded.size,
        "frequency_direction": "high_to_low", "time_direction": "left_to_right",
        "intensity": "inverted_minmax_grayscale",
    }


def write_png(path: Path, image):
    """编码后用 Python 写文件，支持 Windows Unicode 路径。"""
    import cv2

    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG 编码失败。")
    path.write_bytes(encoded.tobytes())

