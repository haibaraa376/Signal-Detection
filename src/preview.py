from src.signal_processing import load_iq, spectrum, stft_preview, waveform


def iq_preview(path, rate, *, compute_spectrogram):
    """复用信号处理函数，保持智能分析页现有绘图接口。"""
    samples = load_iq(path)
    frequency, amplitude = spectrum(samples, 2048, rate)
    result = {
        "sample_count": samples.size,
        "waveform": waveform(samples, rate),
        "spectrum": {"frequency": frequency.tolist(), "magnitude_db": amplitude.tolist()},
        "time_unit": "s" if rate else "采样点",
        "frequency_unit": "Hz" if rate else "cycles/sample",
    }
    if compute_spectrogram:
        result["spectrogram"] = stft_preview(samples, 256, rate)
    return result

