import numpy as np

from src.tools import load_iq, spectrum


def iq_preview(path, rate, *, compute_spectrogram):
    """复用基础 IQ 处理，返回网页绘图所需的有限长度数据。"""
    samples = load_iq(path)
    wave = samples[:2048]
    frequency, amplitude = spectrum(samples, 2048, rate)
    result = {
        "sample_count": samples.size,
        "waveform": {
            "x": (np.arange(len(wave)) / (rate or 1)).tolist(),
            "i": wave.real.tolist(),
            "q": wave.imag.tolist(),
        },
        "spectrum": {"frequency": frequency.tolist(), "magnitude_db": amplitude.tolist()},
        "time_unit": "s" if rate else "采样点",
        "frequency_unit": "Hz" if rate else "cycles/sample",
    }
    if compute_spectrogram:
        size = 256
        offsets = np.linspace(0, max(0, samples.size - size),
                              min(160, 1 + samples.size // size), dtype=int)
        columns = [spectrum(samples[offset:offset + size], size, rate)[1] for offset in offsets]
        result["spectrogram"] = {
            "x": (offsets / (rate or 1)).tolist(),
            "y": np.fft.fftshift(np.fft.fftfreq(size, 1 / (rate or 1))).tolist(),
            "z": np.stack(columns, axis=1).tolist(),
        }
    return result

