import numpy as np
from scipy.signal import fftconvolve

from common import SAMPLE_RATE


def add_noise(audio, snr_db, rng):
    """Tambah white noise dengan SNR tertentu (dB). Ini noise sintetis, bukan noise ruangan asli."""
    noise = rng.standard_normal(len(audio)).astype(np.float32)
    signal_power = np.mean(audio ** 2) + 1e-10
    noise_power = np.mean(noise ** 2)
    scale = np.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10)))
    return (audio + scale * noise).astype(np.float32)


def change_speed(audio, factor):
    """Percepat (factor > 1) atau perlambat (factor < 1). Pitch ikut berubah."""
    positions = np.arange(0, len(audio), factor)
    return np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)


def add_reverb(audio, rng, rt60=0.4):
    """Gema sintetis: impulse response berupa noise yang meluruh."""
    n = int(SAMPLE_RATE * rt60)
    impulse = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    impulse[0] = 1.0
    wet = fftconvolve(audio, impulse)[: len(audio)]
    wet = wet * (np.max(np.abs(audio)) / (np.max(np.abs(wet)) + 1e-9))
    return (0.5 * audio + 0.5 * wet).astype(np.float32)


def random_augment(audio, rng=None):
    """Augmentasi acak untuk training (skenario T2)."""
    rng = rng or np.random.default_rng()
    choice = rng.choice(["none", "noise", "speed", "reverb"], p=[0.25, 0.35, 0.2, 0.2])
    if choice == "noise":
        return add_noise(audio, rng.uniform(5, 20), rng)
    if choice == "speed":
        return change_speed(audio, rng.uniform(0.9, 1.15))
    if choice == "reverb":
        return add_reverb(audio, rng)
    return audio
