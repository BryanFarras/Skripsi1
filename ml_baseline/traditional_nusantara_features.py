"""
Nusantara Traditional Instrumental Forensic Descriptors (Thesis CU3.3)
Implements three ethnomusicological signal descriptors tailored to non-Western
Indonesian traditional instruments (Gamelan, Rindik Bambu, Sasando, Angklung, Kolintang):
1. cents_deviation_from_12tet: Microtonal tuning deviation from Western 12-TET equal temperament (cents).
   Authentic Pelog/Slendro/Selisir instruments deviate markedly from 12-TET grid points,
   whereas Western-trained AI generators pull pitches closer to 12-TET.
2. ombak_beating_ratio_2_8hz: Sub-audio amplitude beating energy in 2.0-8.0 Hz band
   characteristic of paired Balinese/Javanese bronze/bamboo resonators (ngumbang-ngisep).
3. overtone_inharmonicity: Mean fractional frequency deviation of upper spectral partials
   from integer multiples m * f0, capturing stiff bronze bar/gong & wooden bar physics.
"""

from typing import Dict
import numpy as np
import scipy.signal
import librosa


def extract_nusantara_descriptors(y: np.ndarray, sr: int = 22050) -> Dict[str, float]:
    """
    Extracts the 3 Nusantara ethnomusicological descriptors from a mono waveform.
    """
    if y.ndim > 1:
        y = np.mean(y, axis=0)
    y = y.astype(np.float32)
    if len(y) < 2048:
        return {
            "cents_deviation_from_12tet": 0.0,
            "ombak_beating_ratio_2_8hz": 0.0,
            "overtone_inharmonicity": 0.0,
        }

    # 1. Tuning Deviation from 12-TET (in cents, range [0, 50])
    try:
        f0 = librosa.yin(y, fmin=65.0, fmax=1200.0, sr=sr, frame_length=2048, hop_length=512)
        valid_f0 = f0[(f0 > 65.0) & (f0 < 1190.0) & np.isfinite(f0)]
        if len(valid_f0) > 0:
            midi_float = 69.0 + 12.0 * np.log2(valid_f0 / 440.0)
            cents_off = np.abs(midi_float - np.round(midi_float)) * 100.0
            cents_dev = float(np.mean(cents_off))
        else:
            cents_dev = 0.0
    except Exception:
        cents_dev = 0.0

    # 2. Ombak / Acoustic Beating Modulation Ratio (2.0 - 8.0 Hz Hilbert Envelope)
    try:
        analytic = scipy.signal.hilbert(y)
        env = np.abs(analytic)
        decim = max(1, sr // 200)
        env_ds = scipy.signal.decimate(env, decim, zero_phase=True)
        env_sr = sr / decim
        env_ds = env_ds - np.mean(env_ds)
        freqs, psd = scipy.signal.welch(env_ds, fs=env_sr, nperseg=min(512, len(env_ds)))
        total_mod = float(np.sum(psd[(freqs >= 0.5) & (freqs <= 60.0)])) + 1e-12
        ombak_mod = float(np.sum(psd[(freqs >= 2.0) & (freqs <= 8.0)]))
        ombak_ratio = ombak_mod / total_mod
    except Exception:
        ombak_ratio = 0.0

    # 3. Overtone Inharmonicity (bronze metallophone / bamboo / wood bar stiffness)
    try:
        S = np.abs(librosa.stft(y, n_fft=4096, hop_length=1024))
        avg_spec = np.mean(S, axis=1)
        fft_freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
        band_mask = (fft_freqs >= 80.0) & (fft_freqs <= 8000.0)
        sub_freqs = fft_freqs[band_mask]
        sub_mag = avg_spec[band_mask]
        peaks, _ = scipy.signal.find_peaks(sub_mag, height=np.max(sub_mag) * 0.08, distance=4)
        if len(peaks) >= 2:
            f_base = float(sub_freqs[peaks[0]])
            deviations = []
            for pk in peaks[1:7]:
                fp = float(sub_freqs[pk])
                nearest_m = max(2.0, np.round(fp / f_base))
                deviations.append(abs(fp - nearest_m * f_base) / (nearest_m * f_base))
            inharm = float(np.mean(deviations)) if deviations else 0.0
        else:
            inharm = 0.0
    except Exception:
        inharm = 0.0

    return {
        "cents_deviation_from_12tet": round(cents_dev, 3),
        "ombak_beating_ratio_2_8hz": round(ombak_ratio, 4),
        "overtone_inharmonicity": round(inharm, 5),
    }
