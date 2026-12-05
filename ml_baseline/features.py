"""
Acoustic & Forensic Feature Extraction Pipeline
Extracts 120-dimensional acoustic & forensic feature vectors from audio waveforms:
- MFCCs (1-20): Mean & Std (40 dims)
- Delta-MFCCs (1-20): Mean & Std (40 dims)
- Spectral Centroid: Mean & Std (2 dims)
- Spectral Bandwidth: Mean & Std (2 dims)
- Spectral Rolloff (85%): Mean & Std (2 dims)
- Spectral Rolloff (95%): Mean & Std (2 dims)
- Spectral Rolloff (99%): Mean & Std (2 dims) [Detects high-frequency brickwall & extension]
- Spectral Flatness: Mean & Std (2 dims)
- Spectral Contrast (6 bands: 0 to 5): Mean & Std (12 dims)
- Zero-Crossing Rate: Mean & Std (2 dims)
- RMS Energy: Mean & Std (2 dims)
- High-Frequency Energy Ratio (>7.7 kHz): Mean & Std (2 dims)
- Upper High-Frequency Energy Ratio (>9.0 kHz): Mean & Std (2 dims) [Detects lossy MP3 cutoff]
- Spectral Crest Factor: Mean & Std (2 dims) [Detects diffusion smoothing vs quantization crests]
- Envelope Modulation Periodicity Peaks (6 dims):
    * 12.5 Hz Ratio [HeartMuLa / HeartCodec signature]
    * 21.5 Hz Ratio [DiffRhythm DiT signature]
    * 25.0 Hz Ratio [Muse / MuCodec signature]
    * 50.0 Hz Ratio [ACE-Step / DAC signature]
    * Modulation Spectral Flatness [Rhythmic periodicity regularity]
    * Modulation Energy Std [Dynamic envelope variance]
"""

import os
import sys
import subprocess
import numpy as np
import scipy.signal
import librosa
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Generator

from .config import (
    SAMPLE_RATE,
    SLICE_DURATION,
    SLICE_HOP,
    MIN_ENERGY_THRESHOLD,
    N_MFCC,
    N_FFT,
    HOP_LENGTH,
    FFMPEG_EXE
)

class AudioFeatureExtractor:
    """Extracts forensic acoustic features tailored for AI vs Human audio classification."""

    def __init__(self, sample_rate: int = SAMPLE_RATE):
        self.sample_rate = sample_rate

    @staticmethod
    def get_feature_names() -> List[str]:
        """Returns the ordered list of all 120 feature names."""
        names = []
        # MFCC
        for i in range(1, N_MFCC + 1):
            names.append(f"mfcc_{i}_mean")
            names.append(f"mfcc_{i}_std")
        # Delta MFCC
        for i in range(1, N_MFCC + 1):
            names.append(f"delta_mfcc_{i}_mean")
            names.append(f"delta_mfcc_{i}_std")
        # Spectral Centroid & Bandwidth
        names.extend(["spec_centroid_mean", "spec_centroid_std"])
        names.extend(["spec_bandwidth_mean", "spec_bandwidth_std"])
        # Spectral Rolloff (85%, 95%, 99%)
        names.extend(["spec_rolloff85_mean", "spec_rolloff85_std"])
        names.extend(["spec_rolloff95_mean", "spec_rolloff95_std"])
        names.extend(["spec_rolloff99_mean", "spec_rolloff99_std"])
        # Spectral Flatness
        names.extend(["spec_flatness_mean", "spec_flatness_std"])
        # Spectral Contrast (Bands 0-5: 100Hz to 6.4kHz)
        for i in range(6):
            names.append(f"spec_contrast_b{i}_mean")
            names.append(f"spec_contrast_b{i}_std")
        # Temporal & Dynamic Features
        names.extend(["zcr_mean", "zcr_std"])
        names.extend(["rms_mean", "rms_std"])
        names.extend(["hf_ratio_mean", "hf_ratio_std"])
        names.extend(["hf_ratio_9k_mean", "hf_ratio_9k_std"])
        names.extend(["spec_crest_mean", "spec_crest_std"])
        # Envelope Modulation Periodicity Features (Open-Source Foundation Signatures)
        names.extend([
            "mod_peak_12_5_ratio",
            "mod_peak_21_5_ratio",
            "mod_peak_25_0_ratio",
            "mod_peak_50_0_ratio",
            "mod_spectral_flatness",
            "mod_energy_std"
        ])
        return names

    def extract_from_waveform(self, y: np.ndarray, sr: Optional[int] = None) -> np.ndarray:
        """
        Extracts a 120-dim feature vector from an audio waveform array.
        """
        if sr is None:
            sr = self.sample_rate
        if len(y.shape) > 1:
            y = np.mean(y, axis=0) # Convert to mono for feature extraction

        # Always standardize sample rate to model training sample rate
        if sr != self.sample_rate:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.sample_rate)
            sr = self.sample_rate

        features = []

        # 1. MFCCs (1-20)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
        for coef in mfcc:
            features.append(float(np.mean(coef)))
            features.append(float(np.std(coef)))

        # 2. Delta MFCCs
        delta_mfcc = librosa.feature.delta(mfcc)
        for d_coef in delta_mfcc:
            features.append(float(np.mean(d_coef)))
            features.append(float(np.std(d_coef)))

        # 3. Spectral Centroid
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
        features.append(float(np.mean(centroid)))
        features.append(float(np.std(centroid)))

        # 4. Spectral Bandwidth
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
        features.append(float(np.mean(bandwidth)))
        features.append(float(np.std(bandwidth)))

        # 5. Spectral Rolloff (85%, 95%, and 99%)
        rolloff_85 = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85, n_fft=N_FFT, hop_length=HOP_LENGTH)
        features.append(float(np.mean(rolloff_85)))
        features.append(float(np.std(rolloff_85)))

        rolloff_95 = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.95, n_fft=N_FFT, hop_length=HOP_LENGTH)
        features.append(float(np.mean(rolloff_95)))
        features.append(float(np.std(rolloff_95)))

        rolloff_99 = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.99, n_fft=N_FFT, hop_length=HOP_LENGTH)
        features.append(float(np.mean(rolloff_99)))
        features.append(float(np.std(rolloff_99)))

        # 6. Spectral Flatness
        flatness = librosa.feature.spectral_flatness(y=y, n_fft=N_FFT, hop_length=HOP_LENGTH)
        features.append(float(np.mean(flatness)))
        features.append(float(np.std(flatness)))

        # 7. Spectral Contrast (Bands 0 to 5: 100Hz to 6.4kHz)
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, fmin=100.0)
        for band_idx, band in enumerate(contrast):
            if band_idx >= 6:
                break
            features.append(float(np.mean(band)))
            features.append(float(np.std(band)))

        # 8. Zero-Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y=y, hop_length=HOP_LENGTH)
        features.append(float(np.mean(zcr)))
        features.append(float(np.std(zcr)))

        # 9. RMS Energy
        rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)
        features.append(float(np.mean(rms)))
        features.append(float(np.std(rms)))

        # 10. High-Frequency Energy Ratios
        stft = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
        total_spec_energy = np.sum(stft ** 2, axis=0) + 1e-12

        # 10a. Standard HF (> 7.7 kHz)
        hf_idx = np.where(freqs >= (sr * 0.35))[0]
        if len(hf_idx) > 0:
            hf_spec_energy = np.sum(stft[hf_idx, :] ** 2, axis=0)
            hf_ratio_frames = hf_spec_energy / total_spec_energy
            features.append(float(np.mean(hf_ratio_frames)))
            features.append(float(np.std(hf_ratio_frames)))
        else:
            features.extend([0.0, 0.0])

        # 10b. Upper HF (> 9.0 kHz)
        hf9k_idx = np.where(freqs >= 9000.0)[0]
        if len(hf9k_idx) > 0:
            hf9k_spec_energy = np.sum(stft[hf9k_idx, :] ** 2, axis=0)
            hf9k_ratio_frames = hf9k_spec_energy / total_spec_energy
            features.append(float(np.mean(hf9k_ratio_frames)))
            features.append(float(np.std(hf9k_ratio_frames)))
        else:
            features.extend([0.0, 0.0])

        # 11. Spectral Crest Factor (Peak to RMS ratio in spectral domain)
        spec_peak = np.max(stft, axis=0) + 1e-12
        spec_rms = np.sqrt(np.mean(stft ** 2, axis=0)) + 1e-12
        crest_frames = spec_peak / spec_rms
        features.append(float(np.mean(crest_frames)))
        features.append(float(np.std(crest_frames)))

        # 12. Envelope Modulation Periodicity Features
        mod_feats = self._extract_modulation_features(y, sr)
        features.extend(mod_feats)

        return np.array(features, dtype=np.float32)

    def _extract_modulation_features(self, y: np.ndarray, sr: int) -> List[float]:
        """
        Extracts sub-audio modulation periodicity features targeting open-source codec frame rates:
        12.5 Hz (HeartCodec), 21.5 Hz (DiffRhythm), 25.0 Hz (MuCodec), 50.0 Hz (ACE-Step DAC).
        """
        try:
            # Analytic signal envelope via Hilbert transform
            env = np.abs(scipy.signal.hilbert(y))
            # Resample envelope to 200 Hz
            env_target_sr = 200
            num_samples = max(16, int(len(y) * env_target_sr / sr))
            env_sub = scipy.signal.resample(env, num_samples)
            env_sub = env_sub - np.mean(env_sub)

            fft_mag = np.abs(np.fft.rfft(env_sub))
            fft_freqs = np.fft.rfftfreq(len(env_sub), d=1.0 / env_target_sr)
            total_mod_power = np.sum(fft_mag ** 2) + 1e-12

            def band_power_ratio(center_hz: float, delta_hz: float = 1.0) -> float:
                idx = np.where((fft_freqs >= (center_hz - delta_hz)) & (fft_freqs <= (center_hz + delta_hz)))[0]
                if len(idx) == 0:
                    return 0.0
                return float(np.sum(fft_mag[idx] ** 2) / total_mod_power)

            r_12_5 = band_power_ratio(12.5, delta_hz=1.0)
            r_21_5 = band_power_ratio(21.5, delta_hz=1.0)
            r_25_0 = band_power_ratio(25.0, delta_hz=1.0)
            r_50_0 = band_power_ratio(50.0, delta_hz=1.5)

            # Modulation spectral flatness
            pwr = fft_mag ** 2 + 1e-12
            geom_mean = np.exp(np.mean(np.log(pwr)))
            arith_mean = np.mean(pwr)
            mod_flatness = float(np.clip(geom_mean / arith_mean, 0.0, 1.0))

            # Envelope dynamic std
            mod_std = float(np.std(env_sub))

            return [r_12_5, r_21_5, r_25_0, r_50_0, mod_flatness, mod_std]
        except Exception:
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    def load_audio_file(self, file_path: Path) -> Tuple[np.ndarray, int]:
        """
        Loads an audio file into a mono float32 array at self.sample_rate.
        Supports standard formats and MUSDB18 .stem.mp4 files.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        # Check for .stem.mp4 (Extract mixture stream 0 via ffmpeg)
        if file_path.name.lower().endswith(".stem.mp4"):
            return self._load_musdb_mixture(file_path)

        # Standard formats (WAV, MP3, FLAC, M4A)
        try:
            y, sr = librosa.load(str(file_path), sr=self.sample_rate, mono=True)
            return y, sr
        except Exception:
            # Fallback to ffmpeg decode if librosa fails
            return self._load_via_ffmpeg(file_path)

    def _load_musdb_mixture(self, stem_path: Path) -> Tuple[np.ndarray, int]:
        """Extracts Stream 0 (Mixture) from a Native Instruments STEM.MP4 file."""
        ffmpeg_bin = str(FFMPEG_EXE) if FFMPEG_EXE.exists() else "ffmpeg"
        cmd = [
            ffmpeg_bin, "-y",
            "-i", str(stem_path),
            "-map", "0:a:0",           # Stream 0: Mixture
            "-ar", str(self.sample_rate),
            "-ac", "1",                 # Mono
            "-f", "f32le",
            "pipe:1"
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        raw_bytes = proc.stdout.read()
        proc.wait()
        if len(raw_bytes) == 0:
            raise RuntimeError(f"Failed to extract audio from {stem_path.name} via ffmpeg")
        y = np.frombuffer(raw_bytes, dtype=np.float32)
        return y, self.sample_rate

    def _load_via_ffmpeg(self, file_path: Path) -> Tuple[np.ndarray, int]:
        """Fallback ffmpeg decoder for any media container."""
        ffmpeg_bin = str(FFMPEG_EXE) if FFMPEG_EXE.exists() else "ffmpeg"
        cmd = [
            ffmpeg_bin, "-y",
            "-i", str(file_path),
            "-ar", str(self.sample_rate),
            "-ac", "1",
            "-f", "f32le",
            "pipe:1"
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        raw_bytes = proc.stdout.read()
        proc.wait()
        y = np.frombuffer(raw_bytes, dtype=np.float32)
        return y, self.sample_rate

    def slice_waveform(
        self,
        y: np.ndarray,
        duration: float = SLICE_DURATION,
        hop: float = SLICE_HOP
    ) -> Generator[Tuple[int, float, np.ndarray], None, None]:
        """
        Yields (slice_index, start_time_sec, audio_chunk) for active slices.
        Rejects near-silent segments to avoid corrupting training data.
        """
        slice_samples = int(duration * self.sample_rate)
        hop_samples = int(hop * self.sample_rate)
        total_samples = len(y)

        slice_idx = 0
        for start_idx in range(0, total_samples - slice_samples + 1, hop_samples):
            chunk = y[start_idx : start_idx + slice_samples]
            # Skip silent chunks
            energy = np.mean(chunk ** 2)
            if energy < (MIN_ENERGY_THRESHOLD ** 2):
                continue
            start_sec = start_idx / self.sample_rate
            yield slice_idx, start_sec, chunk
            slice_idx += 1
