"""
Audio Codec & Loudness Normalization Module
Standardizes audio files to uncompressed WAV PCM 16-bit, 22.050 Hz mono,
and normalizes integrated loudness to -14.0 LUFS (EBU R128 / ITU-R BS.1770-4)
to eliminate recording-origin shortcuts and confounding codec bias.
"""

import sys
import subprocess
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

# Ensure package importability
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ml_baseline.config import SAMPLE_RATE, FFMPEG_EXE
else:
    from .config import SAMPLE_RATE, FFMPEG_EXE


def measure_loudness(y: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """
    Measures integrated loudness in LUFS using ITU-R BS.1770-4 K-weighting filter.
    Returns -70.0 for near-silent audio.
    """
    meter = pyln.Meter(sr)
    try:
        loudness = meter.integrated_loudness(y)
        if np.isnan(loudness) or np.isinf(loudness):
            return -70.0
        return float(loudness)
    except Exception:
        return -70.0


def normalize_audio_loudness(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    target_lufs: float = -14.0,
    max_true_peak: float = 0.8912509  # -1.0 dBTP (10^(-1/20))
) -> Tuple[np.ndarray, float, float]:
    """
    Normalizes a mono float32 waveform to the target integrated loudness (LUFS).
    Applies -1.0 dBTP true-peak limiting to prevent clipping.

    Returns:
        (normalized_waveform, original_lufs, final_lufs)
    """
    meter = pyln.Meter(sr)
    orig_lufs = measure_loudness(y, sr)

    # Avoid amplifying pure silence or extremely quiet noise
    if orig_lufs <= -65.0:
        return y.astype(np.float32), orig_lufs, orig_lufs

    try:
        y_norm = pyln.normalize.loudness(y, orig_lufs, target_lufs)
    except Exception:
        y_norm = y.copy()

    # Peak safety limiter
    peak = np.max(np.abs(y_norm))
    if peak > max_true_peak and peak > 1e-6:
        y_norm = y_norm * (max_true_peak / peak)

    final_lufs = measure_loudness(y_norm, sr)
    return y_norm.astype(np.float32), orig_lufs, final_lufs


def transcode_mp3_128k_and_normalize(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    target_lufs: float = -14.0,
    max_true_peak_dbtp: float = -1.0
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    True Codec & Loudness Standardization Protocol (Thesis CU2.1):
    1. Re-encodes float32 waveform to MP3 128 kbps CBR via FFmpeg (libmp3lame -b:a 128k).
    2. Decodes MP3 stream back to mono 22,050 Hz float32 waveform.
    3. Normalizes integrated loudness to EBU R128 (-14.0 LUFS).
    4. Applies -1.0 dBTP true-peak limiter and records whether limiter engaged.
    5. Quantizes to 16-bit PCM resolution (matching WAV PCM 16-bit).
    """
    ffmpeg_bin = str(FFMPEG_EXE) if FFMPEG_EXE.exists() else "ffmpeg"
    y_mono = np.mean(y, axis=0).astype(np.float32) if y.ndim > 1 else y.astype(np.float32)
    orig_lufs = measure_loudness(y_mono, sr)

    # Step 1: Encode raw float32 PCM -> MP3 128k CBR in memory
    enc_cmd = [
        ffmpeg_bin, "-v", "error",
        "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
        "-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3", "pipe:1"
    ]
    dec_cmd = [
        ffmpeg_bin, "-v", "error",
        "-f", "mp3", "-i", "pipe:0",
        "-ar", str(sr), "-ac", "1", "-f", "f32le", "pipe:1"
    ]

    transcoded = False
    y_codec = y_mono
    try:
        p_enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        mp3_bytes, _ = p_enc.communicate(input=y_mono.tobytes())
        if p_enc.returncode == 0 and len(mp3_bytes) > 0:
            p_dec = subprocess.Popen(dec_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            pcm_bytes, _ = p_dec.communicate(input=mp3_bytes)
            if p_dec.returncode == 0 and len(pcm_bytes) > 0:
                y_codec = np.frombuffer(pcm_bytes, dtype=np.float32).copy()
                transcoded = True
    except Exception:
        transcoded = False

    # Step 2: EBU R128 loudness normalization (-14.0 LUFS)
    max_linear_peak = float(10.0 ** (max_true_peak_dbtp / 20.0))
    codec_lufs = measure_loudness(y_codec, sr)
    if codec_lufs > -65.0:
        try:
            y_norm = pyln.normalize.loudness(y_codec, codec_lufs, target_lufs)
        except Exception:
            y_norm = y_codec.copy()
    else:
        y_norm = y_codec.copy()

    # Step 3: True-peak limiter (-1.0 dBTP)
    pre_limit_peak = float(np.max(np.abs(y_norm))) if len(y_norm) > 0 else 0.0
    limiter_engaged = bool(pre_limit_peak > max_linear_peak and pre_limit_peak > 1e-6)
    if limiter_engaged:
        y_norm = y_norm * (max_linear_peak / pre_limit_peak)

    # Step 4: WAV PCM 16-bit quantization
    y_pcm16 = (np.clip(np.round(y_norm * 32767.0), -32768.0, 32767.0) / 32768.0).astype(np.float32)
    final_lufs = measure_loudness(y_pcm16, sr)

    meta = {
        "mp3_128k_reencoded": transcoded,
        "original_lufs": round(orig_lufs, 2),
        "final_lufs": round(final_lufs, 2),
        "pre_limit_peak_dbfs": round(float(20.0 * np.log10(max(pre_limit_peak, 1e-9))), 2),
        "limiter_engaged": limiter_engaged,
    }
    return y_pcm16, meta


def load_raw_waveform(file_path: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Decodes any audio file into a 32-bit float mono numpy array at target_sr.
    Handles .stem.mp4, .mp3, .wav, .m4a, and others via ffmpeg or soundfile.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # For Native Instruments STEM.MP4 files, extract stream 0 (full mix)
    ffmpeg_bin = str(FFMPEG_EXE) if FFMPEG_EXE.exists() else "ffmpeg"
    if file_path.name.lower().endswith(".stem.mp4"):
        cmd = [
            ffmpeg_bin, "-y",
            "-i", str(file_path),
            "-map", "0:a:0",
            "-ar", str(target_sr),
            "-ac", "1",
            "-f", "f32le",
            "pipe:1"
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        raw_bytes = proc.stdout.read()
        proc.wait()
        if len(raw_bytes) > 0:
            return np.frombuffer(raw_bytes, dtype=np.float32)

    # Standard audio decode via ffmpeg pipe
    cmd = [
        ffmpeg_bin, "-y",
        "-i", str(file_path),
        "-ar", str(target_sr),
        "-ac", "1",
        "-f", "f32le",
        "pipe:1"
    ]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        raw_bytes = proc.stdout.read()
        proc.wait()
        if len(raw_bytes) > 0:
            return np.frombuffer(raw_bytes, dtype=np.float32)
    except Exception:
        pass

    # Fallback to soundfile or librosa
    try:
        import librosa
        y, _ = librosa.load(str(file_path), sr=target_sr, mono=True)
        return y.astype(np.float32)
    except Exception as e:
        raise RuntimeError(f"Could not decode audio {file_path.name}: {e}")


def standardize_audio_file(
    input_path: Path,
    output_wav_path: Path,
    target_sr: int = SAMPLE_RATE,
    target_lufs: float = -14.0
) -> Dict[str, Any]:
    """
    Converts any audio file to standardized uncompressed WAV PCM 16-bit,
    22.050 Hz mono, normalized to target LUFS.
    """
    input_path = Path(input_path)
    output_wav_path = Path(output_wav_path)
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)

    y = load_raw_waveform(input_path, target_sr=target_sr)
    y_norm, orig_lufs, final_lufs = normalize_audio_loudness(
        y, sr=target_sr, target_lufs=target_lufs
    )

    sf.write(str(output_wav_path), y_norm, target_sr, subtype="PCM_16")

    return {
        "original_file": input_path.name,
        "standardized_wav": output_wav_path.name,
        "sample_rate": target_sr,
        "channels": 1,
        "format": "WAV PCM 16-bit",
        "original_lufs": round(orig_lufs, 2),
        "normalized_lufs": round(final_lufs, 2),
        "duration_sec": round(len(y_norm) / target_sr, 2)
    }

