from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class AudioMetadata(BaseModel):
    file_id: str
    original_filename: str
    duration_seconds: float
    sample_rate: int
    channels: int
    total_samples: int

class FFTSpectrumData(BaseModel):
    frequencies: List[float]       # Hz values (e.g. 20 to 22050 Hz downsampled)
    magnitudes_db: List[float]     # Average dB level
    peaks_db: List[float]          # Peak hold dB level
    min_db: float
    max_db: float

class TonalBalanceBand(BaseModel):
    name: str                      # "Sub", "Bass", "Low Mid", "High Mid", "Treble / Air"
    freq_range: List[float]        # [min_hz, max_hz]
    energy_percent: float          # Percentage of total spectral energy
    avg_db: float
    color_hex: str                 # Visual color representation

class TonalBalanceData(BaseModel):
    curve_freqs: List[float]
    curve_levels: List[float]
    bands: List[TonalBalanceBand]

class SpectrogramData(BaseModel):
    time_points: List[float]       # Timestamps in seconds
    frequencies: List[float]       # Frequency bins in Hz
    # 2D grid downsampled for fast WebGL/Canvas rendering
    matrix_db: List[List[float]]   # matrix_db[freq_bin][time_bin]
    min_db: float
    max_db: float
    detected_cutoff_hz: Optional[float] = None

class WaterfallSlice(BaseModel):
    timestamp_sec: float
    formatted_time: str            # e.g. "00:04.50"
    magnitudes_db: List[float]     # dB levels for this slice
    peak_db: float
    color_hex: str                 # Color along gradient (green -> yellow -> red -> purple)

class Waterfall3DData(BaseModel):
    frequencies: List[float]       # Shared frequency bins (Hz)
    slices: List[WaterfallSlice]   # Time slices receding into z-depth
    min_db: float
    max_db: float
    total_slices: int

class AIForensicMetrics(BaseModel):
    estimated_cutoff_hz: Optional[float] = None
    cutoff_detected: bool = False
    cutoff_severity: str = "None"           # "None", "Mild (18-20kHz)", "Strong (<16kHz)"
    spectral_rolloff_85: float
    spectral_rolloff_95: float
    spectral_centroid_hz: float
    spectral_flatness: float
    high_freq_energy_ratio: float           # Energy > 16kHz / Total Energy
    forensic_notes: List[str]

class XAIFeatureContribution(BaseModel):
    feature: str
    title: str
    layman_title_id: Optional[str] = None
    layman_title_en: Optional[str] = None
    layman_cue_id: Optional[str] = None
    layman_cue_en: Optional[str] = None
    shap_value: float
    raw_value: float
    unit: str
    empirical_rank: Optional[int] = None
    empirical_importance: Optional[float] = None
    direction: str
    forensic_cue: str
    explanation: str

class XAIEngineResult(BaseModel):
    prediction: str
    ai_probability: float
    human_probability: float
    base_value: float
    total_features_evaluated: Optional[int] = 120
    top_positive_features: List[XAIFeatureContribution]
    top_negative_features: List[XAIFeatureContribution]
    forensic_synthesis_id: str
    forensic_synthesis_en: str
    layman_synthesis_id: Optional[str] = None
    layman_synthesis_en: Optional[str] = None
    highlighted_snippets: Optional[List[Dict[str, Any]]] = None
    benchmark_eval: Optional[Dict[str, Any]] = None
    all_shap_values: Optional[Dict[str, float]] = None

class MLDetectorResult(BaseModel):
    prediction: str
    overall_ai_probability: float
    overall_human_probability: float
    peak_ai_probability: float
    flagged_slices_ratio: float
    confidence_percent: float
    total_slices_analyzed: int
    timeline: List[Dict[str, Any]]
    xai: Optional[XAIEngineResult] = None
    pytorch_comparison: Optional[Dict[str, Any]] = None
    generator_attribution: Optional[Dict[str, Any]] = None

class AnalysisResponse(BaseModel):
    metadata: AudioMetadata
    fft_spectrum: FFTSpectrumData
    tonal_balance: TonalBalanceData
    spectrogram: SpectrogramData
    waterfall_3d: Optional[Waterfall3DData] = None
    forensics: AIForensicMetrics
    ml_detector: Optional[MLDetectorResult] = None
    online_info: Optional[Dict[str, Any]] = None

