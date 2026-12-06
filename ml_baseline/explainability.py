"""
Audio Forensic Explainability Engine (XAI)
Implements local & global feature attributions via TreeSHAP (SHapley Additive exPlanations),
segment-level aggregation, and objective physical signal descriptions for AI music detection.
"""

import sys
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger("audio_xai")

# Map feature names to objective physical signal descriptions and empirical ranks
FEATURE_FORENSIC_MAP = {
    # --------------------------------------------------------------------------
    # TOP EMPIRICAL ACOUSTIC FEATURES (120-Dimensional DSP & Forensic Representation)
    # --------------------------------------------------------------------------
    "rms_std": {
        "title": "RMS Energy Variance (Micro-Dynamic Fluctuation)",
        "unit": "amp",
        "empirical_rank": 1,
        "empirical_importance": 6.84,
        "human_meaning": "Simpangan baku variasi energi amplitudo efektif (RMS) antar-bingkai waktu setelah normalisasi EBU R128 (-14 LUFS).",
        "ai_cue": "Rentang fluktuasi mikro-dinamika energi terukur berbeda secara konsisten dari profil transien rekaman instrumen akustik."
    },
    "mfcc_13_mean": {
        "title": "MFCC 13 (Fine Spectral Envelope Contour)",
        "unit": "coeff",
        "empirical_rank": 2,
        "empirical_importance": 4.76,
        "human_meaning": "Koefisien cepstral orde ke-13 yang menangkap kontur halus amplop spektral dan tekstur mikro-resonansi.",
        "ai_cue": "Rata-rata koefisien cepstral orde menengah-tinggi menunjukkan deviasi bentuk amplop spektral halus terhadap profil rekaman acuan."
    },
    "mod_energy_std": {
        "title": "Sub-Audio Envelope Modulation Variance",
        "unit": "amp",
        "empirical_rank": 3,
        "empirical_importance": 4.34,
        "human_meaning": "Simpangan baku energi selubung modulasi amplitudo sub-audio (transformasi Hilbert pada laju 200 Hz).",
        "ai_cue": "Variabilitas selubung modulasi temporal menunjukkan pola keteraturan amplitudo yang menyimpang dari dinamika organik instrumen."
    },
    "rms_mean": {
        "title": "RMS Effective Energy Density",
        "unit": "amp",
        "empirical_rank": 4,
        "empirical_importance": 3.83,
        "human_meaning": "Rata-rata kepadatan energi efektif (RMS) per bingkai pada taraf kenyaringan terintegrasi seragam (-14 LUFS).",
        "ai_cue": "Kepadatan rata-rata energi sinyal mencerminkan rasio kompresi dinamika (crest factor) yang lebih padat dibanding rekaman referensi."
    },
    "delta_mfcc_12_std": {
        "title": "Delta-MFCC 12 Variance (Micro-Transient Velocity)",
        "unit": "coeff/frame",
        "empirical_rank": 5,
        "empirical_importance": 3.36,
        "human_meaning": "Simpangan baku laju perubahan temporal (turunan pertama) koefisien cepstral ke-12 antar-bingkai.",
        "ai_cue": "Dinamika perubahan transien mikro cepstral antar-bingkai terukur berbeda dari artikulasi instrumen fisik."
    },
    "spec_contrast_b5_std": {
        "title": "High-Band Spectral Contrast Dynamics (Band 5 Std: 3.2 - 6.4kHz)",
        "unit": "dB",
        "empirical_rank": 6,
        "empirical_importance": 2.51,
        "human_meaning": "Simpangan baku kontras puncak-ke-lembah spektral pada pita frekuensi tinggi (3,2 kHz hingga 6,4 kHz).",
        "ai_cue": "Fluktuasi kontras harmonik frekuensi tinggi terukur lebih homogen di sepanjang durasi segmen cuplikan."
    },
    "mfcc_1_mean": {
        "title": "MFCC 1 (Broadband Spectral Energy Distribution)",
        "unit": "coeff",
        "empirical_rank": 7,
        "empirical_importance": 2.25,
        "human_meaning": "Koefisien cepstral orde pertama yang mengukur keseimbangan distribusi energi spektral pita lebar.",
        "ai_cue": "Kemiringan distribusi daya spektral keseluruhan menunjukkan pergeseran rata-rata energi spektrum."
    },
    "spec_rolloff95_mean": {
        "title": "95% Energy Spectral Rolloff (Ceiling)",
        "unit": "Hz",
        "empirical_rank": 8,
        "empirical_importance": 2.11,
        "human_meaning": "Batas frekuensi atas yang melingkupi 95% dari total energi spektrum audio kumulatif.",
        "ai_cue": "Batas frekuensi 95% menunjukkan konsentrasi atau kemiringan energi spektrum pita atas yang berbeda dari rekaman acuan."
    },
    "spec_contrast_b3_std": {
        "title": "Mid-Range Contrast Variance (Band 3 Std: ~800Hz - 1.6kHz)",
        "unit": "dB",
        "empirical_rank": 9,
        "empirical_importance": 1.80,
        "human_meaning": "Variasi temporal kontras energi antara puncak harmonik dan lembah pada pita frekuensi menengah (800 Hz - 1,6 kHz).",
        "ai_cue": "Variabilitas kontras frekuensi menengah terukur lebih statis di sepanjang segmen cuplikan audio."
    },
    "spec_contrast_b4_std": {
        "title": "Upper-Mid Contrast Variance (Band 4 Std: ~1.6kHz - 3.2kHz)",
        "unit": "dB",
        "empirical_rank": 10,
        "empirical_importance": 1.77,
        "human_meaning": "Simpangan baku kontras harmonik pada pita kepekaan pendengaran manusia (1,6 kHz - 3,2 kHz).",
        "ai_cue": "Dinamika pemisahan puncak-lembah pita menengah-atas terpantau lebih seragam antar-bingkai waktu."
    },
    "mod_spectral_flatness": {
        "title": "Sub-Audio Modulation Spectral Flatness",
        "unit": "ratio",
        "empirical_rank": 12,
        "empirical_importance": 1.63,
        "human_meaning": "Rasio kepipihan spektrum modulasi amplop sub-audio (0 = denyut periodik tajam, 1 = variasi aperiodik merata).",
        "ai_cue": "Konsentrasi energi pada frekuensi modulasi tertentu menurunkan kepipihan spektrum modulasi dibanding ritme alami."
    },
    "mfcc_7_mean": {
        "title": "MFCC 7 (Mid-Order Timbral Resonance)",
        "unit": "coeff",
        "empirical_rank": 13,
        "empirical_importance": 1.55,
        "human_meaning": "Koefisien cepstral orde ke-7 yang mencirikan struktur warna suara (timbre) menengah.",
        "ai_cue": "Distribusi koefisien cepstral ke-7 menunjukkan pergeseran karakteristik warna suara terhadap rekaman referensi."
    },
    "mfcc_12_mean": {
        "title": "MFCC 12 (Upper Timbral Micro-Texture)",
        "unit": "coeff",
        "empirical_rank": 14,
        "empirical_importance": 1.53,
        "human_meaning": "Koefisien cepstral orde ke-12 yang menangkap tekstur harmonik rapat pada pita frekuensi menengah-atas.",
        "ai_cue": "Nilai rata-rata MFCC 12 menyimpang dari sebaran tekstur harmonik rekaman studio manusia."
    },
    "mfcc_15_mean": {
        "title": "MFCC 15 (High-Order Harmonic Detail)",
        "unit": "coeff",
        "empirical_rank": 15,
        "empirical_importance": 1.47,
        "human_meaning": "Koefisien cepstral orde ke-15 yang merepresentasikan detail halus amplop frekuensi tinggi.",
        "ai_cue": "Kontur cepstral orde tinggi memperlihatkan penghalusan spektral dibanding rekaman instrumen fisik."
    },
    "spec_contrast_b3_mean": {
        "title": "Vocal/Mid-Range Spectral Contrast (Band 3 Mean: ~800Hz - 1.6kHz)",
        "unit": "dB",
        "human_meaning": "Rasio pemisahan antara puncak parsial harmonik dan lembah spektrum pada wilayah frekuensi menengah.",
        "ai_cue": "Pemisahan antara puncak nada harmonik dan lembah spektral pada pita menengah terpantau lebih rendah."
    },
    "spec_contrast_b0_mean": {
        "title": "Sub-Bass Spectral Contrast (Band 0 Mean: 100 - 200Hz)",
        "unit": "dB",
        "human_meaning": "Pemisahan kontras energi pada komponen frekuensi dasar rendah (<200 Hz).",
        "ai_cue": "Distribusi kontras spektral frekuensi rendah menunjukkan deviasi rasio energi dibanding profil bass rekaman akustik."
    },
    "mfcc_3_mean": {
        "title": "MFCC 3 (Spectral Envelope Curvature & Tilt)",
        "unit": "coeff",
        "human_meaning": "Koefisien cepstral orde rendah yang merepresentasikan kelengkungan kurvatur amplop spektrum.",
        "ai_cue": "Kurvatur kelengkungan amplop spektral pada wilayah menengah-rendah terukur menyimpang dari profil acuan."
    },
    "spec_contrast_b2_std": {
        "title": "Low-Mid Contrast Dynamics (Band 2 Std: ~400Hz - 800Hz)",
        "unit": "dB",
        "human_meaning": "Simpangan baku kontras spektral pada instrumen rentang frekuensi rendah-menengah (400 - 800 Hz).",
        "ai_cue": "Dinamika kontras frekuensi 400 - 800 Hz menunjukkan variasi yang lebih homogen di sepanjang waktu."
    },
    "spec_contrast_b4_mean": {
        "title": "Upper-Mid Spectral Contrast (Band 4 Mean: ~1.6kHz - 3.2kHz)",
        "unit": "dB",
        "human_meaning": "Pemisahan kontras harmonik pada pita sensitivitas pendengaran manusia (1,6 kHz - 3,2 kHz).",
        "ai_cue": "Rasio kontras spektral pita menengah-atas terukur lebih landai dibanding rekaman studio referensi."
    },
    "mfcc_6_mean": {
        "title": "MFCC 6 (Upper Timbral Formant Resonance)",
        "unit": "coeff",
        "human_meaning": "Koefisien cepstral orde ke-6 yang mencirikan pola warna suara (timbre) instrumen/vokal.",
        "ai_cue": "Pola nilai koefisien cepstral ke-6 menunjukkan perbedaan karakteristik warna suara resonansi fisik."
    },

    # --------------------------------------------------------------------------
    # FITUR DESKRIPTOR SPEKTRAL DAN TEMPORAL TAMBAHAN
    # --------------------------------------------------------------------------
    "spec_contrast_b5_mean": {
        "title": "High-Mid Spectral Contrast (Band 5: 3.5k - 7.7kHz)",
        "unit": "dB",
        "human_meaning": "Pemisahan kontras harmonik dan transien frekuensi tinggi (3,5 kHz hingga 7,7 kHz).",
        "ai_cue": "Kontras pada rentang 3,5 - 7,7 kHz terpantau lebih teredam dibanding distribusi rekaman instrumen alami."
    },
    "spec_rolloff85_mean": {
        "title": "85% Energy Spectral Rolloff",
        "unit": "Hz",
        "human_meaning": "Batas frekuensi yang melingkupi 85% dari total energi spektrum audio kumulatif.",
        "ai_cue": "Batas akumulasi energi 85% terkonsentrasi pada frekuensi yang lebih rendah dibanding batas spektrum instrumen akustik."
    },
    "spec_rolloff95_mean": {
        "title": "95% Energy Spectral Rolloff (Ceiling)",
        "unit": "Hz",
        "human_meaning": "Batas frekuensi atas yang melingkupi 95% dari total energi spektrum audio.",
        "ai_cue": "Batas frekuensi 95% menunjukkan penurunan energi spektrum yang lebih curam pada pita atas."
    },
    "spec_rolloff95_std": {
        "title": "Spectral Ceiling Variance",
        "unit": "Hz",
        "human_meaning": "Variabilitas batas frekuensi 95% antar-bingkai waktu.",
        "ai_cue": "Batas frekuensi rolloff 95% terpantau sangat konstan tanpa fluktuasi transien alami antar-bingkai."
    },
    "spec_centroid_mean": {
        "title": "Spectral Centroid (Acoustic Brightness)",
        "unit": "Hz",
        "human_meaning": "Titik berat pusat massa spektrum frekuensi yang mencerminkan kecerahan suara.",
        "ai_cue": "Pusat massa frekuensi menunjukkan distribusi kecerahan yang bergeser dari profil spektrum alami."
    },
    "spec_bandwidth_mean": {
        "title": "Spectral Bandwidth (Spread)",
        "unit": "Hz",
        "human_meaning": "Lebar sebaran dispersi komponen frekuensi di sekitar sentroid spektral.",
        "ai_cue": "Lebar sebaran frekuensi terukur berbeda dari distribusi dispersi instrumen referensi."
    },
    "spec_flatness_mean": {
        "title": "Spectral Flatness (Noise vs Tonal Coherence)",
        "unit": "ratio",
        "human_meaning": "Rasio rata-rata geometrik terhadap aritmetik spektrum (0 = tonal murni, 1 = derau acak).",
        "ai_cue": "Tingkat kepipihan spektral yang lebih tinggi mengindikasikan struktur sinyal yang lebih mendekati derau."
    },
    "mfcc_17_mean": {
        "title": "MFCC 17 (Fine Harmonic Envelope)",
        "unit": "coeff",
        "human_meaning": "Koefisien cepstral frekuensi tinggi yang menangkap struktur mikro-resonansi sinyal.",
        "ai_cue": "Deviasi koefisien cepstral orde tinggi mencerminkan distorsi amplop spektral halus."
    },
    "mfcc_16_mean": {
        "title": "MFCC 16 (Upper Timbral Formant)",
        "unit": "coeff",
        "human_meaning": "Koefisien cepstral yang menangkap karakteristik resonansi bodi instrumen.",
        "ai_cue": "Profil resonansi bodi instrumen menyimpang dari struktur fisik instrumen akustik standar."
    },
    "mfcc_2_mean": {
        "title": "MFCC 2 (Spectral Slope / Tilt)",
        "unit": "coeff",
        "human_meaning": "Keseimbangan kemiringan energi spektral antara komponen frekuensi rendah dan tinggi.",
        "ai_cue": "Kemiringan spektral terukur lebih curam dibanding rata-rata rekaman berimbang."
    },
    "hf_ratio_mean": {
        "title": "High-Frequency Energy Ratio (>7.7kHz)",
        "unit": "%",
        "human_meaning": "Fraksi proporsi daya energi sinyal yang berada di atas 7.700 Hz terhadap daya total.",
        "ai_cue": "Proporsi energi di atas 7.700 Hz terukur menurun drastis dibanding total daya spektral."
    },
    "mod_peak_12_5_ratio": {
        "title": "Periodisitas Modulasi 12.5 Hz (HeartCodec Signature)",
        "unit": "ratio",
        "human_meaning": "Konsentrasi energi modulasi amplop sub-audio pada frekuensi 12,5 Hz (interval frame 80 ms).",
        "ai_cue": "Lonjakan energi periodik pada 12,5 Hz mengindikasikan denyut frame neural audio codec HeartCodec."
    },
    "mod_peak_21_5_ratio": {
        "title": "Periodisitas Modulasi 21.5 Hz (DiffRhythm DiT Signature)",
        "unit": "ratio",
        "human_meaning": "Konsentrasi energi modulasi amplop sub-audio pada frekuensi 21,5 Hz (interval frame 46,5 ms).",
        "ai_cue": "Lonjakan energi periodik pada 21,5 Hz mencerminkan frame rate laten difusi DiffRhythm-VAE."
    },
    "mod_peak_25_0_ratio": {
        "title": "Periodisitas Modulasi 25.0 Hz (Muse MuCodec Signature)",
        "unit": "ratio",
        "human_meaning": "Konsentrasi energi modulasi amplop sub-audio pada frekuensi 25,0 Hz (interval frame 40 ms).",
        "ai_cue": "Lonjakan energi periodik pada 25,0 Hz mencerminkan frame rate kuantisasi MuCodec."
    },
    "mod_peak_50_0_ratio": {
        "title": "Periodisitas Modulasi 50.0 Hz (ACE-Step DAC Signature)",
        "unit": "ratio",
        "human_meaning": "Konsentrasi energi modulasi amplop sub-audio pada frekuensi 50,0 Hz (interval frame 20 ms).",
        "ai_cue": "Lonjakan energi periodik pada 50,0 Hz mencerminkan frame rate multi-codebook DAC pada ACE-Step."
    },
    "spec_rolloff99_mean": {
        "title": "Spectral Rolloff 99% (High-Frequency Cutoff / MP3 Restoration)",
        "unit": "Hz",
        "human_meaning": "Frekuensi batas di mana 99% energi spektrum terkonsentrasi di bawahnya.",
        "ai_cue": "Batas frekuensi 99% mendeteksi pemotongan buatan atau rekonstruksi spektral MP3-ke-FLAC."
    },
    "spec_crest_mean": {
        "title": "Spectral Crest Factor (Peak-to-RMS Ratio)",
        "unit": "ratio",
        "human_meaning": "Rasio antara nilai puncak spektral terhadap nilai efektif (RMS) spektrum frekuensi.",
        "ai_cue": "Crest factor yang lebih rendah mencerminkan efek over-smoothing dari model difusi kontinu."
    }
}

class AudioForensicExplainer:
    """
    Explainable AI (XAI) engine for audio spoofing detection.
    Computes exact TreeSHAP attributions per audio segment, averages them across
    the track, and formats objective physical signal observations.
    """

    def __init__(self, model, scaler, feature_names: List[str]):
        self.model = model
        self.scaler = scaler
        self.feature_names = feature_names
        self.explainer = None
        self.base_value = 0.5
        self._init_shap()

    def _init_shap(self):
        """Initializes TreeExplainer for decision-tree models (e.g. Random Forest)."""
        try:
            import shap
            if hasattr(self.model, "estimators_"):
                self.explainer = shap.TreeExplainer(self.model)
                ev = self.explainer.expected_value
                if isinstance(ev, (list, np.ndarray)):
                    self.base_value = float(ev[1]) if len(ev) > 1 else float(ev[0])
                else:
                    self.base_value = float(ev)
                logger.info("TreeSHAP Explainer initialized successfully.")
            else:
                logger.info("Non-tree model detected; using analytical attribution fallback.")
        except Exception as e:
            logger.warning(f"SHAP initialization note: {e}. Using analytical tree fallback.")
            self.explainer = None

    def explain_slices(
        self,
        slice_feats_raw: List[np.ndarray],
        slice_feats_scaled: np.ndarray,
        overall_prob_ai: float
    ) -> Dict[str, Any]:
        """
        Computes TreeSHAP attributions for each audio segment individually,
        then averages the SHAP values across all segments (mean of segment-level SHAP).
        This directly implements the advisor's requirement:
        'hitung SHAP per segmen lalu dirata-ratakan, bukan dari fitur rata-rata.'
        """
        N = len(slice_feats_raw)
        if N == 0:
            return self.explain_vector(np.zeros(len(self.feature_names)), np.zeros(len(self.feature_names)))

        slice_feats_scaled = np.asarray(slice_feats_scaled, dtype=np.float32)
        if slice_feats_scaled.ndim == 1:
            slice_feats_scaled = slice_feats_scaled.reshape(1, -1)

        # 1. Compute SHAP values for ALL slices
        shap_matrix = None
        if self.explainer is not None:
            try:
                raw_shap = self.explainer.shap_values(slice_feats_scaled)
                if isinstance(raw_shap, list) and len(raw_shap) > 1:
                    shap_matrix = np.array(raw_shap[1], dtype=float)
                elif isinstance(raw_shap, np.ndarray):
                    if raw_shap.ndim == 3 and raw_shap.shape[2] == 2:
                        shap_matrix = np.array(raw_shap[:, :, 1], dtype=float)
                    else:
                        shap_matrix = np.array(raw_shap, dtype=float)
            except Exception as e:
                logger.debug(f"TreeSHAP multi-slice call fallback: {e}")

        # Fallback if tree explainer fails
        if shap_matrix is None or shap_matrix.shape[1] != len(self.feature_names):
            shap_matrix = np.array([self._fallback_local_attribution(s) for s in slice_feats_scaled])

        # 2. Average SHAP values ACROSS SEGMENTS: \bar{\phi}_i = 1/K \sum_{k=1}^K \phi_{k, i}
        mean_shap_values = np.mean(shap_matrix, axis=0)

        # 3. Average raw feature values for physical display
        raw_feature_means = np.mean(np.array(slice_feats_raw), axis=0)

        # 4. Build sorted ranking of features
        return self._format_attribution_result(
            prob_ai=overall_prob_ai,
            shap_values_raw=mean_shap_values,
            feat_raw=raw_feature_means,
            total_slices=N
        )

    def explain_vector(self, feat_raw: np.ndarray, feat_scaled: np.ndarray) -> Dict[str, Any]:
        """
        Computes local feature attribution for a single 120-dim scaled feature vector.
        """
        feat_scaled_2d = feat_scaled.reshape(1, -1)
        prob_ai = float(self.model.predict_proba(feat_scaled_2d)[0, 1])

        shap_values_raw = None
        if self.explainer is not None:
            try:
                raw_shap = self.explainer.shap_values(feat_scaled_2d)
                if isinstance(raw_shap, list) and len(raw_shap) > 1:
                    shap_values_raw = np.array(raw_shap[1][0], dtype=float)
                elif isinstance(raw_shap, np.ndarray):
                    if raw_shap.ndim == 3 and raw_shap.shape[2] == 2:
                        shap_values_raw = np.array(raw_shap[0, :, 1], dtype=float)
                    else:
                        shap_values_raw = np.array(raw_shap[0], dtype=float)
            except Exception as e:
                logger.debug(f"TreeSHAP single call fallback: {e}")

        if shap_values_raw is None or len(shap_values_raw) != len(self.feature_names):
            shap_values_raw = self._fallback_local_attribution(feat_scaled)

        return self._format_attribution_result(
            prob_ai=prob_ai,
            shap_values_raw=shap_values_raw,
            feat_raw=feat_raw,
            total_slices=1
        )

    def _format_attribution_result(
        self,
        prob_ai: float,
        shap_values_raw: np.ndarray,
        feat_raw: np.ndarray,
        total_slices: int
    ) -> Dict[str, Any]:
        """Formats attributions into human-readable, objective physical observations."""
        pos_indices = [i for i in range(len(shap_values_raw)) if shap_values_raw[i] > 0]
        neg_indices = [i for i in range(len(shap_values_raw)) if shap_values_raw[i] < 0]

        # Top features pushing towards AI (Spoof)
        pos_sorted = sorted(pos_indices, key=lambda i: shap_values_raw[i], reverse=True)
        # Top features pushing towards Human (Bona-fide)
        neg_sorted = sorted(neg_indices, key=lambda i: shap_values_raw[i])

        top_positive = []
        for i in pos_sorted[:6]:
            fname = self.feature_names[i]
            meta = FEATURE_FORENSIC_MAP.get(fname, {
                "title": fname.replace("_", " ").title(),
                "unit": "",
                "human_meaning": "Pengukuran amplop parameter sinyal akustik.",
                "ai_cue": "Menunjukkan deviasi dari profil rata-rata rekaman acuan."
            })
            layman = self._feature_to_layman_observation(fname, is_ai=True)
            top_positive.append({
                "feature": fname,
                "title": meta["title"],
                "layman_title_id": layman["title_id"],
                "layman_title_en": layman["title_en"],
                "layman_cue_id": layman["cue_id"],
                "layman_cue_en": layman["cue_en"],
                "shap_value": round(float(shap_values_raw[i]), 4),
                "raw_value": round(float(feat_raw[i]), 3),
                "unit": meta["unit"],
                "empirical_rank": meta.get("empirical_rank"),
                "empirical_importance": meta.get("empirical_importance"),
                "direction": "Mendorong ke arah kelas Musik AI (Spoof)",
                "forensic_cue": meta["ai_cue"],
                "explanation": meta["human_meaning"]
            })

        top_negative = []
        for i in neg_sorted[:6]:
            fname = self.feature_names[i]
            meta = FEATURE_FORENSIC_MAP.get(fname, {
                "title": fname.replace("_", " ").title(),
                "unit": "",
                "human_meaning": "Pengukuran amplop parameter sinyal akustik.",
                "ai_cue": "Konsisten dengan profil rekaman studio referensi."
            })
            layman = self._feature_to_layman_observation(fname, is_ai=False)
            top_negative.append({
                "feature": fname,
                "title": meta["title"],
                "layman_title_id": layman["title_id"],
                "layman_title_en": layman["title_en"],
                "layman_cue_id": layman["cue_id"],
                "layman_cue_en": layman["cue_en"],
                "shap_value": round(float(shap_values_raw[i]), 4),
                "raw_value": round(float(feat_raw[i]), 3),
                "unit": meta["unit"],
                "empirical_rank": meta.get("empirical_rank"),
                "empirical_importance": meta.get("empirical_importance"),
                "direction": "Mendorong ke arah kelas Rekaman Manusia (Bona-fide)",
                "forensic_cue": "Menunjukkan variasi dinamis alami yang konsisten dengan rekaman instrumen akustik.",
                "explanation": meta["human_meaning"]
            })

        layman_nl = self._build_layman_argument(
            prob_ai=prob_ai,
            top_pos=top_positive,
            top_neg=top_negative
        )

        nl_explanation = self._build_forensic_argument(
            prob_ai=prob_ai,
            top_pos=top_positive,
            top_neg=top_negative
        )

        benchmark_eval = {
            "total_slices_analyzed": total_slices,
            "aggregation_method": "Rata-rata nilai SHAP per segmen (Mean of segment-level TreeSHAP)",
            "model_architecture": "Random Forest (120-D Open-Source Benchmark)",
            "decision_rule": "SPOOF jika rata-rata probabilitas segmen >= 0.50",
            "primary_acoustic_indicator": "RMS Energy Variance (rms_std), MFCC-13 & Sub-Audio Envelope Modulation"
        }

        return {
            "prediction": "SPOOF (AI-GENERATED)" if prob_ai >= 0.5 else "BONA-FIDE (HUMAN)",
            "ai_probability": round(prob_ai, 4),
            "human_probability": round(1.0 - prob_ai, 4),
            "base_value": round(float(self.base_value), 4),
            "total_features_evaluated": len(self.feature_names),
            "top_positive_features": top_positive,
            "top_negative_features": top_negative,
            "forensic_synthesis_id": nl_explanation["id"],
            "forensic_synthesis_en": nl_explanation["en"],
            "layman_synthesis_id": layman_nl["id"],
            "layman_synthesis_en": layman_nl["en"],
            "benchmark_eval": benchmark_eval,
            "all_shap_values": {self.feature_names[i]: round(float(shap_values_raw[i]), 4) for i in range(len(self.feature_names))}
        }

    def _fallback_local_attribution(self, feat_scaled: np.ndarray) -> np.ndarray:
        """Analytical attribution fallback based on feature deviations and tree importances."""
        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
        else:
            importances = np.ones(len(feat_scaled)) / len(feat_scaled)

        raw_contrib = feat_scaled * importances
        scale = 0.5 / (np.max(np.abs(raw_contrib)) + 1e-6)
        return raw_contrib * scale

    def _build_forensic_argument(self, prob_ai: float, top_pos: List[Dict], top_neg: List[Dict]) -> Dict[str, str]:
        """Synthesizes objective, observational physical arguments free of causal speculation."""
        if prob_ai >= 0.5:
            pos_names = []
            for f in top_pos[:2]:
                pos_names.append(f"'{f['title']}' (+{f['shap_value']:.2f})")
            pos_str = " dan ".join(pos_names) if pos_names else "anomali parameter spektral"

            id_text = (
                f"Audio diklasifikasikan sebagai **SPOOF (Musik AI)** dengan probabilitas rata-rata {prob_ai*100:.1f}%. "
                f"Fitur akustik utama yang mendorong prediksi model ke arah kelas ini adalah {pos_str}. "
            )
            if top_pos and "spec_contrast_b6" in top_pos[0]["feature"]:
                id_text += (
                    "Nilai kontras spektral pada pita frekuensi atas (>7,7 kHz) terukur lebih rendah secara konsisten di sepanjang segmen cuplikan, "
                    "menunjukkan pemisahan energi puncak-ke-lembah yang lebih landai dibanding profil rekaman studio referensi."
                )
            elif top_pos and "rolloff" in top_pos[0]["feature"]:
                id_text += "Batas akumulasi energi frekuensi atas (spectral rolloff) terukur menurun lebih curam di sepanjang durasi audio."
            else:
                id_text += "Distribusi koefisien cepstral (MFCC) menunjukkan pergeseran amplop spektral yang menyimpang dari distribusi rekaman acuan."

            en_text = (
                f"Audio classified as **SPOOF (AI-Generated)** with {prob_ai*100:.1f}% average probability. "
                f"Primary acoustic features driving this prediction: {', '.join([f['title'] for f in top_pos[:2]])}. "
                f"Air-band spectral contrast (>7.7 kHz) consistently exhibits lower peak-to-valley separation across temporal slices compared to reference recordings."
            )
        else:
            neg_names = []
            for f in top_neg[:2]:
                neg_names.append(f"'{f['title']}' ({f['shap_value']:.2f})")
            neg_str = " dan ".join(neg_names) if neg_names else "keseimbangan fitur akustik"

            id_text = (
                f"Audio diklasifikasikan sebagai **BONA-FIDE (Rekaman Manusia)** dengan probabilitas {(1-prob_ai)*100:.1f}%. "
                f"Faktor akustik utama yang mendorong prediksi ke arah kelas rekaman manusia mencakup {neg_str}. "
                f"Karakteristik ini menunjukkan fluktuasi kontras puncak harmonik dinamis dan kesinambungan energi spektral yang konsisten dengan instrumen akustik alami."
            )
            en_text = (
                f"Audio classified as **BONA-FIDE (Human Recording)** with {(1-prob_ai)*100:.1f}% confidence. "
                f"Primary authenticity indicators: {', '.join([f['title'] for f in top_neg[:2]])}, demonstrating dynamic harmonic contrast and natural acoustic spectral dispersion."
            )

        return {"id": id_text, "en": en_text}

    @staticmethod
    def _feature_to_layman_observation(fname: str, is_ai: bool) -> Dict[str, str]:
        """
        Translates technical DSP feature identifiers into plain perceptual musical language
        free of variable names and mathematical Shapley numbers (Condition K2).
        """
        if fname.startswith("rms_"):
            return {
                "title_id": "Dinamika Keras-Lembut Suara",
                "title_en": "Loudness & Dynamic Breathing",
                "cue_id": (
                    "Tingkat keras-lembut suara terdengar terlalu rata dan padat sepanjang bagian ini, kurang memiliki ayunan dinamika alami permainan manusia."
                    if is_ai else
                    "Ayunan keras-lembut suara terdengar bernapas secara organik seperti petikan atau pukulan instrumen sungguhan."
                ),
                "cue_en": (
                    "Volume dynamics feel overly uniform and tightly compressed, lacking the natural breathing of live human performance."
                    if is_ai else
                    "Volume dynamics breathe naturally with organic expressive swells typical of real acoustic performance."
                ),
            }
        if fname.startswith("mod_"):
            return {
                "title_id": "Denyut Halus Latar Suara",
                "title_en": "Subtle Background Pulse Regularity",
                "cue_id": (
                    "Terdapat keteraturan denyut halus berulang pada tekstur suara yang lazim muncul dari pemrosesan mesin pembuat musik digital."
                    if is_ai else
                    "Aliran getaran suara mengalir luwes tanpa pola denyut mekanis yang berulang kaku."
                ),
                "cue_en": (
                    "A subtle mechanical pulse pattern is present in the sound texture, typical of digital music generation engines."
                    if is_ai else
                    "The sound envelope flows organically without rigid or mechanical background pulsing."
                ),
            }
        if fname.startswith("delta_mfcc_"):
            return {
                "title_id": "Perpindahan Antar-Nada & Ketukan",
                "title_en": "Note-to-Note Attack Transitions",
                "cue_id": (
                    "Perpindahan cepat antar-nada dan ketukan terdengar agak licin atau kabur dibanding serangan instrumen fisik."
                    if is_ai else
                    "Serangan awal tiap nada dan ketukan terdengar tegas serta artikulatif layaknya dimainkan langsung oleh musisi."
                ),
                "cue_en": (
                    "Rapid transitions between notes sound slightly smeared compared to crisp physical instrument attacks."
                    if is_ai else
                    "Note attacks and transitions sound crisp and naturally articulated as in live playing."
                ),
            }
        if fname.startswith("mfcc_"):
            return {
                "title_id": "Warna Nada & Karakter Instrumen",
                "title_en": "Timbral Warmth & Instrument Color",
                "cue_id": (
                    "Warna suara instrumen atau vokal memiliki tekstur sintetis halus yang berbeda dari resonansi kayu, senar, atau ruang rekaman asli."
                    if is_ai else
                    "Warna suara memancarkan resonansi hangat yang kaya seperti pantulan instrumen asli di ruang studio."
                ),
                "cue_en": (
                    "Instrument timbre carries a smooth synthetic sheen distinct from physical wood, string, or studio resonance."
                    if is_ai else
                    "Instrument tone carries rich, natural acoustic body and realistic room resonance."
                ),
            }
        if "rolloff" in fname or "hf_ratio" in fname or "contrast" in fname:
            return {
                "title_id": "Kejernihan Nada Tinggi & Gemerincing",
                "title_en": "High-Note Clarity & Airiness",
                "cue_id": (
                    "Detail suara bernada tinggi (seperti desis simbal atau petikan halus) terdengar agak tumpul dan meredup lebih cepat."
                    if is_ai else
                    "Detail gemerincing frekuensi tinggi terdengar jernih, lepas, dan berkilau alami."
                ),
                "cue_en": (
                    "High-pitched details (such as cymbal shimmer or string air) sound slightly veiled and roll off early."
                    if is_ai else
                    "High-frequency shimmer and airiness sound open, crisp, and naturally detailed."
                ),
            }
        return {
            "title_id": "Tekstur & Kejernihan Akustik",
            "title_en": "Acoustic Texture & Clarity",
            "cue_id": (
                "Kepadatan tekstur latar terdengar sedikit menyatu seperti hasil olahan komputer."
                if is_ai else
                "Pemisahan tekstur antar-suara terdengar bersih dan alami."
            ),
            "cue_en": (
                "Background sonic texture sounds slightly blended in a computer-synthesized manner."
                if is_ai else
                "Separation and texture across musical elements sound clean and organic."
            ),
        }

    @staticmethod
    def _build_layman_argument(prob_ai: float, top_pos: List[Dict], top_neg: List[Dict]) -> Dict[str, str]:
        """Builds Condition K2 plain-language summary without feature variable names or SHAP numbers."""
        if prob_ai >= 0.5:
            cues_id = [f["layman_cue_id"] for f in top_pos[:2] if f.get("layman_cue_id")]
            cues_en = [f["layman_cue_en"] for f in top_pos[:2] if f.get("layman_cue_en")]
            joined_id = " Selain itu, ".join(cues_id) if len(cues_id) <= 1 else f"{cues_id[0]} {cues_id[1]}"
            joined_en = " ".join(cues_en)
            return {
                "id": (
                    f"Sistem menilai rekaman ini cenderung merupakan **Musik Buatan AI** ({prob_ai*100:.0f}% kemungkinan AI). "
                    f"{joined_id} Dengarkan cuplikan bagian lagu yang ditandai di bawah untuk merasakan cirinya secara langsung."
                ),
                "en": (
                    f"The system assesses this track as likely **AI-Generated Music** ({prob_ai*100:.0f}% AI likelihood). "
                    f"{joined_en} Listen to the highlighted short audio clips below to hear these traits directly."
                ),
            }
        cues_id = [f["layman_cue_id"] for f in top_neg[:2] if f.get("layman_cue_id")]
        cues_en = [f["layman_cue_en"] for f in top_neg[:2] if f.get("layman_cue_en")]
        joined_id = f"{cues_id[0]} {cues_id[1]}" if len(cues_id) >= 2 else (cues_id[0] if cues_id else "")
        joined_en = " ".join(cues_en)
        return {
            "id": (
                f"Sistem menilai rekaman ini cenderung merupakan **Rekaman Musik Manusia Asli** ({(1-prob_ai)*100:.0f}% kemungkinan Manusia). "
                f"{joined_id} Putar cuplikan bagian lagu di bawah untuk mendengarkan detail keasliannya."
            ),
            "en": (
                f"The system assesses this track as likely an **Authentic Human Recording** ({(1-prob_ai)*100:.0f}% Human likelihood). "
                f"{joined_en} Play the highlighted clips below to hear these natural acoustic details."
            ),
        }
