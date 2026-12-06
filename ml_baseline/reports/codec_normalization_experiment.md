# Laporan Eksperimen Penyeragaman Kodek Sejati (MP3 128 kbps CBR) & Stabilitas TreeSHAP (CU2)

> **Tanggal Eksperimen:** `2026-12-06 04:53:22`  
> **Protokol CU2.1:** Dekode gelombang mentah $\to$ Re-encode seragam **FFmpeg `libmp3lame -b:a 128k` CBR** $\to$ Dekode mono `22.050 Hz` $\to$ Normalisasi **EBU R128 (`-14,0 LUFS`)** $\to$ *True-Peak Limiter* **`-1,0 dBTP`** $\to$ Kuantisasi **WAV PCM 16-bit** (`120` fitur akustik & modulasi).  
> **Partisi & Statistik CU2.2:** *Stratified Track-Level Grouping* identik + *Cluster Bootstrap per Lagu* (`95% CI`, 5 *seed*).

---

## 1. Perbandingan Performa Sebelum vs Sesudah Penyeragaman Kodek MP3 128k & -14 LUFS

| Kondisi Audio | Model | Balanced Acc (95% CI) | ROC-AUC (95% CI) | Akurasi | F1-Score | EER |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Raw (Wadah & LUFS Asli)** | Logistic Regression | 84.50% (71.1–96.7%) | 95.15% (87.4–99.4%) | 84.50% | 85.97% | 12.50% |
| | **Random Forest** | **82.50%** (65.5–95.6%) | **92.29%** (78.5–100.0%) | 82.50% | 82.93% | 16.00% |
| **2. Standardized (MP3 128k + -14 LUFS)** | Logistic Regression | 86.00% (74.3–96.6%) | 95.79% (88.5–99.7%) | 86.00% | 87.04% | 11.00% |
| | **Random Forest** | **84.50%** (67.5–97.0%) | **93.66%** (81.3–100.0%) | 84.50% | 85.17% | 15.00% |

- **Proporsi Trek Terkena *True-Peak Limiter* (`-1,0 dBTP`):** Bona-fide = `100.0%`, Spoof = `93.75%`.
- **Tafsir Pra-Registrasi:** *AUC 0.70-0.94: Sebagian pemisahan awal berasal dari kodek/kenyaringan, namun sinyal intrinsik sintesis AI tetap bertahan signifikan.*

---

## 2. Stabilitas Peringkat Atribusi TreeSHAP & Pergeseran Frekuensi Tinggi (CU2.3)

- **Korelasi Peringkat Spearman ($\rho$):** `0.9202` ($p = 6.810e-50$)
- **Korelasi Peringkat Kendall ($\tau$):** `0.7557` ($p = 1.914e-34$)
- **Porsi Atribusi SHAP Frekuensi Tinggi (`hf_ratio` & `spec_rolloff`):**
  - Sebelum Penyeragaman (Raw): `7.83%`
  - Sesudah Penyeragaman (MP3 128k CBR + -14 LUFS): `7.03%` ($\Delta = -0.80\%$)

### 5 Fitur TreeSHAP Teratas Sesudah Penyeragaman Kodek MP3 128k CBR:
1. `mod_energy_std` (`mean(|SHAP|)` = `0.05319`)
1. `rms_std` (`mean(|SHAP|)` = `0.04087`)
1. `rms_mean` (`mean(|SHAP|)` = `0.03392`)
1. `mfcc_7_mean` (`mean(|SHAP|)` = `0.02939`)
1. `mfcc_13_mean` (`mean(|SHAP|)` = `0.02212`)

---

## 3. Catatan Keterbatasan & Ancaman Validitas (CU2.4)
Penyeragaman kodek ke MP3 128 kbps CBR menyamakan batas pemotongan pita atas (*low-pass cutoff* ~16 kHz) dan derau kuantisasi MDCT pada kedua kelas, namun secara fisik tidak menghapus 100% residu kompresi generasi pertama (*double compression / transcode artifact*) apabila berkas sumber awal sudah berasal dari wadah kompresi *lossy*.
