# Laporan Eksperimen Atribusi Multi-Kelas Asal Arsitektur Generator

**Tanggal Eksekusi:** `2026-12-06 04:51:46`  
**Cakupan Kelas (5 Kelas):** `BONAFIDE` (MUSDB18), `ACESTEP` (50,0 Hz DAC), `DIFFRHYTHM` (21,5 Hz VAE), `HEARTMULA` (12,5 Hz HeartCodec), `MUSE` (25,0 Hz MuCodec)  
**Skema Isolasi Lagu:** Stratified Track-Level Split (`2750` latih / `1000` uji dari `150` lagu unik) & 5-Fold `StratifiedGroupKFold`.

---

## 1. Perbandingan Model Klasifikasi Multi-Kelas (5 Kelas)

| Arsitektur Model | Akurasi | Balanced Acc | Macro F1-Score | Macro OvR ROC-AUC | Waktu Latih |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Multi-Class Champion)** | 97.80% | 97.80% | 97.77% | 99.89% | 0.546s |
| **Extra Trees** | 98.40% | 98.40% | 98.39% | 99.96% | 0.410s |
| **HistGradientBoosting** | 97.10% | 97.10% | 97.06% | 99.95% | 3.090s |
| **MLP Neural Network** | 96.50% | 96.50% | 96.43% | 99.87% | 1.687s |

- **Validasi Silang 5-Fold `StratifiedGroupKFold` (Random Forest):** Akurasi = **`98.48% ± 0.74%`**, Macro-F1 = **`98.47% ± 0.75%`**.

---

## 2. Performa Atribusi Per Keluarga Generator (Champion Model)

| Kelas / Arsitektur | Precision | Recall (Sensitivitas) | F1-Score | Segmen Uji |
| :--- | :---: | :---: | :---: | :---: |
| **Bona-fide (Human Studio)** | 98.90% | 90.00% | 94.24% | 200 |
| **ACE-Step v1.5 (50.0 Hz DAC)** | 93.84% | 99.00% | 96.35% | 200 |
| **DiffRhythm DiT (21.5 Hz VAE)** | 99.01% | 100.00% | 99.50% | 200 |
| **HeartMuLa (12.5 Hz HeartCodec)** | 99.50% | 100.00% | 99.75% | 200 |
| **Muse (25.0 Hz MuCodec)** | 98.04% | 100.00% | 99.01% | 200 |

---

## 3. Uji Ablasi Fitur Periodisitas Modulasi Sub-Audio (6 Dimensi)

- **Tanpa Fitur Modulasi (114-D DSP Standar):** Akurasi = `97.80%`, Macro-F1 = `97.78%`
- **Dengan Fitur Modulasi Kodek (120-D Penuh):** Akurasi = **`97.80%`**, Macro-F1 = **`97.77%`**
- **Total Kontribusi Importance 6 Fitur Modulasi (`mod_*`):** `6.17%`

### 10 Fitur Pembeda Antar-Generator Teratas:
1. `delta_mfcc_2_std`: **2.82%**
2. `spec_contrast_b1_std`: **2.7%**
3. `spec_rolloff99_std`: **2.67%**
4. `spec_contrast_b3_std`: **2.55%**
5. `spec_centroid_mean`: **2.44%**
6. `mfcc_2_mean`: **2.43%**
7. `rms_mean`: **2.37%**
8. `spec_flatness_mean`: **2.2%**
9. `spec_rolloff99_mean`: **2.16%**
10. `spec_contrast_b0_std`: **2.08%**
