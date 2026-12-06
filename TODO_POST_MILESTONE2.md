# To-Do List Pengembangan Pasca Milestone 2 (`milestone2-model_limitation`)

> **Status:** ✅ **SELESAI (2026-12-06)**

Dokumen ini merangkum penyelesaian seluruh butir lanjutan setelah pipeline **120-D Acoustic & Modulation Features** (korpus *open-source*: ACE-Step, HeartMuLa, DiffRhythm, Muse vs MUSDB18) dan pelatihan **PyTorch `DeepAudioClassifier`**.

---

## Prioritas 1 — Kebersihan Git, Environment & Verifikasi Backend

- [x] **Rapikan Tracking Cache Python & Perubahan Kerja**
  - Seluruh 27 file biner `*.pyc` pada `backend/` dan `ml_baseline/` telah dihapus dari tracking Git (`git rm --cached`), dan `.gitignore` telah diverifikasi mengabaikan `__pycache__/` serta `*.py[cod]`.
- [x] **Verifikasi Virtual Environment & Jalankan Tes Backend**
  - Diverifikasi pada environment `.venv` (`C:\Users\asus\Documents\SKRIPSI\.venv\Scripts\python.exe`): `test_backend.py`, `/api/upload`, `/api/analyze-local-path`, dan `/api/explain/{file_id}` berjalan penuh dengan 120 dimensi fitur dan TreeSHAP.

---

## Prioritas 2 — Sinkronisasi Frontend & Dokumentasi

- [x] **Perbarui Label & Copywriting Frontend (`frontend/`)**
  - `frontend/xai.html`, `frontend/js/xai.js`, `xaiNavbar.js`, `xaiVerdict.js`, `xaiMetadata.js`, `xaiUploader.js`, dan `xaiSignificantFeatures.js` telah disinkronkan ke **120 fitur akustik & modulasi** serta tolok ukur korpus *open-source* (3.750 segmen, 150 lagu).
- [x] **Perbarui `README.md`**
  - `README.md` telah diperbarui dengan taksonomi 120 fitur, hasil tolok ukur *open-source* (`Random Forest` 98.21% Acc / EER 2.00%), PyTorch `DeepAudioClassifier` (98.67% ± 0.94% 5-Fold CV), serta alur kerja multi-kelas & XAI adaptif.

---

## Prioritas 3 — Pengembangan Teknis & Eksperimen Lanjutan

- [x] **Integrasi Opsi Model PyTorch ke Backend & UI**
  - Dibuat `pytorch_training/pytorch_adapter.py` (`DeepAudioClassifier` v3 ResMLP) dan diintegrasikan ke `ml_baseline/predict.py`, `GET /api/explain/{file_id}?model=rf|pytorch|both`, serta strip *Neural Cross-Check* pada UI `xai.html`.
- [x] **Penyeragaman Kodek Sejati & Uji Stabilitas SHAP (Tindak Lanjut CU2)**
  - Diimplementasikan di `ml_baseline/normalization.py` (`transcode_mp3_128k_and_normalize`: FFmpeg `libmp3lame -b:a 128k` CBR $\to$ 22.050 Hz mono $\to$ EBU R128 `-14.0 LUFS` + limiter `-1.0 dBTP` $\to$ WAV PCM 16-bit) dan dievaluasi di `ml_baseline/benchmark_codec_bias.py` (800 segmen, 32 lagu):
    - Random Forest ROC-AUC meningkat dari `92.29%` menjadi **`93.66%`** (95% cluster bootstrap CI).
    - Stabilitas peringkat TreeSHAP: **Spearman $\rho = 0.9202$** ($p = 6.81 \times 10^{-50}$), **Kendall $\tau = 0.7557$** ($p = 1.91 \times 10^{-34}$); fitur #1 bergeser ke `mod_energy_std` (`8.64%`).
- [x] **Atribusi Multi-Kelas Asal Generator (Saran Bab 5)**
  - Diimplementasikan di `ml_baseline/multiclass_attribution.py` (5 kelas: `BONAFIDE`, `ACESTEP`, `DIFFRHYTHM`, `HEARTMULA`, `MUSE`):
    - Akurasi uji terisolasi lagu **`97.80%`** (Macro OvR ROC-AUC **`99.89%`**) dan 5-Fold `StratifiedGroupKFold` **`98.48% ± 0.74%`**.
    - Model disimpan di `ml_baseline/models/multiclass_generator_classifier.joblib` dan terhubung langsung ke inferensi live.
- [x] **XAI Multi-Stem & Mode Penjelasan Adaptif (Saran Bab 5)**
  - Ditambahkan komponen `frontend/js/components/xaiStems.js` untuk dekomposisi Demucs v4 & inspeksi TreeSHAP per stem (`vocals`, `drums`, `bass`, `other`, `mixture`) serta badge TreeSHAP pada `stems.js`.
  - Diimplementasikan sakelar **Expert Mode (K1)** vs **Layman Mode (K2)** lengkap dengan narasi musikal awam (bebas nama variabel/angka SHAP) dan pemutar 2–3 cuplikan pendek 5 detik.

---

## Prioritas 4 — Penuntasan Naskah Skripsi (`misc/thesis/`)

- [x] **Tindak Lanjut Catatan Pembimbing & Fitur Nusantara**
  - Dibuat `ml_baseline/traditional_nusantara_features.py` (penyimpangan penalaan 12-TET dalam sen, rasio layangan *ombak* 2–8 Hz, dan inharmonisitas nada atas logam/kayu).
  - Dilengkapi `ml_baseline/data/controlled_pairs/pairs_metadata.json`, Bab 3 (`03-bab3.tex`), Bab 4 (`04-bab4.tex`), Bab 5 (`05-bab5.tex`), serta Lampiran 1 & Lampiran 2 (`lampiran.tex`: tabel metadata lengkap 5 pasangan & protokol kaji etik / *informed consent* / *appropriate reliance* K0/K1/K2).
- [x] **Pembersihan `\todo` & Daftar Notasi LaTeX**
  - Disusun lengkap `misc/thesis/src/00-front_matter/daftar-notasi.tex` sesuai urutan abjad pedoman UI, serta dibersihkan `06-bab6.tex` dan `99-kesimpulan.tex` (`0` tag `\todo` tersisa).
- [x] **Regenerasi Figur & Kompilasi PDF**
  - Seluruh 14 figur publikasi (`fig_3_1` s.d. `fig_4_11`, PNG 300 DPI + PDF vektor) berhasil diregenerasi, `misc/thesis/thesis.pdf` (1.27 MB) berhasil dikompilasi tanpa error melalui Tectonic, dan `thesis_overleaf_export.zip` telah diperbarui.
