# Laporan Log Pelatihan & Perkembangan Model PyTorch (`DeepAudioClassifier`)

> **Tanggal Eksekusi:** `2026-12-03 01:35:53`  
> **Framework:** `PyTorch 2.14.0+cpu` (`cpu`)  
> **Dataset:** `3750` segmen audio (`120` fitur akustik) dari `150` lagu unik  
> **Skema Isolasi Lagu:** Track-Level Grouping (`2800` latih / `950` uji) & `5`-Fold `StratifiedGroupKFold`

---

## 1. Ringkasan Konfigurasi Hyperparameter Pelatihan

| Parameter | Nilai / Spesifikasi |
| :--- | :--- |
| **Arsitektur Utama (v3)** | `DeepAudioClassifier` (4-Layer Residual MLP: `120 -> 256 -> 128 -> 64 -> 32 -> 1`) |
| **Jumlah Parameter Terlatih** | `91,649` parameter |
| **Optimizer & Weight Decay** | `AdamW` (`lr=0.0003`, `weight_decay=0.01`) |
| **Learning Rate Scheduler** | `CosineAnnealingLR` (`eta_min=1e-05`) |
| **Fungsi Loss** | `BCEWithLogitsLoss` + Gradient Clipping (`max_norm=2.0`) |
| **Jumlah Epoch & Batch Size** | `80` Epochs, Batch Size `64`, Seed `42` |

---

## 2. Perkembangan Antar-Generasi Arsitektur Model PyTorch

| Generasi Model | Parameter | Best Epoch | Val Loss | Accuracy | Balanced Acc | F1-Score | ROC-AUC | EER (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1: ShallowAudioClassifier** (1-Layer MLP) | 7,809 | 59 | 0.2379 | 94.84% | 92.51% | 96.53% | 98.72% | 4.90% |
| **v2: DeepMLPClassifier** (4-Layer + BN/Dropout) | 75,201 | 39 | 0.2036 | 96.74% | 95.21% | 97.80% | 99.52% | 1.96% |
| **v3: DeepAudioClassifier** (4-Layer + Residual Skip) | 91,649 | 65 | 0.1914 | 97.58% | 96.69% | 98.36% | 99.63% | 2.34% |

---

## 3. Hasil Validasi Silang 5-Fold `StratifiedGroupKFold` (`DeepAudioClassifier`)

| Fold | Best Epoch | Val Loss | Accuracy | Balanced Acc | Precision | Recall | F1-Score | ROC-AUC | EER (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 50 | 0.1459 | 99.73% | 99.33% | 99.67% | 100.00% | 99.83% | 100.00% | 0.00% |
| **Fold 2** | 56 | 0.1881 | 97.33% | 93.33% | 96.77% | 100.00% | 98.36% | 99.90% | 2.08% |
| **Fold 3** | 73 | 0.1497 | 99.60% | 99.00% | 99.50% | 100.00% | 99.75% | 100.00% | 0.08% |
| **Fold 4** | 73 | 0.1795 | 97.87% | 94.67% | 97.40% | 100.00% | 98.68% | 100.00% | 0.00% |
| **Fold 5** | 68 | 0.1635 | 98.80% | 97.00% | 98.52% | 100.00% | 99.26% | 99.96% | 0.42% |
| **Mean ± SD** | — | — | **98.67% ± 0.94%** | **96.67% ± 2.36%** | **98.37% ± 1.14%** | **100.00% ± 0.00%** | **99.18% ± 0.58%** | **99.97% ± 0.04%** | **0.52% ± 0.80%** |

---

## 4. Daftar Grafik Visualisasi Log Pelatihan (`pytorch_training/plots/`)

Seluruh grafik tersedia dalam resolusi cetak **300 DPI (`.png`)** dan format vektor **(`.pdf`)** untuk integrasi langsung ke naskah LaTeX skripsi:

1. `00_master_training_dashboard.png` — Dashboard terpadu 6 panel seluruh perkembangan pelatihan model PyTorch.
2. `01_loss_and_accuracy_curve.png` — Kurva konvergensi *Training vs Validation Loss* dan *Accuracy / Balanced Accuracy* per epoch.
3. `02_forensic_metrics_progression.png` — Perkembangan metrik forensik (*ROC-AUC*, *F1-Score*, *Precision*, *Recall*) dan penurunan *Equal Error Rate (EER)* per epoch.
4. `03_lr_and_gradient_dynamics.png` — Dinamika jadwal peluruhan *Cosine Annealing Learning Rate* dan stabilitas norma gradien $L_2$.
5. `04_architecture_evolution_comparison.png` — Perbandingan perkembangan antar-generasi arsitektur PyTorch (`v1` $\rightarrow$ `v2` $\rightarrow$ `v3`) serta komparasi terhadap baseline klasik.
6. `05_kfold_stratified_group_cv.png` — Kurva rata-rata dan pita kepercayaan ($\pm 1\text{ SD}$) pada evaluasi 5-Fold `StratifiedGroupKFold`.
7. `06_roc_and_eer_threshold_curve.png` — Kurva ROC lintas generasi model dan kurva analisis ambang batas *FAR vs FRR* (titik potong EER).
8. `07_confusion_matrix_and_score_dist.png` — Matriks konfusi pada data uji terisolasi lagu dan distribusi kepadatan probabilitas prediksi $P(\text{Spoof}\mid \mathbf{x})$.
