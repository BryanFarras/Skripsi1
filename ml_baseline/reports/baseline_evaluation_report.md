# AI Music Detector: Open-Source Foundation Models Evaluation

**Date:** 2026-11-25 18:57:15
**Champion Baseline Architecture:** `Random Forest`
**Scope:** 100% Pure Open-Source Benchmark (ACE-Step, HeartMuLa, DiffRhythm, Muse vs Bona-fide)

## 1. Dataset & Partitioning Summary
- **Total Audio Slices:** 3750 (5.0s window, 2.5s hop)
- **Train Slices:** 2800
- **Test Slices:** 950
- **Acoustic Forensic Dimension:** 120 features (including modulation periodicity & HF rolloff)
- **Validation Scheme:** Grouped Track-Level Split (75% train / 25% test, 0% song-chunk leakage)

## 2. Model Benchmark Comparison

| Classifier | Accuracy | Bal-Acc | F1-Score | ROC-AUC | Equal Error Rate (EER) | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 98.21% | 97.24% | 98.79% | 99.82% | 2.00% | 0.449s |
| **Extra Trees** | 97.05% | 95.17% | 98.02% | 99.48% | 1.46% | 0.306s |
| **HistGradientBoosting** | 96.53% | 93.91% | 97.68% | 99.74% | 1.66% | 15.892s |
| **Support Vector Machine (RBF)** | 96.00% | 93.81% | 97.32% | 99.49% | 3.30% | 0.631s |
| **Multi-Layer Perceptron (MLP)** | 94.95% | 92.07% | 96.62% | 98.14% | 7.51% | 1.06s |
| **Logistic Regression** | 90.53% | 88.69% | 93.51% | 95.54% | 10.83% | 0.061s |
| **LightGBM** | 96.32% | 93.77% | 97.54% | 99.73% | 2.07% | 0.666s |

## 3. Per-Generator Detection Performance (Champion Model)

| Generator / Class | Target Type | Test Slices | Detection Accuracy / Recall |
| :--- | :--- | :---: | :---: |
| **ACESTEP** | AI Spoof (ACESTEP) | 200 | 97.50% |
| **BONAFIDE** | Bona-fide (Human) | 250 | 95.20% |
| **DIFFRHYTHM** | AI Spoof (DIFFRHYTHM) | 200 | 100.00% |
| **HEARTMULA** | AI Spoof (HEARTMULA) | 100 | 100.00% |
| **MUSE** | AI Spoof (MUSE) | 200 | 100.00% |

## 4. Best Model Confusion Matrix

- **True Bona-fide (Human) predicted as Human:** 238
- **True Bona-fide (Human) misclassified as AI (False Alarm):** 12
- **True Spoof (AI) misclassified as Human (Miss):** 5
- **True Spoof (AI) predicted as AI (Detection):** 695

## 5. Top Discriminative Acoustic Forensic Features
The champion classifier (`Random Forest`) identified the following top acoustic forensic features distinguishing AI open-source music from Human Studio (MUSDB18) audio:

1. **`rms_std`**: 6.84% importance
2. **`mfcc_13_mean`**: 4.76% importance
3. **`mod_energy_std`**: 4.34% importance
4. **`rms_mean`**: 3.83% importance
5. **`delta_mfcc_12_std`**: 3.36% importance
6. **`spec_contrast_b5_std`**: 2.51% importance
7. **`mfcc_1_mean`**: 2.25% importance
8. **`spec_rolloff95_mean`**: 2.11% importance
9. **`spec_contrast_b3_std`**: 1.80% importance
10. **`spec_contrast_b4_std`**: 1.77% importance
11. **`spec_centroid_mean`**: 1.66% importance
12. **`mod_spectral_flatness`**: 1.63% importance
13. **`mfcc_7_mean`**: 1.55% importance
14. **`mfcc_12_mean`**: 1.53% importance
15. **`mfcc_15_mean`**: 1.47% importance

## 6. Metric Explanations for Thesis
- **Equal Error Rate (EER):** The threshold point where the False Acceptance Rate (FAR) equals the False Rejection Rate (FRR). Lower is better (0.00% is perfect). This is the golden standard metric in ASVspoof and audio deepfake benchmarks.
- **ROC-AUC:** Area under the Receiver Operating Characteristic curve. Measures the model's discriminative ability across all possible classification thresholds.
- **Track-Level Grouping:** Ensures segments from the same song are restricted to either train or test, avoiding overly optimistic evaluation caused by identical audio backgrounds.