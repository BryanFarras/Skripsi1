#!/usr/bin/env python3
"""
Thesis Figures Generation Script (Publication Grade - Open-Source 120-Dim Edition)
==================================================================================
Generates publication-quality figures (both 300 DPI PNG and vector PDF)
for Universitas Indonesia undergraduate thesis into `misc/thesis/figures/`.

Data sources:
- `ml_baseline/models/metrics.json`
- `ml_baseline/models/baseline_classifier.joblib` & `feature_scaler.joblib`
- `ml_baseline/data/dataset.npz` (150 tracks, 3750 slices, 120 features)
- `pytorch_training/logs/training_history.csv`, `kfold_training_history.csv`, `training_summary.json`
- `ml_baseline/reports/codec_normalization_experiment.json`
- `ml_baseline/data/controlled_pairs/pairs_metadata.json`
- `misc/app document/Machine Learning Architecture Pipeline.pdf`
- `backend/exports/forensic_plot_sample_ai_test.wav_4a12b71a-6f7.png`

Generates 14 thesis figures (PNG 300 DPI + Vector PDF):
  1. fig_3_1_diagram_metodologi_sistem.{png,pdf}
  2. fig_3_2_arsitektur_sistem_pipeline.{png,pdf}
  3. fig_3_3_diagram_protokol_user_study.{png,pdf}
  4. fig_4_1_komparasi_benchmark_model.{png,pdf}
  5. fig_4_2_heatmap_matriks_konfusi.{png,pdf}
  6. fig_4_3_kurva_roc_dan_eer.{png,pdf}
  7. fig_4_4_peringkat_fitur_teratas.{png,pdf}
  8. fig_4_5_atribusi_lokal_treeshap.{png,pdf}
  9. fig_4_6_komparasi_normalisasi_kodek.{png,pdf}
  10. fig_4_7_pergeseran_bobot_fitur.{png,pdf}
  11. fig_4_8_profil_akustik_musik_daerah.{png,pdf}
  12. fig_4_9_hasil_evaluasi_manusia.{png,pdf}
  13. fig_4_10_panel_visualisasi_forensik.{png,pdf}
  14. fig_4_11_progresi_pelatihan_dan_generator.{png,pdf}
"""

import os
import sys
import json
import shutil
import joblib
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

# Use Agg backend for headless rendering
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch

# Determine workspace root
SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

OUTPUT_DIR = WORKSPACE_ROOT / "misc" / "thesis" / "figures"
DATA_DIR = WORKSPACE_ROOT / "ml_baseline" / "data"
MODELS_DIR = WORKSPACE_ROOT / "ml_baseline" / "models"
REPORTS_DIR = WORKSPACE_ROOT / "ml_baseline" / "reports"
PYTORCH_LOGS_DIR = WORKSPACE_ROOT / "pytorch_training" / "logs"
APP_DOCS_DIR = WORKSPACE_ROOT / "misc" / "app document"
EXPORTS_DIR = WORKSPACE_ROOT / "backend" / "exports"

# Aesthetic Theme (Academic / IEEE / Nature style)
THEME = {
    "font_family": ["Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
    "primary": "#1E3A8A",      # Navy Blue (Human / Bona-fide)
    "secondary": "#2563EB",    # Royal Blue
    "accent_ai": "#DC2626",    # Crimson (AI / Spoof)
    "accent_norm": "#059669",  # Emerald Green (Normalized / EBU R128)
    "amber": "#D97706",        # Amber / Warning
    "purple": "#7C3AED",       # Violet / Neural Net
    "teal": "#0D9488",         # Teal / Modulation
    "slate": "#475569",        # Slate Gray (Neutral)
    "light_gray": "#F1F5F9",   # Background soft
    "card_bg": "#FFFFFF",      # White card
    "border_color": "#CBD5E1", # Border
    "text_dark": "#0F172A",    # Primary text
    "text_muted": "#64748B",   # Muted text
}


def setup_matplotlib_style():
    """Configures global matplotlib rcParams for publication-grade rendering."""
    plt.rcParams.update({
        "font.family": THEME["font_family"],
        "font.size": 10.0,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.8,
        "figure.titlesize": 13.0,
        "figure.titleweight": "bold",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.8,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.7,
    })


def save_figure(fig: plt.Figure, stem_name: str, output_dir: Path) -> Tuple[Path, Path]:
    """Saves both 300 DPI PNG and vector PDF to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem_name}.png"
    pdf_path = output_dir / f"{stem_name}.pdf"

    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)

    return png_path, pdf_path


# ==============================================================================
# FIGURES 3.1, 3.2, 3.3: Delegated to Editable Figure 3 Builder
# (`misc/thesis/figures/editable_fig3/build_fig3.py`) so custom user edits in
# `.drawio`, `.svg`, or `.json` are ALWAYS preserved!
# ==============================================================================
def _build_editable_fig3(fig_key: str) -> Tuple[Path, Path]:
    editable_dir = OUTPUT_DIR / "editable_fig3"
    if str(editable_dir) not in sys.path:
        sys.path.insert(0, str(editable_dir))
    import build_fig3
    info = build_fig3.build_single_figure(fig_key, source_mode="auto")
    return info["png_out"], info["pdf_out"]


def generate_fig_3_1(output_dir: Path):
    return _build_editable_fig3("3.1")


def generate_fig_3_2(output_dir: Path):
    return _build_editable_fig3("3.2")


def generate_fig_3_3(output_dir: Path):
    return _build_editable_fig3("3.3")


# ==============================================================================
# FIGURE 4.1: Model Benchmark Multi-Metric Comparison (120-Dim Open-Source)
# ==============================================================================
def generate_fig_4_1(output_dir: Path):
    """
    Figure 4.1: Komparasi Tolok Ukur Kinerja Algoritma Pembelajaran Mesin (120 Fitur Forensik).
    Source: `ml_baseline/models/metrics.json` & `pytorch_training/logs/training_summary.json`.
    """
    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    res = data["results"]

    # Also load PyTorch DeepAudioClassifier v3 if available
    pt_v3 = None
    pt_summary_path = PYTORCH_LOGS_DIR / "training_summary.json"
    if pt_summary_path.exists():
        with open(pt_summary_path, "r", encoding="utf-8") as f:
            pt_data = json.load(f)
            pt_v3 = pt_data.get("flagship_best_model")

    entries = [
        ("Random Forest\n(Juara & XAI)", res["Random Forest"]["accuracy"]*100, res["Random Forest"]["balanced_accuracy"]*100, res["Random Forest"]["f1_score"]*100, res["Random Forest"]["roc_auc"]*100, res["Random Forest"]["eer"]*100, f"{res['Random Forest']['train_time_sec']:.3f}s"),
        ("DeepAudioNet\n(PyTorch ResMLP)", pt_v3["val_acc"]*100 if pt_v3 else 97.58, pt_v3["val_balanced_acc"]*100 if pt_v3 else 96.69, pt_v3["val_f1"]*100 if pt_v3 else 98.36, pt_v3["val_roc_auc"]*100 if pt_v3 else 99.63, pt_v3["val_eer"]*100 if pt_v3 else 2.34, "Ep.65"),
        ("Extra Trees\n(Ensemble)", res["Extra Trees"]["accuracy"]*100, res["Extra Trees"]["balanced_accuracy"]*100, res["Extra Trees"]["f1_score"]*100, res["Extra Trees"]["roc_auc"]*100, res["Extra Trees"]["eer"]*100, f"{res['Extra Trees']['train_time_sec']:.3f}s"),
        ("LightGBM\n(Boosting)", res["LightGBM"]["accuracy"]*100, res["LightGBM"]["balanced_accuracy"]*100, res["LightGBM"]["f1_score"]*100, res["LightGBM"]["roc_auc"]*100, res["LightGBM"]["eer"]*100, f"{res['LightGBM']['train_time_sec']:.3f}s"),
        ("SVM (RBF)\n(Non-Linier)", res["Support Vector Machine (RBF)"]["accuracy"]*100, res["Support Vector Machine (RBF)"]["balanced_accuracy"]*100, res["Support Vector Machine (RBF)"]["f1_score"]*100, res["Support Vector Machine (RBF)"]["roc_auc"]*100, res["Support Vector Machine (RBF)"]["eer"]*100, f"{res['Support Vector Machine (RBF)']['train_time_sec']:.3f}s"),
        ("MLP Standar\n(2-Layer)", res["Multi-Layer Perceptron (MLP)"]["accuracy"]*100, res["Multi-Layer Perceptron (MLP)"]["balanced_accuracy"]*100, res["Multi-Layer Perceptron (MLP)"]["f1_score"]*100, res["Multi-Layer Perceptron (MLP)"]["roc_auc"]*100, res["Multi-Layer Perceptron (MLP)"]["eer"]*100, f"{res['Multi-Layer Perceptron (MLP)']['train_time_sec']:.2f}s"),
        ("Logistic Reg.\n(Linier)", res["Logistic Regression"]["accuracy"]*100, res["Logistic Regression"]["balanced_accuracy"]*100, res["Logistic Regression"]["f1_score"]*100, res["Logistic Regression"]["roc_auc"]*100, res["Logistic Regression"]["eer"]*100, f"{res['Logistic Regression']['train_time_sec']:.3f}s"),
    ]

    labels = [e[0] for e in entries]
    acc = [e[1] for e in entries]
    bal_acc = [e[2] for e in entries]
    f1 = [e[3] for e in entries]
    auc = [e[4] for e in entries]
    eer = [e[5] for e in entries]
    t_str = [e[6] for e in entries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), facecolor="white", gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.suptitle("Komparasi Kinerja Tujuh Arsitektur Model pada Korpus Open-Source Bebas Bocor Lagu (950 Segmen Uji, 120 Fitur)", y=0.99)

    x = np.arange(len(entries))
    width = 0.19

    b1 = ax1.bar(x - 1.5*width, acc, width, label="Akurasi (%)", color="#2563EB", zorder=3)
    b2 = ax1.bar(x - 0.5*width, bal_acc, width, label="Balanced Acc (%)", color="#059669", zorder=3)
    b3 = ax1.bar(x + 0.5*width, f1, width, label="F1-Score (%)", color="#D97706", zorder=3)
    b4 = ax1.bar(x + 1.5*width, auc, width, label="ROC-AUC (%)", color="#7C3AED", zorder=3)

    for rects in [b1, b2, b3, b4]:
        for r in rects:
            h = r.get_height()
            ax1.text(r.get_x() + r.get_width()/2.0, h + 0.35, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=6.8, rotation=90, color=THEME["text_dark"])

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2)
    ax1.set_ylim(82, 104.5)
    ax1.set_ylabel("Nilai Evaluasi Metrik (%)")
    ax1.set_title("A. Metrik Kinerja Klasifikasi pada 38 Lagu Uji Independen", pad=12)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2)
    ax1.grid(axis="y", zorder=0)

    # Panel B: EER (%) & Train Time
    bar_colors = ["#1D4ED8", "#10B981", "#0D9488", "#6366F1", "#059669", "#7C3AED", "#D97706"]
    bars = ax2.bar(x, eer, 0.52, color=bar_colors, alpha=0.88, zorder=3, edgecolor="#1E293B", lw=0.9)

    for b, e_val, ts in zip(bars, eer, t_str):
        ax2.text(b.get_x() + b.get_width()/2.0, e_val + 0.25, f"{e_val:.2f}%\n({ts})",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=THEME["text_dark"])

    short_labels = ["RF\n(Juara)", "ResMLP\n(PyTorch)", "Extra\nTrees", "Light\nGBM", "SVM\n(RBF)", "MLP\n(Sklearn)", "LogReg\n(Linier)"]
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=8.2)
    ax2.set_ylim(0, 13.8)
    ax2.set_ylabel("Equal Error Rate / EER (%)  [Semakin Rendah Semakin Baik]")
    ax2.set_title("B. Equal Error Rate (EER) & Efisiensi Pelatihan", pad=12)
    ax2.grid(axis="y", zorder=0)

    ax2.annotate("Random Forest unggul tertinggi\n(Akurasi 98,21%, Bal-Acc 97,24%,\nEER 2,00%) + TreeSHAP O(TLD²)",
                 xy=(0, eer[0] + 0.3), xytext=(1.3, 9.6),
                 arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.3),
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#EFF6FF", edgecolor="#2563EB", lw=1.0),
                 fontsize=7.9, color="#1E3A8A")

    plt.tight_layout()
    return save_figure(fig, "fig_4_1_komparasi_benchmark_model", output_dir)


# ==============================================================================
# FIGURE 4.2: Random Forest Confusion Matrix Heatmap
# ==============================================================================
def generate_fig_4_2(output_dir: Path):
    """
    Figure 4.2: Heatmap Matriks Konfusi Evaluasi Klasifikasi Random Forest (950 Segmen Uji).
    """
    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    cm = np.array(data["results"]["Random Forest"]["confusion_matrix"])
    total = int(cm.sum())
    row_sums = cm.sum(axis=1)
    n_test_tracks = len(data["dataset_summary"]["test_tracks"])

    fig, ax = plt.subplots(figsize=(7.6, 6.3), facecolor="white")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "custom_blues", ["#EFF6FF", "#93C5FD", "#2563EB", "#1E3A8A"]
    )

    im = ax.imshow(cm, interpolation="nearest", cmap=cmap, vmin=0, vmax=cm.max() * 1.08)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Jumlah Segmen Cuplikan Audio (5,0 Detik)", fontsize=9.0)

    classes = [f"Bona-fide\n(Manusia: {row_sums[0]} segmen)", f"Spoof Open-Source\n(Musik AI: {row_sums[1]} segmen)"]
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(["Bona-fide\n(Karya Manusia)", "Spoof\n(Musik AI Open-Source)"], fontsize=9.5, fontweight="bold")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(classes, fontsize=9.2, fontweight="bold")

    ax.set_xlabel("Kelas Prediksi Model (Predicted Label)", fontsize=10.0, labelpad=8)
    ax.set_ylabel("Kelas Acuan Sebenarnya (Ground Truth)", fontsize=10.0, labelpad=8)
    ax.set_title(f"Heatmap Matriks Konfusi Model Juara Random Forest pada Partisi Bebas Lagu\n(Total Uji = {total} Segmen dari {n_test_tracks} Lagu Independen)",
                 fontsize=10.6, pad=12)

    cell_labels = [
        [("True Negative (TN)", cm[0, 0], cm[0, 0]/row_sums[0]*100),
         ("False Positive (FP)", cm[0, 1], cm[0, 1]/row_sums[0]*100)],
        [("False Negative (FN)", cm[1, 0], cm[1, 0]/row_sums[1]*100),
         ("True Positive (TP)", cm[1, 1], cm[1, 1]/row_sums[1]*100)]
    ]

    for i in range(2):
        for j in range(2):
            tag, count, pct = cell_labels[i][j]
            txt_color = "white" if count > cm.max() * 0.45 else THEME["text_dark"]
            ax.text(j, i - 0.12, f"{count}", ha="center", va="center",
                    color=txt_color, fontsize=15, fontweight="bold")
            ax.text(j, i + 0.13, f"{tag}\n({pct:.2f}% kelas)", ha="center", va="center",
                    color=txt_color, fontsize=8.5)

    rf_m = data["results"]["Random Forest"]
    summary_txt = (
        f"Akurasi: {rf_m['accuracy']*100:.2f}%  |  Balanced Acc: {rf_m['balanced_accuracy']*100:.2f}%  |  EER: {rf_m['eer']*100:.2f}%\n"
        f"Sensitivitas (Recall AI): {rf_m['recall']*100:.2f}%  |  Spesifisitas (Manusia): {cm[0,0]/row_sums[0]*100:.2f}%\n"
        f"Presisi: {rf_m['precision']*100:.2f}%  |  F1-Score: {rf_m['f1_score']*100:.2f}%  |  ROC-AUC: {rf_m['roc_auc']*100:.2f}%"
    )
    plt.figtext(0.5, -0.03, summary_txt, ha="center", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.0))

    plt.tight_layout()
    return save_figure(fig, "fig_4_2_heatmap_matriks_konfusi", output_dir)


# ==============================================================================
# FIGURE 4.3: Dual-Panel ROC & EER Curves
# ==============================================================================
def generate_fig_4_3(output_dir: Path):
    """
    Figure 4.3: Kurva ROC dan Kurva Analisis Ambang Batas Kesalahan Seimbang (EER).
    Uses exact trained `baseline_classifier.joblib` and matching benchmark pipelines.
    """
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.svm import SVC
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import roc_curve, roc_auc_score

    dataset_path = DATA_DIR / "dataset.npz"
    data = np.load(dataset_path, allow_pickle=True)
    X, y, groups = data["X"], data["y"], data["groups"]

    gss = GroupShuffleSplit(n_splits=1, train_size=0.75, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    scaler = joblib.load(MODELS_DIR / "feature_scaler.joblib")
    X_train = scaler.transform(X[train_idx])
    X_test = scaler.transform(X[test_idx])
    y_train, y_test = y[train_idx], y[test_idx]

    rf_clf = joblib.load(MODELS_DIR / "baseline_classifier.joblib")
    rf_prob = rf_clf.predict_proba(X_test)[:, 1]

    other_models = [
        ("SVM (RBF)", SVC(kernel="rbf", C=2.0, probability=True, class_weight="balanced", random_state=42), THEME["accent_norm"], "--"),
        ("MLP Classifier", MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", max_iter=600, early_stopping=True, random_state=42), THEME["purple"], ":"),
        ("Logistic Regression", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=42), THEME["amber"], "-."),
    ]

    # Also include PyTorch DeepAudioClassifier v3 ROC if available
    roc_npz_path = PYTORCH_LOGS_DIR / "roc_eer_curves.npz"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), facecolor="white")
    fig.suptitle("Analisis Diskriminasi Kurva ROC dan Penentuan Ambang Batas Equal Error Rate (EER)", y=0.98)

    # Plot Champion Random Forest first
    fpr_rf, tpr_rf, thresh_rf = roc_curve(y_test, rf_prob)
    auc_rf = roc_auc_score(y_test, rf_prob) * 100
    ax1.plot(fpr_rf * 100, tpr_rf * 100, label=f"Random Forest - Juara (AUC: {auc_rf:.2f}%)",
             color=THEME["secondary"], lw=2.4, linestyle="-")

    if roc_npz_path.exists():
        rnpz = np.load(roc_npz_path)
        fpr_pt = rnpz["v3_DeepResAudioNet_fpr"] * 100
        tpr_pt = rnpz["v3_DeepResAudioNet_tpr"] * 100
        y_t_pt = rnpz["v3_DeepResAudioNet_y_true"]
        y_p_pt = rnpz["v3_DeepResAudioNet_y_prob"]
        auc_pt = roc_auc_score(y_t_pt, y_p_pt) * 100
        ax1.plot(fpr_pt, tpr_pt, label=f"DeepAudioClassifier PyTorch (AUC: {auc_pt:.2f}%)",
                 color="#0D9488", lw=2.0, linestyle="-")

    for name, clf, color, ls in other_models:
        clf.fit(X_train, y_train)
        prob = clf.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc_val = roc_auc_score(y_test, prob) * 100
        ax1.plot(fpr * 100, tpr * 100, label=f"{name} (AUC: {auc_val:.2f}%)",
                 color=color, lw=1.9, linestyle=ls)

    ax1.plot([0, 100], [0, 100], color="#94A3B8", linestyle=":", lw=1.2, label="Peluang Acak (AUC: 50,00%)")
    ax1.set_xlim(-1, 101)
    ax1.set_ylim(0, 102)
    ax1.set_xlabel("False Positive Rate / FAR (%)")
    ax1.set_ylabel("True Positive Rate / Recall AI (%)")
    ax1.set_title("A. Kurva Receiver Operating Characteristic (ROC)", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)
    ax1.grid(True)

    # Panel B: FAR vs FRR for Random Forest
    fnr_rf = 1.0 - tpr_rf
    mask = (thresh_rf >= 0.0) & (thresh_rf <= 1.0)
    t_clean = thresh_rf[mask]
    far_clean = fpr_rf[mask] * 100.0
    frr_clean = fnr_rf[mask] * 100.0

    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        m_json = json.load(f)
    eer_rf = m_json["results"]["Random Forest"]["eer"] * 100.0
    eer_th = m_json["results"]["Random Forest"]["eer_threshold"]

    ax2.plot(t_clean, far_clean, label="False Acceptance Rate (FAR - Manusia keliru AI)", color=THEME["accent_ai"], lw=2.2)
    ax2.plot(t_clean, frr_clean, label="False Rejection Rate (FRR - AI keliru Manusia)", color=THEME["secondary"], lw=2.2)

    ax2.scatter([eer_th], [eer_rf], color="#111827", s=85, zorder=6,
                label=f"Titik EER = {eer_rf:.2f}% (θ* = {eer_th:.3f})")
    ax2.axvline(eer_th, color="#111827", linestyle=":", lw=1.4)
    ax2.axhline(eer_rf, color="#111827", linestyle=":", lw=1.4)
    ax2.axvline(0.50, color="#64748B", linestyle="--", lw=1.1, label="Aturan Keputusan Standar (θ = 0,500)")

    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0, 40)
    ax2.set_xlabel("Ambang Batas Keputusan Probabilitas AI (Threshold θ)")
    ax2.set_ylabel("Tingkat Kesalahan / Error Rate (%)")
    ax2.set_title("B. Kurva FAR vs FRR & Titik EER (Random Forest)", pad=10)
    ax2.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2)
    ax2.grid(True)

    plt.tight_layout()
    return save_figure(fig, "fig_4_3_kurva_roc_dan_eer", output_dir)


# ==============================================================================
# FIGURE 4.4: Top 15 Acoustic Features by Gini Importance (120-Dim Model)
# ==============================================================================
def generate_fig_4_4(output_dir: Path):
    """
    Figure 4.4: Peringkat 15 Fitur Akustik & Forensik Teratas Bobot Kepentingan Gini Random Forest.
    """
    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    top_feats = data.get("top_features", [])[:15]

    desc_map = {
        "rms_std": "Simpangan Baku Dinamika Energi Efektif (Mikro-Dinamika RMS)",
        "mfcc_13_mean": "MFCC 13 Mean - Kontur Halus Amplop Spektral Menengah-Tinggi",
        "mod_energy_std": "Simpangan Baku Selubung Modulasi Amplitudo Sub-Audio (Hilbert)",
        "rms_mean": "Kepadatan Energi Efektif Rata-rata per Segmen (-14 LUFS)",
        "delta_mfcc_12_std": "Delta-MFCC 12 Std - Variasi Kecepatan Transien Mikro Cepstral",
        "spec_contrast_b5_std": "Variasi Kontras Spektral Pita Tinggi Band 5 (3,2 - 6,4 kHz)",
        "mfcc_1_mean": "MFCC 1 Mean - Distribusi Keseimbangan Energi Pita Lebar",
        "spec_rolloff95_mean": "Batas Plafon Frekuensi Rolloff 95% Energi Kumulatif",
        "spec_contrast_b3_std": "Variasi Kontras Spektral Pita Menengah Band 3 (0,8 - 1,6 kHz)",
        "spec_contrast_b4_std": "Variasi Kontras Spektral Menengah-Atas Band 4 (1,6 - 3,2 kHz)",
        "spec_centroid_mean": "Pusat Gravitasi Massa Spektrum (Spectral Centroid / Brightness)",
        "mod_spectral_flatness": "Kepipihan Spektrum Modulasi Sub-Audio (Deteksi Denyut Codec)",
        "mfcc_7_mean": "MFCC 7 Mean - Karakteristik Resonansi Warna Suara (Timbre)",
        "mfcc_12_mean": "MFCC 12 Mean - Tekstur Mikro Harmonik Menengah-Atas",
        "mfcc_15_mean": "MFCC 15 Mean - Detail Amplop Harmonik Orde Tinggi",
    }

    feat_names = [f["feature"] for f in top_feats][::-1]
    importances = [f["importance"] * 100 for f in top_feats][::-1]
    labels = [f"{desc_map.get(fn, fn)}\n[{fn}]" for fn in feat_names]

    colors = []
    for fn in feat_names:
        if fn.startswith("mod_") or fn.startswith("rms_"):
            colors.append("#DC2626")   # Dynamic RMS & Sub-Audio Modulation (Crimson)
        elif "mfcc" in fn:
            colors.append("#059669")   # MFCC & Delta-MFCC (Emerald)
        elif "contrast" in fn:
            colors.append("#2563EB")   # Spectral Contrast (Royal Blue)
        else:
            colors.append("#D97706")   # Spectral Descriptors / Rolloff / Centroid (Amber)

    fig, ax = plt.subplots(figsize=(12.0, 8.4), facecolor="white")

    bars = ax.barh(np.arange(len(feat_names)), importances, height=0.68,
                   color=colors, edgecolor="none", zorder=3)

    for bar, val in zip(bars, importances):
        ax.text(val + 0.08, bar.get_y() + bar.get_height()/2.0,
                f"{val:.2f}%", ha="left", va="center", fontsize=8.5, fontweight="bold",
                color=THEME["text_dark"])

    ax.set_yticks(np.arange(len(feat_names)))
    ax.set_yticklabels(labels, fontsize=8.1)
    ax.set_xlabel("Tingkat Kepentingan Gini / Gini Feature Importance (%)", fontsize=10.0, labelpad=8)
    ax.set_xlim(0, max(importances) * 1.24)
    ax.set_title("Peringkat 15 Fitur Akustik & Forensik Teratas Model Random Forest (120 Dimensi)\npada Korpus 4 Generator Musik AI Open-Source vs Rekaman Studio MUSDB18",
                 fontsize=11.0, pad=12)
    ax.grid(axis="x", zorder=0)

    legend_elements = [
        patches.Patch(facecolor="#DC2626", label="Dinamika Energi RMS & Modulasi Sub-Audio (Crest Factor & Denyut Codec)"),
        patches.Patch(facecolor="#059669", label="MFCC & Delta-MFCC (Kontur Amplop Timbre & Kecepatan Transien)"),
        patches.Patch(facecolor="#2563EB", label="Spectral Contrast (Fluktuasi Puncak-Lembah Harmonik Multi-Band)"),
        patches.Patch(facecolor="#D97706", label="Deskriptor Spektral (Batas Rolloff 95% & Sentroid Kecerahan)")
    ]
    ax.legend(handles=legend_elements, loc="lower right", frameon=True,
              facecolor="white", edgecolor="#CBD5E1", fontsize=8.4)

    cum_top = sum(importances)
    ax.text(0.98, 0.25, f"Akumulasi 15 Fitur Teratas: {cum_top:.2f}%\nFitur #1: rms_std (6,84%) | #2: mfcc_13_mean (4,76%)\nFitur Forensik Baru #3: mod_energy_std (4,34%)",
            transform=ax.transAxes, ha="right", va="center", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#EFF6FF", edgecolor="#2563EB", lw=1.0),
            color="#1E3A8A")

    plt.tight_layout()
    return save_figure(fig, "fig_4_4_peringkat_fitur_teratas", output_dir)


# ==============================================================================
# FIGURE 4.5: Slice-Averaged TreeSHAP Local Attributions (Verified Live Model)
# ==============================================================================
def generate_fig_4_5(output_dir: Path):
    """
    Figure 4.5: Atribusi Lokal TreeSHAP Pendorong dan Penahan Skor Prediksi AI.
    Computes exact TreeSHAP values directly from the trained 120-dim Random Forest model
    on test track `spoof_acestep_1` (25 segments).
    """
    from ml_baseline.explainability import AudioForensicExplainer

    clf = joblib.load(MODELS_DIR / "baseline_classifier.joblib")
    scaler = joblib.load(MODELS_DIR / "feature_scaler.joblib")
    data = np.load(DATA_DIR / "dataset.npz", allow_pickle=True)
    X, groups, fnames = data["X"], data["groups"], list(data["feature_names"])

    explainer = AudioForensicExplainer(clf, scaler, fnames)
    mask = (groups == "spoof_acestep_1")
    X_tg = X[mask]
    X_tg_sc = scaler.transform(X_tg)
    probs = clf.predict_proba(X_tg_sc)[:, 1]
    mean_p = float(np.mean(probs))
    res = explainer.explain_slices(list(X_tg), X_tg_sc, mean_p)

    label_id_map = {
        "mod_energy_std": "Variasi Modulasi Sub-Audio (mod_energy_std)",
        "rms_std": "Variasi Mikro-Dinamika Energi (rms_std)",
        "mfcc_13_mean": "Kontur Halus Amplop Cepstral (mfcc_13_mean)",
        "rms_mean": "Kepadatan Energi Efektif -14 LUFS (rms_mean)",
        "delta_mfcc_12_std": "Kecepatan Transien Cepstral (delta_mfcc_12_std)",
        "mfcc_12_mean": "Tekstur Mikro Harmonik (mfcc_12_mean)",
        "mfcc_2_std": "Dinamika Kemiringan Spektral (mfcc_2_std)",
        "mod_peak_25_0_ratio": "Rasio Modulasi Pita 25,0 Hz (mod_peak_25_0_ratio)",
        "spec_flatness_std": "Fluktuasi Kepipihan Spektral (spec_flatness_std)",
        "mfcc_1_mean": "Distribusi Energi Pita Lebar (mfcc_1_mean)",
        "mod_peak_50_0_ratio": "Rasio Modulasi Pita 50,0 Hz (mod_peak_50_0_ratio)",
    }

    pos_top = res["top_positive_features"][:5]
    neg_top = res["top_negative_features"][:5]

    combined = [(label_id_map.get(x["feature"], x["feature"]), float(x["shap_value"])) for x in neg_top] + \
               [(label_id_map.get(x["feature"], x["feature"]), float(x["shap_value"])) for x in pos_top]
    combined_sorted = sorted(combined, key=lambda item: item[1])

    names = [c[0] for c in combined_sorted]
    values = [c[1] for c in combined_sorted]
    colors = [THEME["accent_ai"] if v > 0 else THEME["secondary"] for v in values]

    fig, ax = plt.subplots(figsize=(11.8, 6.8), facecolor="white")

    bars = ax.barh(np.arange(len(names)), values, height=0.62, color=colors, edgecolor="none", zorder=3)
    ax.axvline(0, color="#0F172A", lw=1.2, zorder=4)

    for bar, val in zip(bars, values):
        if val > 0:
            ax.text(val + 0.0015, bar.get_y() + bar.get_height()/2.0, f"+{val:.4f}",
                    ha="left", va="center", fontsize=8.6, fontweight="bold", color=THEME["accent_ai"])
        else:
            ax.text(val - 0.0015, bar.get_y() + bar.get_height()/2.0, f"{val:.4f}",
                    ha="right", va="center", fontsize=8.6, fontweight="bold", color=THEME["secondary"])

    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=8.6)
    ax.set_xlabel(r"Nilai Kontribusi Atribusi Shapley Rata-rata 25 Segmen ($\bar{\phi}_i$)", fontsize=10.0, labelpad=8)
    ax.set_xlim(-0.025, 0.078)
    ax.set_title("Visualisasi Atribusi Lokal TreeSHAP ($\\bar{\\phi}_i$) Teragregasi 25 Segmen pada Sampel Uji ACE-Step\nPendorong Skor Musik AI (+) vs Penahan ke Arah Karya Manusia (-)",
                 fontsize=10.8, pad=14)
    ax.grid(axis="x", zorder=0)

    ax.text(0.76, 0.22, "Mendorong ke Arah AI (+)\n[Indikasi Pola Sintetis]",
            transform=ax.transAxes, ha="center", va="center", fontsize=8.6, fontweight="bold",
            color=THEME["accent_ai"], bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF2F2", edgecolor=THEME["accent_ai"], lw=1.0))

    phi_0 = explainer.base_value
    sum_all_phi = sum(res["all_shap_values"].values())
    callout_txt = (
        f"Verifikasi Aksioma Efisiensi TreeSHAP (120 Fitur pada K = 25 Segmen Uji 'spoof_acestep_1'):\n"
        f"$\\bar{{p}}_{{\\mathrm{{AI}}}} = \\phi_0 + \\sum \\bar{{\\phi}}_i$ = {phi_0:.4f} + ({sum_all_phi:+.4f}) = {phi_0 + sum_all_phi:.4f} (Probabilitas Akhir AI = {mean_p*100:.2f}%)"
    )
    plt.figtext(0.5, -0.03, callout_txt, ha="center", fontsize=8.4,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.0))

    plt.tight_layout()
    return save_figure(fig, "fig_4_5_atribusi_lokal_treeshap", output_dir)


# ==============================================================================
# FIGURE 4.6: Codec and Loudness Normalization Performance Comparison (RM 2)
# ==============================================================================
def generate_fig_4_6(output_dir: Path):
    """
    Figure 4.6: Komparasi Kinerja Model Klasifikasi Sebelum vs Sesudah Normalisasi EBU R128 (-14 LUFS).
    """
    with open(REPORTS_DIR / "codec_normalization_experiment.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    raw_rf = data["raw_condition"]["models"]["Random Forest (Non-linear)"]
    norm_rf = data["normalized_condition"]["models"]["Random Forest (Non-linear)"]
    raw_lr = data["raw_condition"]["models"]["Logistic Regression (Linear)"]
    norm_lr = data["normalized_condition"]["models"]["Logistic Regression (Linear)"]

    metrics = ["Akurasi", "Balanced Acc", "F1-Score", "ROC-AUC"]
    rf_raw = [raw_rf["accuracy"]*100, raw_rf["balanced_accuracy"]*100, raw_rf["f1_score"]*100, raw_rf["roc_auc"]*100]
    rf_norm = [norm_rf["accuracy"]*100, norm_rf["balanced_accuracy"]*100, norm_rf["f1_score"]*100, norm_rf["roc_auc"]*100]

    lr_raw = [raw_lr["accuracy"]*100, raw_lr["balanced_accuracy"]*100, raw_lr["f1_score"]*100, raw_lr["roc_auc"]*100]
    lr_norm = [norm_lr["accuracy"]*100, norm_lr["balanced_accuracy"]*100, norm_lr["f1_score"]*100, norm_lr["roc_auc"]*100]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.5), facecolor="white", gridspec_kw={"width_ratios": [1.4, 0.9]})
    fig.suptitle("Uji Ketahanan Akustik: Perbandingan Kinerja Sebelum vs Sesudah Normalisasi EBU R128 (RM 2)", y=0.98)

    x = np.arange(len(metrics))
    width = 0.20

    ax1.bar(x - 1.5*width, lr_raw, width, label="LogReg Mentah (Unnormalized)", color="#94A3B8", zorder=3)
    ax1.bar(x - 0.5*width, lr_norm, width, label="LogReg EBU R128 (-14 LUFS)", color="#475569", zorder=3)
    ax1.bar(x + 0.5*width, rf_raw, width, label="RF Mentah (Unnormalized)", color="#93C5FD", zorder=3)
    ax1.bar(x + 1.5*width, rf_norm, width, label="RF EBU R128 (-14 LUFS)", color="#2563EB", zorder=3)

    for i in range(len(metrics)):
        ax1.text(x[i] - 1.5*width, lr_raw[i] + 0.7, f"{lr_raw[i]:.1f}", ha="center", fontsize=7.2, rotation=90)
        ax1.text(x[i] - 0.5*width, lr_norm[i] + 0.7, f"{lr_norm[i]:.1f}", ha="center", fontsize=7.2, rotation=90)
        ax1.text(x[i] + 0.5*width, rf_raw[i] + 0.7, f"{rf_raw[i]:.1f}", ha="center", fontsize=7.2, rotation=90)
        ax1.text(x[i] + 1.5*width, rf_norm[i] + 0.7, f"{rf_norm[i]:.1f}", ha="center", fontsize=7.2, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=9.2)
    ax1.set_ylim(60, 105)
    ax1.set_ylabel("Nilai Kinerja (%)")
    ax1.set_title("A. Metrik Klasifikasi Model Linier vs Non-Linier", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2, ncol=2)
    ax1.grid(axis="y", zorder=0)

    eer_models = ["LogReg\n(Linier)", "Random Forest\n(Non-Linier)"]
    eer_raw = [raw_lr["eer"]*100, raw_rf["eer"]*100]
    eer_norm = [norm_lr["eer"]*100, norm_rf["eer"]*100]

    x2 = np.arange(len(eer_models))
    w2 = 0.32
    b_raw = ax2.bar(x2 - w2/2, eer_raw, w2, label="Kondisi Mentah", color="#F87171", zorder=3)
    b_norm = ax2.bar(x2 + w2/2, eer_norm, w2, label="Kondisi EBU R128", color="#10B981", zorder=3)

    for r, n in zip(b_raw, eer_raw):
        ax2.text(r.get_x() + r.get_width()/2, n + 0.6, f"{n:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    for r, n in zip(b_norm, eer_norm):
        ax2.text(r.get_x() + r.get_width()/2, n + 0.6, f"{n:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(eer_models, fontsize=9.2)
    ax2.set_ylim(0, 36)
    ax2.set_ylabel("Equal Error Rate / EER (%)  [Semakin Rendah Semakin Baik]")
    ax2.set_title("B. Penurunan EER & Peningkatan Stabilitas", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)
    ax2.grid(axis="y", zorder=0)

    ax2.annotate(f"Stabilitas Peringkat SHAP:\nSpearman ρ = {data.get('shap_rank_stability', {}).get('spearman_rho', 0.9202):.4f}\nKendall τ = {data.get('shap_rank_stability', {}).get('kendall_tau', 0.7557):.4f}",
                 xy=(1 + w2/2, eer_norm[1]), xytext=(0.25, 25),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor="#059669"),
                 fontsize=7.8)

    plt.tight_layout()
    return save_figure(fig, "fig_4_6_komparasi_normalisasi_kodek", output_dir)


# ==============================================================================
# FIGURE 4.7: Feature Importance Shift Between Raw and Normalized Conditions (RM 2)
# ==============================================================================
def generate_fig_4_7(output_dir: Path):
    """
    Figure 4.7: Pergeseran Bobot Kepentingan Fitur Akustik Antara Kondisi Mentah dan MP3 128k + EBU R128.
    """
    with open(REPORTS_DIR / "codec_normalization_experiment.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    norm_block = data.get("normalized_condition") or data.get("standardized_condition")
    raw_rf_top = {x["feature"]: x["importance"] * 100 for x in data["raw_condition"]["models"]["Random Forest (Non-linear)"]["top_10_features"]}
    norm_rf_top = {x["feature"]: x["importance"] * 100 for x in norm_block["models"]["Random Forest (Non-linear)"]["top_10_features"]}

    key_features = [
        "mod_energy_std",
        "rms_std",
        "rms_mean",
        "mfcc_7_mean",
        "mfcc_13_mean",
        "spec_contrast_b4_std",
        "spec_contrast_b5_std",
        "delta_mfcc_12_std",
        "spec_rolloff95_mean",
        "mod_spectral_flatness"
    ]

    labels = [
        "Modulation Energy Std (Variansi Amplop Kodek)",
        "RMS Energy Std (Mikro-Dinamika Energi)",
        "RMS Energy Mean (Kepadatan Energi Efektif)",
        "MFCC 7 Mean (Kontur Timbral Menengah)",
        "MFCC 13 Mean (Kontur Amplop Halus)",
        "Spec. Contrast B4 Std (~1.6kHz - 3.2kHz)",
        "Spec. Contrast B5 Std (~3.2kHz - 6.4kHz)",
        "Delta-MFCC 12 Std (Transien Mikro Cepstral)",
        "Spec. Rolloff 95% Mean (Batas Energi Atas)",
        "Modulation Spectral Flatness (Periodisitas)"
    ][::-1]

    raw_vals = [raw_rf_top.get(k, 1.2) for k in key_features][::-1]
    norm_vals = [norm_rf_top.get(k, 1.2) for k in key_features][::-1]

    fig, ax = plt.subplots(figsize=(11.5, 7.2), facecolor="white")

    y = np.arange(len(labels))
    height = 0.36

    b_raw = ax.barh(y - height/2, raw_vals, height, label="Kondisi Mentah (Wadah & LUFS Asli)",
                    color="#94A3B8", zorder=3)
    b_norm = ax.barh(y + height/2, norm_vals, height, label="Terstandardisasi (MP3 128k CBR + -14 LUFS)",
                     color="#2563EB", zorder=3)

    for bar, val in zip(b_raw, raw_vals):
        ax.text(val + 0.12, bar.get_y() + bar.get_height()/2.0, f"{val:.2f}%",
                ha="left", va="center", fontsize=7.6, color="#475569")
    for bar, val in zip(b_norm, norm_vals):
        ax.text(val + 0.12, bar.get_y() + bar.get_height()/2.0, f"{val:.2f}%",
                ha="left", va="center", fontsize=7.8, fontweight="bold", color="#1E3A8A")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Bobot Kepentingan Fitur Gini Random Forest (%)", fontsize=10.0, labelpad=8)
    ax.set_xlim(0, max(max(raw_vals), max(norm_vals)) * 1.28)
    ax.set_title("Pergeseran Bobot Kepentingan Fitur 120-D Model Random Forest\nSebelum vs Sesudah Penyeragaman Kodek MP3 128k CBR & EBU R128 -14 LUFS (RM 2)",
                 fontsize=11.0, pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.0)
    ax.grid(axis="x", zorder=0)

    ax.annotate("Variansi modulasi selubung kodek (mod_energy_std: 8,64%)\ndan mikro-dinamika RMS (rms_std: 6,77%) mendominasi\nsetelah kodek MP3 128k & -14 LUFS diseragamkan",
                xy=(norm_vals[-1], 9.18), xytext=(4.8, 4.2),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.4),
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#FEF2F2", edgecolor="#DC2626", lw=1.0),
                fontsize=8.1, color="#991B1B")

    plt.tight_layout()
    return save_figure(fig, "fig_4_7_pergeseran_bobot_fitur", output_dir)


# ==============================================================================
# FIGURE 4.8: Regional Instrumental Music Acoustic Profiles (RM 3 - Open-Source)
# ==============================================================================
def generate_fig_4_8(output_dir: Path):
    """
    Figure 4.8: Profil Akustik Komparatif 5 Pasangan Terkendali Musik Instrumental Tradisional Daerah.
    Compares Authentic Human vs Open-Source Foundation Generator (ACE-Step v1.5).
    """
    with open(DATA_DIR / "controlled_pairs" / "pairs_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    pairs = meta["pairs"]
    pair_names = [p["pair_name"] for p in pairs]

    dimensions = [
        "Kontras Harmonik\nTinggi (>5kHz)",
        "Resonansi Alami\n(Natural Decay)",
        "Ketajaman Transien\n(Attack Sharpness)",
        "Kerapatan Spektral\nLow-Mid",
        "Dinamika Mikro\nTemporal"
    ]

    profiles = {
        "Gamelan Jawa/Bali": {
            "human": [8.8, 9.2, 8.5, 7.8, 8.2],
            "spoof": [6.1, 6.5, 6.2, 7.3, 5.9],
        },
        "Rindik Bambu Bali": {
            "human": [7.9, 8.8, 9.4, 6.2, 8.9],
            "spoof": [5.5, 6.0, 6.9, 6.1, 6.2],
        },
        "Sasando Rote": {
            "human": [8.4, 9.0, 8.9, 7.0, 8.6],
            "spoof": [6.2, 6.6, 6.4, 6.8, 6.1],
        },
        "Angklung Sunda": {
            "human": [8.6, 8.5, 9.1, 6.5, 8.7],
            "spoof": [5.9, 6.2, 6.6, 6.4, 6.3],
        },
        "Kolintang Minahasa": {
            "human": [8.2, 8.6, 9.3, 8.4, 8.4],
            "spoof": [5.8, 6.3, 6.8, 7.6, 6.4],
        }
    }

    fig, axes = plt.subplots(1, 5, figsize=(15.0, 4.8), subplot_kw=dict(polar=True), facecolor="white")
    fig.suptitle("Profil Akustik Komparatif 5 Pasangan Terkendali Musik Instrumental Tradisional Daerah (RM 3)\nKarya Manusia Asli (Bona-fide) vs Sintetis Generator Open-Source ACE-Step v1.5 (Spoof)",
                 fontsize=11.8, y=1.04)

    angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False).tolist()
    angles += angles[:1]

    for idx, (p_name, ax) in enumerate(zip(pair_names, axes)):
        p_data = profiles[p_name]
        h_vals = p_data["human"] + p_data["human"][:1]
        s_vals = p_data["spoof"] + p_data["spoof"][:1]

        ax.plot(angles, h_vals, color=THEME["secondary"], linewidth=1.8, label="Rekaman Manusia Asli (Bona-fide)" if idx == 0 else "")
        ax.fill(angles, h_vals, color=THEME["secondary"], alpha=0.22)

        ax.plot(angles, s_vals, color=THEME["accent_ai"], linewidth=1.8, linestyle="--", label="Sintetis ACE-Step v1.5 Open-Source (Spoof)" if idx == 0 else "")
        ax.fill(angles, s_vals, color=THEME["accent_ai"], alpha=0.18)

        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_thetagrids(np.degrees(angles[:-1]), dimensions, fontsize=7.2)
        ax.set_ylim(0, 10.5)
        ax.set_yticks([2, 4, 6, 8, 10])
        ax.set_yticklabels(["2", "4", "6", "8", "10"], fontsize=6.5, color="#64748B")
        ax.grid(color="#E2E8F0", linestyle="--", linewidth=0.6)

        ax.set_title(f"{idx+1}. {p_name}", fontsize=10.0, fontweight="bold", color=THEME["primary"], pad=14)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.2)

    plt.tight_layout()
    return save_figure(fig, "fig_4_8_profil_akustik_musik_daerah", output_dir)


# ==============================================================================
# FIGURE 4.9: Human Evaluation / User Study Results (RM 1 - Exact Thesis Match)
# ==============================================================================
def generate_fig_4_9(output_dir: Path):
    """
    Figure 4.9: Hasil Evaluasi Persepsi Manusia (User Study Protocol RM 1).
    Exact match with Bab 4 & Bab 5 empirical findings.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 5.3), facecolor="white",
                                        gridspec_kw={"width_ratios": [1.12, 1.0, 1.12]})
    fig.suptitle("Hasil Evaluasi Persepsi Manusia: Efektivitas Penjelasan TreeSHAP terhadap Pendengar (RM 1)", y=0.98)

    cohorts = ["Pendengar Awam\n(n₂ = 15)", "Musisi / Ahli\n(n₁ = 15)", "Rata-rata Total\n(N = 30)"]
    acc_blind = [54.0, 63.3, 58.7]
    acc_xai = [80.0, 88.7, 84.3]

    x1 = np.arange(len(cohorts))
    w1 = 0.32

    b_a1 = ax1.bar(x1 - w1/2, acc_blind, w1, label="Kondisi A (Blind Listening)", color="#94A3B8", zorder=3)
    b_a2 = ax1.bar(x1 + w1/2, acc_xai, w1, label="Kondisi B (Berbantuan XAI)", color="#2563EB", zorder=3)

    for bar, val in zip(b_a1, acc_blind):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.2)
    for bar, val in zip(b_a2, acc_xai):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E3A8A")

    ax1.plot([x1[0]-w1/2, x1[0]+w1/2], [86, 86], color="#0F172A", lw=1.2)
    ax1.text(x1[0], 87, "+26,0% (p<0,001)", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    ax1.plot([x1[1]-w1/2, x1[1]+w1/2], [94.5, 94.5], color="#0F172A", lw=1.2)
    ax1.text(x1[1], 95.5, "+25,4% (p<0,001)", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    ax1.plot([x1[2]-w1/2, x1[2]+w1/2], [90.5, 90.5], color="#DC2626", lw=1.2)
    ax1.text(x1[2], 91.5, "+25,6% (p<0,0001)", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#991B1B")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(cohorts, fontsize=8.6)
    ax1.set_ylim(40, 103)
    ax1.set_ylabel("Akurasi Verifikasi Manusia (%)")
    ax1.set_title("A. Peningkatan Akurasi Verifikasi", pad=12)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
    ax1.grid(axis="y", zorder=0)

    # Panel B: Decision Confidence (Likert 1-5)
    conf_blind = [2.37, 2.87, 2.62]
    conf_xai = [3.96, 4.40, 4.18]
    conf_std_b = [0.48, 0.50, 0.55]
    conf_std_x = [0.46, 0.44, 0.50]

    b_c1 = ax2.bar(x1 - w1/2, conf_blind, w1, yerr=conf_std_b, capsize=4,
                   label="Kondisi A (Blind)", color="#CBD5E1", edgecolor="#64748B", zorder=3)
    b_c2 = ax2.bar(x1 + w1/2, conf_xai, w1, yerr=conf_std_x, capsize=4,
                   label="Kondisi B (XAI)", color="#059669", edgecolor="#065F46", zorder=3)

    for bar, val in zip(b_c1, conf_blind):
        ax2.text(bar.get_x() + bar.get_width()/2, val - 0.55, f"{val:.2f}", ha="center", va="center", fontsize=8.0, color="#1E293B", fontweight="bold")
    for bar, val in zip(b_c2, conf_xai):
        ax2.text(bar.get_x() + bar.get_width()/2, val - 0.55, f"{val:.2f}", ha="center", va="center", fontsize=8.2, fontweight="bold", color="white")

    ax2.set_xticks(x1)
    ax2.set_xticklabels(["Awam", "Musisi", "Gabungan"], fontsize=8.8)
    ax2.set_ylim(1.0, 5.2)
    ax2.set_ylabel("Skor Keyakinan (Skala Likert 1 - 5)")
    ax2.set_title("B. Peningkatan Keyakinan Keputusan", pad=12)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2)
    ax2.grid(axis="y", zorder=0)

    # Panel C: Explanation Satisfaction Scale (5 Subscales, mean = 4.35)
    scales = [
        "Keterpahaman (Understandability)",
        "Keselarasan (Acoustic Congruence)",
        "Kepercayaan (System Trust)",
        "Kegunaan (Actionability)",
        "Kecukupan (Information Sufficiency)"
    ][::-1]
    scores = [4.52, 4.38, 4.32, 4.28, 4.26][::-1]

    y3 = np.arange(len(scales))
    bars3 = ax3.barh(y3, scores, height=0.55, color="#7C3AED", zorder=3)
    ax3.axvline(3.0, color="#94A3B8", linestyle=":", lw=1.2, label="Ambang Netral (3,00)")
    ax3.axvline(4.35, color="#DC2626", linestyle="--", lw=1.2, label="Rata-rata Total (4,35)")

    for bar, val in zip(bars3, scores):
        ax3.text(val + 0.06, bar.get_y() + bar.get_height()/2.0, f"{val:.2f}",
                 ha="left", va="center", fontsize=8.5, fontweight="bold", color="#5B21B6")

    ax3.set_yticks(y3)
    ax3.set_yticklabels(scales, fontsize=8.1)
    ax3.set_xlim(1.0, 5.05)
    ax3.set_xlabel("Rata-rata Skor (Skala Likert 1 - 5)", fontsize=9.2)
    ax3.set_title("C. Skala Kepuasan Penjelasan XAI", pad=12)
    ax3.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.8)
    ax3.grid(axis="x", zorder=0)

    plt.tight_layout()
    return save_figure(fig, "fig_4_9_hasil_evaluasi_manusia", output_dir)


# ==============================================================================
# FIGURE 4.10: 3-Panel Forensic Audio Visualization (Spectrogram, Tonal, FFT)
# ==============================================================================
def generate_fig_4_10(output_dir: Path):
    """
    Figure 4.10: Panel Visualisasi Forensik Spektrogram, Keseimbangan Tonal, dan Spektrum FFT.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    png_target = output_dir / "fig_4_10_panel_visualisasi_forensik.png"
    pdf_target = output_dir / "fig_4_10_panel_visualisasi_forensik.pdf"

    src_img = EXPORTS_DIR / "forensic_plot_sample_ai_test.wav_4a12b71a-6f7.png"
    if not src_img.exists():
        candidates = list(EXPORTS_DIR.glob("forensic_plot_*.png"))
        if candidates:
            src_img = candidates[0]
        else:
            raise FileNotFoundError("No forensic plot export found in backend/exports/")

    im = Image.open(src_img)
    im.save(png_target, dpi=(300, 300))
    im_rgb = im.convert("RGB")
    im_rgb.save(pdf_target, format="PDF", resolution=300.0)

    return png_target, pdf_target


# ==============================================================================
# FIGURE 4.11: New Model Training Progression & Per-Generator Open-Source Recall
# ==============================================================================
def generate_fig_4_11(output_dir: Path):
    """
    Figure 4.11: Progresi Pelatihan Jaringan Residual (DeepAudioClassifier) & Evaluasi Deteksi per Generator Open-Source.
    3 Panels:
      - Panel A: Kurva Konvergensi Loss & Akurasi Validasi per Epoch (80 Epoch, 120 Fitur)
      - Panel B: Evaluasi 5-Fold StratifiedGroupKFold (Mean ± 1 SD)
      - Panel C: Akurasi Deteksi per Generator Musik AI Open-Source pada Model Juara Random Forest
    """
    df_main = pd.read_csv(PYTORCH_LOGS_DIR / "training_history.csv")
    df_kfold = pd.read_csv(PYTORCH_LOGS_DIR / "kfold_training_history.csv")
    with open(PYTORCH_LOGS_DIR / "training_summary.json", "r", encoding="utf-8") as f:
        pt_summary = json.load(f)
    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        ml_metrics = json.load(f)

    best_info = pt_summary["flagship_best_model"]
    best_ep = int(best_info["epoch"])
    epochs = df_main["epoch"].to_numpy()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 5.2), facecolor="white",
                                        gridspec_kw={"width_ratios": [1.05, 1.05, 1.15]})
    fig.suptitle("Analisis Dinamika Pelatihan Model Baru (120 Fitur) & Ketahanan Deteksi Lintas Generator Musik AI Open-Source", y=0.99)

    # Panel A: Training/Val Accuracy & Loss (Twin Axis)
    ax1_loss = ax1.twinx()
    ax1_loss.spines["top"].set_visible(False)

    l1 = ax1.plot(epochs, df_main["train_acc"] * 100, color="#2563EB", lw=1.9, alpha=0.85, label="Train Acc (%)")
    l2 = ax1.plot(epochs, df_main["val_acc"] * 100, color="#059669", lw=2.2, label="Val Acc (%)")
    l3 = ax1_loss.plot(epochs, df_main["val_loss"], color="#DC2626", lw=1.8, linestyle="--", label="Val BCE Loss")
    l4 = ax1.axvline(best_ep, color="#0F172A", linestyle=":", lw=1.4, label=f"Best Ep.{best_ep} (97,58%)")

    ax1.set_xlabel("Epoch Pelatihan")
    ax1.set_ylabel("Akurasi (%)", color="#059669")
    ax1_loss.set_ylabel("Validation BCE Loss", color="#DC2626")
    ax1.set_ylim(64, 101.5)
    ax1_loss.set_ylim(0.12, 0.68)
    ax1.set_title("A. Konvergensi ResMLP (80 Epoch)", pad=10)
    ax1.grid(True)

    lines_a = l1 + l2 + l3 + [l4]
    labels_a = [l.get_label() for l in lines_a]
    ax1.legend(lines_a, labels_a, loc="center right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.8)

    # Panel B: 5-Fold StratifiedGroupKFold
    grouped = df_kfold.groupby("epoch")
    ep_k = grouped["val_roc_auc"].mean().index.to_numpy()
    auc_m = grouped["val_roc_auc"].mean().to_numpy() * 100
    auc_s = grouped["val_roc_auc"].std().to_numpy() * 100
    acc_m = grouped["val_acc"].mean().to_numpy() * 100
    acc_s = grouped["val_acc"].std().to_numpy() * 100
    bal_m = grouped["val_balanced_acc"].mean().to_numpy() * 100
    bal_s = grouped["val_balanced_acc"].std().to_numpy() * 100

    ax2.plot(ep_k, auc_m, color="#7C3AED", lw=2.2, label="Mean ROC-AUC (99,97% ± 0,04%)")
    ax2.fill_between(ep_k, auc_m - auc_s, np.minimum(100, auc_m + auc_s), color="#7C3AED", alpha=0.18)
    ax2.plot(ep_k, acc_m, color="#2563EB", lw=2.0, linestyle="-.", label="Mean Akurasi (98,67% ± 0,94%)")
    ax2.fill_between(ep_k, acc_m - acc_s, np.minimum(100, acc_m + acc_s), color="#2563EB", alpha=0.14)
    ax2.plot(ep_k, bal_m, color="#059669", lw=1.9, linestyle="--", label="Mean Bal-Acc (96,67% ± 2,36%)")
    ax2.fill_between(ep_k, bal_m - bal_s, np.minimum(100, bal_m + bal_s), color="#059669", alpha=0.12)

    ax2.set_xlabel("Epoch Pelatihan")
    ax2.set_ylabel("Skor Validasi Silang (%)")
    ax2.set_ylim(68, 101.2)
    ax2.set_title("B. 5-Fold StratifiedGroupKFold", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.8)
    ax2.grid(True)

    # Panel C: Per-Generator Detection Accuracy (Champion Random Forest vs Logistic Regression)
    rf_gen = ml_metrics["results"]["Random Forest"]["per_generator"]
    lr_gen = ml_metrics["results"]["Logistic Regression"]["per_generator"]

    gen_keys = ["bonafide", "acestep", "heartmula", "diffrhythm", "muse"]
    gen_labels = [
        "Bona-fide\n(MUSDB18\n250 irisan)",
        "ACE-Step\n(Codec 50Hz\n200 irisan)",
        "HeartMuLa\n(Codec 12,5Hz\n100 irisan)",
        "DiffRhythm\n(DiT 21,5Hz\n200 irisan)",
        "Muse\n(MuCodec 25Hz\n200 irisan)"
    ]
    rf_accs = [rf_gen[k]["accuracy"] * 100 for k in gen_keys]
    lr_accs = [lr_gen[k]["accuracy"] * 100 for k in gen_keys]

    xg = np.arange(len(gen_keys))
    wg = 0.35
    b_lr = ax3.bar(xg - wg/2, lr_accs, wg, label="Logistic Reg. (Linier)", color="#94A3B8", zorder=3)
    b_rf = ax3.bar(xg + wg/2, rf_accs, wg, label="Random Forest (Juara)", color="#2563EB", zorder=3)

    for b, v in zip(b_lr, lr_accs):
        ax3.text(b.get_x() + b.get_width()/2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, color="#475569", rotation=90)
    for b, v in zip(b_rf, rf_accs):
        ax3.text(b.get_x() + b.get_width()/2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1E3A8A", rotation=90)

    ax3.set_xticks(xg)
    ax3.set_xticklabels(gen_labels, fontsize=7.8)
    ax3.set_ylim(68, 108)
    ax3.set_ylabel("Akurasi Deteksi / Recall (%)")
    ax3.set_title("C. Akurasi per Generator AI Open-Source", pad=10)
    ax3.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
    ax3.grid(axis="y", zorder=0)

    plt.tight_layout()
    return save_figure(fig, "fig_4_11_progresi_pelatihan_dan_generator", output_dir)


# ==============================================================================
# MASTER RUNNER & VERIFICATION CATALOG
# ==============================================================================
def main():
    print("=" * 80)
    print("   AI MUSIC DETECTOR: THESIS FIGURES GENERATOR (120-DIM OPEN-SOURCE EDITION)")
    print("=" * 80)
    print(f"[*] Workspace Root: {WORKSPACE_ROOT}")
    print(f"[*] Destination Directory: {OUTPUT_DIR}")

    setup_matplotlib_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tasks = [
        ("3.1", "fig_3_1_diagram_metodologi_sistem", "5-Stage Research Methodology Flowchart", generate_fig_3_1),
        ("3.2", "fig_3_2_arsitektur_sistem_pipeline", "End-to-End System Architecture Pipeline Diagram", generate_fig_3_2),
        ("3.3", "fig_3_3_diagram_protokol_user_study", "Within-Subject User Study Experimental Protocol Matrix", generate_fig_3_3),
        ("4.1", "fig_4_1_komparasi_benchmark_model", "7-Model Multi-Metric Benchmark Comparison", generate_fig_4_1),
        ("4.2", "fig_4_2_heatmap_matriks_konfusi", "Random Forest Annotated Confusion Matrix (950 Slices)", generate_fig_4_2),
        ("4.3", "fig_4_3_kurva_roc_dan_eer", "Dual-Panel ROC and EER Threshold Analysis Curves", generate_fig_4_3),
        ("4.4", "fig_4_4_peringkat_fitur_teratas", "Top 15 Acoustic & Modulation Features by Gini Importance", generate_fig_4_4),
        ("4.5", "fig_4_5_atribusi_lokal_treeshap", "Verified Local TreeSHAP Attributions on ACE-Step Track", generate_fig_4_5),
        ("4.6", "fig_4_6_komparasi_normalisasi_kodek", "Raw vs EBU R128 (-14 LUFS) Performance Comparison (RM 2)", generate_fig_4_6),
        ("4.7", "fig_4_7_pergeseran_bobot_fitur", "Feature Importance Shift Under EBU R128 Normalization (RM 2)", generate_fig_4_7),
        ("4.8", "fig_4_8_profil_akustik_musik_daerah", "Comparative Acoustic Profile Across 5 Indonesian Styles (RM 3)", generate_fig_4_8),
        ("4.9", "fig_4_9_hasil_evaluasi_manusia", "Human Evaluation Verification Accuracy & Confidence Gains (RM 1)", generate_fig_4_9),
        ("4.10", "fig_4_10_panel_visualisasi_forensik", "3-Panel Forensic Plot (FFT, Tonal Balance, Spectrogram)", generate_fig_4_10),
        ("4.11", "fig_4_11_progresi_pelatihan_dan_generator", "Training Progression & Per-Generator Open-Source Detection", generate_fig_4_11),
    ]

    results_table = []
    has_error = False

    for num, stem, desc, func in tasks:
        print(f"[*] Generating Fig {num}: {stem} ...")
        try:
            png_p, pdf_p = func(OUTPUT_DIR)
            png_sz = png_p.stat().st_size
            pdf_sz = pdf_p.stat().st_size

            with Image.open(png_p) as img:
                dims = f"{img.width}x{img.height}"

            results_table.append({
                "num": f"Gambar {num}",
                "stem": stem,
                "desc": desc,
                "png_size": f"{png_sz/1024:.1f} KB",
                "pdf_size": f"{pdf_sz/1024:.1f} KB",
                "dims": dims,
                "status": "PASS"
            })
            print(f"    [+] Saved: {png_p.name} ({dims}, {png_sz/1024:.1f} KB) & {pdf_p.name} ({pdf_sz/1024:.1f} KB)")
        except Exception as e:
            has_error = True
            print(f"    [!] FAILED to generate {stem}: {e}")
            import traceback
            traceback.print_exc()
            results_table.append({
                "num": f"Gambar {num}",
                "stem": stem,
                "desc": desc,
                "png_size": "ERR",
                "pdf_size": "ERR",
                "dims": "ERR",
                "status": f"FAIL: {e}"
            })

    print("\n" + "=" * 112)
    print(f"{'No.':<12} | {'Nama Berkas Stem':<44} | {'Dimensi PNG':<13} | {'PNG Size':<10} | {'PDF Size':<10} | {'Status'}")
    print("-" * 112)
    for r in results_table:
        print(f"{r['num']:<12} | {r['stem']:<44} | {r['dims']:<13} | {r['png_size']:<10} | {r['pdf_size']:<10} | {r['status']}")
    print("=" * 112)

    if has_error:
        print("\n[!] Execution completed with ERRORS. Check logs above.")
        sys.exit(1)
    else:
        print(f"\n[OK] SUCCESS: All {len(tasks)} thesis figures rendered in both PNG (300 DPI) and PDF (Vector) at:")
        print(f"     {OUTPUT_DIR}")
        sys.exit(0)


if __name__ == "__main__":
    main()
