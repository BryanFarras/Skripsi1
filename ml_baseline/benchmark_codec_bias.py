"""
Empirical Benchmark: True MP3 128k CBR Codec & EBU R128 Loudness Standardization Test (CU2)
Answers Research Question 2 (RM 2):
1. Re-encodes BOTH classes to MP3 128 kbps CBR (libmp3lame -b:a 128k) -> 22,050 Hz mono
   -> EBU R128 (-14.0 LUFS) -> -1.0 dBTP true-peak limiter -> WAV PCM 16-bit.
2. Evaluates Logistic Regression & Random Forest on identical Track-Level Group splits
   using Balanced Accuracy & ROC-AUC with 95% Track-Cluster Bootstrap CIs across 5 seeds.
3. Computes TreeSHAP feature rank stability (Spearman rho & Kendall tau) and
   high-frequency (>7.7 kHz) attribution shift before vs after standardization.
"""

import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, Tuple, List
import numpy as np
import shap
from scipy.stats import spearmanr, kendalltau

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ml_baseline.config import RANDOM_STATE, REPORTS_DIR, DATA_DIR
    from ml_baseline.dataset import build_dataset, load_dataset
else:
    from .config import RANDOM_STATE, REPORTS_DIR, DATA_DIR
    from .dataset import build_dataset, load_dataset


def calculate_eer(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    if len(np.unique(y_true)) < 2:
        return 0.5, 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1.0 - tpr
    diffs = np.abs(fnr - fpr)
    idx = int(np.nanargmin(diffs))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    thresh = float(thresholds[idx]) if idx < len(thresholds) else 0.5
    return eer, thresh


def stratified_track_split(
    y: np.ndarray,
    groups: np.ndarray,
    train_size: float = 0.75,
    random_state: int = RANDOM_STATE
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(random_state)
    unique_groups = sorted(list(np.unique(groups)))
    group_labels = {g: int(y[groups == g][0]) for g in unique_groups}

    spoof_groups = [g for g, lbl in group_labels.items() if lbl == 1]
    bonafide_groups = [g for g, lbl in group_labels.items() if lbl == 0]
    rng.shuffle(spoof_groups)
    rng.shuffle(bonafide_groups)

    n_spoof_train = max(1, int(len(spoof_groups) * train_size))
    n_bonafide_train = max(1, int(len(bonafide_groups) * train_size))

    train_groups = set(spoof_groups[:n_spoof_train] + bonafide_groups[:n_bonafide_train])
    test_groups = set(spoof_groups[n_spoof_train:] + bonafide_groups[n_bonafide_train:])

    train_idx = np.where(np.isin(groups, list(train_groups)))[0]
    test_idx = np.where(np.isin(groups, list(test_groups)))[0]
    return train_idx, test_idx


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    test_groups: np.ndarray,
    n_boot_per_seed: int = 200,
    seeds: List[int] = [42, 101, 202, 303, 404]
) -> Dict[str, List[float]]:
    """Computes 95% CI via track-level cluster bootstrap across 5 random seeds (CU2.2)."""
    unique_tracks = np.unique(test_groups)
    track_to_idx = {t: np.where(test_groups == t)[0] for t in unique_tracks}
    bal_accs, aucs = [], []

    for sd in seeds:
        rng = np.random.RandomState(sd)
        for _ in range(n_boot_per_seed):
            sampled_tracks = rng.choice(unique_tracks, size=len(unique_tracks), replace=True)
            idx = np.concatenate([track_to_idx[t] for t in sampled_tracks])
            yt, yp = y_true[idx], y_prob[idx]
            if len(np.unique(yt)) < 2:
                continue
            bal_accs.append(float(balanced_accuracy_score(yt, (yp >= 0.5).astype(int))))
            aucs.append(float(roc_auc_score(yt, yp)))

    return {
        "balanced_accuracy_95ci": [round(float(np.percentile(bal_accs, 2.5)), 4), round(float(np.percentile(bal_accs, 97.5)), 4)] if bal_accs else [0.0, 0.0],
        "roc_auc_95ci": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)] if aucs else [0.0, 0.0],
    }


def evaluate_models_on_data(data: Dict[str, Any], condition_name: str) -> Tuple[Dict[str, Any], np.ndarray]:
    X = data["X"]
    y = data["y"]
    groups = data["groups"]
    feature_names = list(data["feature_names"])

    train_idx, test_idx = stratified_track_split(y, groups, train_size=0.75, random_state=RANDOM_STATE)
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    test_groups = groups[test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression (Linear)": LogisticRegression(
            max_iter=1000, C=1.0, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest (Non-linear)": RandomForestClassifier(
            n_estimators=200, max_depth=14, min_samples_split=4,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        )
    }

    eval_results: Dict[str, Any] = {
        "condition": condition_name,
        "total_samples": int(len(X)),
        "num_features": int(X.shape[1]),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_tracks": int(len(set(groups[train_idx]))),
        "test_tracks": int(len(set(test_groups))),
        "models": {}
    }

    rf_mean_abs_shap = np.zeros(X.shape[1], dtype=np.float64)

    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train_scaled, y_train)
        fit_time = time.time() - t0

        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)

        acc = float(accuracy_score(y_test, y_pred))
        bal_acc = float(balanced_accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        auc = float(roc_auc_score(y_test, y_prob))
        eer, thresh = calculate_eer(y_test, y_prob)
        ci = cluster_bootstrap_ci(y_test, y_prob, test_groups)

        res: Dict[str, Any] = {
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(auc, 4),
            "eer": round(eer, 4),
            "eer_threshold": round(thresh, 4),
            "balanced_accuracy_95ci": ci["balanced_accuracy_95ci"],
            "roc_auc_95ci": ci["roc_auc_95ci"],
            "fit_time_sec": round(fit_time, 3)
        }

        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            top_indices = np.argsort(importances)[::-1][:10]
            res["top_10_features"] = [
                {"feature": feature_names[idx], "importance": round(float(importances[idx]), 4)}
                for idx in top_indices
            ]

            # Compute exact TreeSHAP global mean(|phi|) on held-out test slices
            explainer = shap.TreeExplainer(model)
            raw_shap = explainer.shap_values(X_test_scaled)
            if isinstance(raw_shap, list) and len(raw_shap) > 1:
                shap_mat = np.asarray(raw_shap[1], dtype=np.float64)
            elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3:
                shap_mat = np.asarray(raw_shap[:, :, 1], dtype=np.float64)
            else:
                shap_mat = np.asarray(raw_shap, dtype=np.float64)
            rf_mean_abs_shap = np.mean(np.abs(shap_mat), axis=0)

            hf_mask = np.array([
                ("hf_ratio" in fn) or ("spec_rolloff" in fn)
                for fn in feature_names
            ], dtype=bool)
            total_shap_mass = float(np.sum(rf_mean_abs_shap)) + 1e-12
            hf_share = float(np.sum(rf_mean_abs_shap[hf_mask]) / total_shap_mass)
            res["high_freq_shap_share_pct"] = round(hf_share * 100.0, 2)

            top_shap_idx = np.argsort(rf_mean_abs_shap)[::-1][:10]
            res["top_10_shap_features"] = [
                {"feature": feature_names[idx], "mean_abs_shap": round(float(rf_mean_abs_shap[idx]), 5)}
                for idx in top_shap_idx
            ]

        if hasattr(model, "coef_"):
            coefs = np.abs(model.coef_[0])
            top_indices = np.argsort(coefs)[::-1][:10]
            res["top_10_features"] = [
                {"feature": feature_names[idx], "abs_coefficient": round(float(coefs[idx]), 4)}
                for idx in top_indices
            ]

        eval_results["models"][name] = res

    return eval_results, rf_mean_abs_shap


def run_codec_normalization_experiment(
    max_bonafide: int = 16,
    max_spoof_per_tool: int = 4,
    max_slices: int = 25,
    force_rebuild: bool = False
) -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 84)
    print("   EXPERIMENT CU2: TRUE MP3 128K CBR RE-ENCODING & EBU R128 (-14 LUFS) BIAS TEST")
    print("=" * 84)

    raw_meta_path = DATA_DIR / "dataset_raw_metadata.json"
    norm_meta_path = DATA_DIR / "dataset_norm_metadata.json"
    need_rebuild = force_rebuild

    if raw_meta_path.exists() and norm_meta_path.exists():
        with open(raw_meta_path, "r", encoding="utf-8") as f:
            rm = json.load(f)
        with open(norm_meta_path, "r", encoding="utf-8") as f:
            nm = json.load(f)
        if rm.get("num_features") != 120 or not nm.get("mp3_128k_cbr_standardized"):
            need_rebuild = True
    else:
        need_rebuild = True

    if need_rebuild:
        print("\n[*] Step 1A: Building 120-D RAW (Original Container & Loudness) dataset...")
        raw_data = build_dataset(
            max_bonafide_tracks=max_bonafide,
            max_spoof_per_tool=max_spoof_per_tool,
            max_slices_per_track=max_slices,
            force_rebuild=True,
            normalize_loudness=False,
            reencode_mp3_128k=False,
            output_name="dataset_raw"
        )
        print("\n[*] Step 1B: Building 120-D MP3 128k CBR + EBU R128 (-14 LUFS, -1 dBTP) dataset...")
        norm_data = build_dataset(
            max_bonafide_tracks=max_bonafide,
            max_spoof_per_tool=max_spoof_per_tool,
            max_slices_per_track=max_slices,
            force_rebuild=True,
            normalize_loudness=True,
            target_lufs=-14.0,
            reencode_mp3_128k=True,
            output_name="dataset_norm"
        )
    else:
        raw_data = load_dataset(output_name="dataset_raw")
        norm_data = load_dataset(output_name="dataset_norm")

    with open(norm_meta_path, "r", encoding="utf-8") as f:
        norm_meta = json.load(f)

    raw_results, shap_raw = evaluate_models_on_data(raw_data, condition_name="Raw (Unstandardized Container & Loudness)")
    norm_results, shap_norm = evaluate_models_on_data(norm_data, condition_name="Standardized (MP3 128k CBR + -14.0 LUFS + -1.0 dBTP)")

    rho, rho_p = spearmanr(shap_raw, shap_norm)
    tau, tau_p = kendalltau(shap_raw, shap_norm)

    rf_raw = raw_results["models"]["Random Forest (Non-linear)"]
    rf_norm = norm_results["models"]["Random Forest (Non-linear)"]
    lr_raw = raw_results["models"]["Logistic Regression (Linear)"]
    lr_norm = norm_results["models"]["Logistic Regression (Linear)"]

    auc_after = rf_norm["roc_auc"]
    if auc_after >= 0.95:
        interpretation = "AUC >= 0.95: Pemisahan kelas bertahan kuat murni dari karakteristik akustik & modulasi sintesis AI."
    elif auc_after >= 0.70:
        interpretation = "AUC 0.70-0.94: Sebagian pemisahan awal berasal dari kodek/kenyaringan, namun sinyal intrinsik sintesis AI tetap bertahan signifikan."
    else:
        interpretation = "AUC ~ 0.50: Pemisahan awal didominasi jalan pintas kodek/rekaman."

    shap_stability = {
        "spearman_rho": round(float(rho), 4),
        "spearman_p_value": float(rho_p),
        "kendall_tau": round(float(tau), 4),
        "kendall_p_value": float(tau_p),
        "hf_shap_share_raw_pct": rf_raw["high_freq_shap_share_pct"],
        "hf_shap_share_standardized_pct": rf_norm["high_freq_shap_share_pct"],
        "hf_shap_delta_pct": round(rf_norm["high_freq_shap_share_pct"] - rf_raw["high_freq_shap_share_pct"], 2),
        "limiter_engaged_bonafide_pct": norm_meta.get("limiter_engaged_bonafide_pct", 0.0),
        "limiter_engaged_spoof_pct": norm_meta.get("limiter_engaged_spoof_pct", 0.0),
        "pre_registered_interpretation": interpretation,
    }

    full_report = {
        "experiment_title": "True MP3 128 kbps CBR Re-Encoding & EBU R128 Loudness Standardization Test (CU2)",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": {
            "codec": "FFmpeg libmp3lame 128 kbps CBR -> 22,050 Hz Mono -> WAV PCM 16-bit",
            "loudness": "EBU R128 -14.0 LUFS",
            "true_peak_limiter": "-1.0 dBTP",
            "bootstrap": "Track-Cluster Bootstrap (95% CI, 5 seeds x 200 resamples)",
        },
        "shap_rank_stability": shap_stability,
        "raw_condition": raw_results,
        "normalized_condition": norm_results,
        "standardized_condition": norm_results,
    }

    json_report_path = REPORTS_DIR / "codec_normalization_experiment.json"
    with open(json_report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    md_content = f"""# Laporan Eksperimen Penyeragaman Kodek Sejati (MP3 128 kbps CBR) & Stabilitas TreeSHAP (CU2)

> **Tanggal Eksperimen:** `{full_report['timestamp']}`  
> **Protokol CU2.1:** Dekode gelombang mentah $\\to$ Re-encode seragam **FFmpeg `libmp3lame -b:a 128k` CBR** $\\to$ Dekode mono `22.050 Hz` $\\to$ Normalisasi **EBU R128 (`-14,0 LUFS`)** $\\to$ *True-Peak Limiter* **`-1,0 dBTP`** $\\to$ Kuantisasi **WAV PCM 16-bit** (`120` fitur akustik & modulasi).  
> **Partisi & Statistik CU2.2:** *Stratified Track-Level Grouping* identik + *Cluster Bootstrap per Lagu* (`95% CI`, 5 *seed*).

---

## 1. Perbandingan Performa Sebelum vs Sesudah Penyeragaman Kodek MP3 128k & -14 LUFS

| Kondisi Audio | Model | Balanced Acc (95% CI) | ROC-AUC (95% CI) | Akurasi | F1-Score | EER |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Raw (Wadah & LUFS Asli)** | Logistic Regression | {lr_raw['balanced_accuracy']*100:.2f}% ({lr_raw['balanced_accuracy_95ci'][0]*100:.1f}–{lr_raw['balanced_accuracy_95ci'][1]*100:.1f}%) | {lr_raw['roc_auc']*100:.2f}% ({lr_raw['roc_auc_95ci'][0]*100:.1f}–{lr_raw['roc_auc_95ci'][1]*100:.1f}%) | {lr_raw['accuracy']*100:.2f}% | {lr_raw['f1_score']*100:.2f}% | {lr_raw['eer']*100:.2f}% |
| | **Random Forest** | **{rf_raw['balanced_accuracy']*100:.2f}%** ({rf_raw['balanced_accuracy_95ci'][0]*100:.1f}–{rf_raw['balanced_accuracy_95ci'][1]*100:.1f}%) | **{rf_raw['roc_auc']*100:.2f}%** ({rf_raw['roc_auc_95ci'][0]*100:.1f}–{rf_raw['roc_auc_95ci'][1]*100:.1f}%) | {rf_raw['accuracy']*100:.2f}% | {rf_raw['f1_score']*100:.2f}% | {rf_raw['eer']*100:.2f}% |
| **2. Standardized (MP3 128k + -14 LUFS)** | Logistic Regression | {lr_norm['balanced_accuracy']*100:.2f}% ({lr_norm['balanced_accuracy_95ci'][0]*100:.1f}–{lr_norm['balanced_accuracy_95ci'][1]*100:.1f}%) | {lr_norm['roc_auc']*100:.2f}% ({lr_norm['roc_auc_95ci'][0]*100:.1f}–{lr_norm['roc_auc_95ci'][1]*100:.1f}%) | {lr_norm['accuracy']*100:.2f}% | {lr_norm['f1_score']*100:.2f}% | {lr_norm['eer']*100:.2f}% |
| | **Random Forest** | **{rf_norm['balanced_accuracy']*100:.2f}%** ({rf_norm['balanced_accuracy_95ci'][0]*100:.1f}–{rf_norm['balanced_accuracy_95ci'][1]*100:.1f}%) | **{rf_norm['roc_auc']*100:.2f}%** ({rf_norm['roc_auc_95ci'][0]*100:.1f}–{rf_norm['roc_auc_95ci'][1]*100:.1f}%) | {rf_norm['accuracy']*100:.2f}% | {rf_norm['f1_score']*100:.2f}% | {rf_norm['eer']*100:.2f}% |

- **Proporsi Trek Terkena *True-Peak Limiter* (`-1,0 dBTP`):** Bona-fide = `{shap_stability['limiter_engaged_bonafide_pct']}%`, Spoof = `{shap_stability['limiter_engaged_spoof_pct']}%`.
- **Tafsir Pra-Registrasi:** *{interpretation}*

---

## 2. Stabilitas Peringkat Atribusi TreeSHAP & Pergeseran Frekuensi Tinggi (CU2.3)

- **Korelasi Peringkat Spearman ($\\rho$):** `{shap_stability['spearman_rho']}` ($p = {shap_stability['spearman_p_value']:.3e}$)
- **Korelasi Peringkat Kendall ($\\tau$):** `{shap_stability['kendall_tau']}` ($p = {shap_stability['kendall_p_value']:.3e}$)
- **Porsi Atribusi SHAP Frekuensi Tinggi (`hf_ratio` & `spec_rolloff`):**
  - Sebelum Penyeragaman (Raw): `{shap_stability['hf_shap_share_raw_pct']}%`
  - Sesudah Penyeragaman (MP3 128k CBR + -14 LUFS): `{shap_stability['hf_shap_share_standardized_pct']}%` ($\\Delta = {shap_stability['hf_shap_delta_pct']:+.2f}\\%$)

### 5 Fitur TreeSHAP Teratas Sesudah Penyeragaman Kodek MP3 128k CBR:
{chr(10).join([f"1. `{item['feature']}` (`mean(|SHAP|)` = `{item['mean_abs_shap']}`)" for item in rf_norm['top_10_shap_features'][:5]])}

---

## 3. Catatan Keterbatasan & Ancaman Validitas (CU2.4)
Penyeragaman kodek ke MP3 128 kbps CBR menyamakan batas pemotongan pita atas (*low-pass cutoff* ~16 kHz) dan derau kuantisasi MDCT pada kedua kelas, namun secara fisik tidak menghapus 100% residu kompresi generasi pertama (*double compression / transcode artifact*) apabila berkas sumber awal sudah berasal dari wadah kompresi *lossy*.
"""

    md_report_path = REPORTS_DIR / "codec_normalization_experiment.md"
    with open(md_report_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"\n[OK] Saved CU2 Codec & SHAP Stability Report: {md_report_path}")
    return full_report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-bonafide", type=int, default=16)
    parser.add_argument("--max-spoof-per-tool", type=int, default=4)
    parser.add_argument("--max-slices", type=int, default=25)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    run_codec_normalization_experiment(
        max_bonafide=args.max_bonafide,
        max_spoof_per_tool=args.max_spoof_per_tool,
        max_slices=args.max_slices,
        force_rebuild=args.rebuild
    )
