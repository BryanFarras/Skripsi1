"""
Multi-Class Generator Architecture Attribution Experiment (Post-Milestone 2)
Classifies audio segments into 5 discrete origin classes:
  0: BONAFIDE (Human Studio Reference - MUSDB18)
  1: ACESTEP  (ACE-Step v1.5 - 50.0 Hz DAC codec signature)
  2: DIFFRHYTHM (DiffRhythm DiT - 21.5 Hz VAE codec signature)
  3: HEARTMULA (HeartMuLa - 12.5 Hz HeartCodec signature)
  4: MUSE (Muse - 25.0 Hz MuCodec signature)

Evaluates strict Track-Level Grouped Split & 5-Fold StratifiedGroupKFold,
quantifies the discriminative contribution of Sub-Audio Envelope Modulation features,
and saves the trained 5-class attribution model for backend inference.
"""

import sys
import json
import time
import joblib
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ml_baseline.config import DATA_DIR, MODELS_DIR, REPORTS_DIR, RANDOM_STATE
else:
    from .config import DATA_DIR, MODELS_DIR, REPORTS_DIR, RANDOM_STATE


CLASS_ORDER = ["bonafide", "acestep", "diffrhythm", "heartmula", "muse"]
CLASS_LABELS_PRETTY = {
    "bonafide": "Bona-fide (Human Studio)",
    "acestep": "ACE-Step v1.5 (50.0 Hz DAC)",
    "diffrhythm": "DiffRhythm DiT (21.5 Hz VAE)",
    "heartmula": "HeartMuLa (12.5 Hz HeartCodec)",
    "muse": "Muse (25.0 Hz MuCodec)",
}


def stratified_multiclass_track_split(
    y_multi: np.ndarray,
    groups: np.ndarray,
    train_size: float = 0.75,
    random_state: int = RANDOM_STATE
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(random_state)
    train_groups, test_groups = set(), set()

    unique_groups = sorted(list(np.unique(groups)))
    group_to_cls = {g: int(y_multi[groups == g][0]) for g in unique_groups}

    for cls_id in np.unique(y_multi):
        cls_groups = [g for g, c in group_to_cls.items() if c == cls_id]
        rng.shuffle(cls_groups)
        n_tr = max(1, int(len(cls_groups) * train_size))
        train_groups.update(cls_groups[:n_tr])
        test_groups.update(cls_groups[n_tr:])

    train_idx = np.where(np.isin(groups, list(train_groups)))[0]
    test_idx = np.where(np.isin(groups, list(test_groups)))[0]
    return train_idx, test_idx


def run_multiclass_attribution() -> Dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    npz_path = DATA_DIR / "dataset.npz"
    d = np.load(npz_path, allow_pickle=True)
    X = d["X"].astype(np.float32)
    groups = d["groups"]
    tools = np.array([str(t).lower() for t in d["generator_tools"]])
    feature_names = [str(f) for f in d["feature_names"]]

    cls_to_idx = {c: i for i, c in enumerate(CLASS_ORDER)}
    y_multi = np.array([cls_to_idx[t] for t in tools], dtype=int)

    train_idx, test_idx = stratified_multiclass_track_split(y_multi, groups, train_size=0.75, random_state=RANDOM_STATE)
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y_multi[train_idx], y_multi[test_idx]

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    candidates = {
        "Random Forest (Multi-Class Champion)": RandomForestClassifier(
            n_estimators=300, max_depth=18, min_samples_split=3,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300, max_depth=20, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200, max_depth=10, learning_rate=0.08, random_state=RANDOM_STATE
        ),
        "MLP Neural Network": MLPClassifier(
            hidden_layer_sizes=(256, 128, 64), max_iter=300, random_state=RANDOM_STATE
        ),
    }

    benchmark_rows = {}
    champion_name = "Random Forest (Multi-Class Champion)"
    champion_model = None

    for name, clf in candidates.items():
        t0 = time.time()
        clf.fit(X_train_sc, y_train)
        fit_t = time.time() - t0
        y_prob = clf.predict_proba(X_test_sc)
        y_pred = np.argmax(y_prob, axis=1)

        acc = float(accuracy_score(y_test, y_pred))
        bal_acc = float(balanced_accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
        ovr_auc = float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro"))

        benchmark_rows[name] = {
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "macro_f1": round(macro_f1, 4),
            "macro_ovr_roc_auc": round(ovr_auc, 4),
            "train_time_sec": round(fit_t, 3),
        }
        if name == champion_name:
            champion_model = clf

    # Evaluate champion per-class metrics & confusion matrix
    y_prob_champ = champion_model.predict_proba(X_test_sc)
    y_pred_champ = np.argmax(y_prob_champ, axis=1)
    cm = confusion_matrix(y_test, y_pred_champ).tolist()
    cls_rep = classification_report(
        y_test, y_pred_champ, target_names=CLASS_ORDER, output_dict=True, zero_division=0
    )

    # 5-Fold StratifiedGroupKFold validation on Champion architecture
    sgkf = StratifiedGroupKFold(n_splits=5)
    fold_accs, fold_f1s = [], []
    for tr_i, va_i in sgkf.split(X, y_multi, groups):
        sc_f = StandardScaler()
        X_tr_f = sc_f.fit_transform(X[tr_i])
        X_va_f = sc_f.transform(X[va_i])
        clf_f = RandomForestClassifier(
            n_estimators=300, max_depth=18, min_samples_split=3,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        )
        clf_f.fit(X_tr_f, y_multi[tr_i])
        pred_f = clf_f.predict(X_va_f)
        fold_accs.append(float(accuracy_score(y_multi[va_i], pred_f)))
        fold_f1s.append(float(f1_score(y_multi[va_i], pred_f, average="macro")))

    # Ablation: With vs Without the 6 Sub-Audio Modulation Features
    mod_indices = [i for i, fn in enumerate(feature_names) if fn.startswith("mod_")]
    non_mod_indices = [i for i in range(len(feature_names)) if i not in mod_indices]
    clf_no_mod = RandomForestClassifier(
        n_estimators=300, max_depth=18, min_samples_split=3,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    )
    clf_no_mod.fit(X_train_sc[:, non_mod_indices], y_train)
    pred_no_mod = clf_no_mod.predict(X_test_sc[:, non_mod_indices])
    acc_no_mod = float(accuracy_score(y_test, pred_no_mod))
    f1_no_mod = float(f1_score(y_test, pred_no_mod, average="macro"))

    importances = champion_model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:15]
    top_features = [
        {"feature": feature_names[i], "importance_pct": round(float(importances[i] * 100.0), 2)}
        for i in top_idx
    ]
    mod_importance_sum_pct = round(float(np.sum(importances[mod_indices]) * 100.0), 2)

    # Save 5-class artifact for live inference
    artifact_path = MODELS_DIR / "multiclass_generator_classifier.joblib"
    joblib.dump({
        "model": champion_model,
        "scaler": scaler,
        "class_order": CLASS_ORDER,
        "class_labels_pretty": CLASS_LABELS_PRETTY,
        "feature_names": feature_names,
    }, artifact_path)

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_samples": int(len(X)),
        "num_tracks": int(len(np.unique(groups))),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "classes": CLASS_ORDER,
        "models_benchmark": benchmark_rows,
        "kfold_5_summary": {
            "mean_accuracy": round(float(np.mean(fold_accs)), 4),
            "std_accuracy": round(float(np.std(fold_accs)), 4),
            "mean_macro_f1": round(float(np.mean(fold_f1s)), 4),
            "std_macro_f1": round(float(np.std(fold_f1s)), 4),
        },
        "modulation_ablation": {
            "accuracy_114d_without_modulation": round(acc_no_mod, 4),
            "accuracy_120d_with_modulation": benchmark_rows[champion_name]["accuracy"],
            "macro_f1_114d_without_modulation": round(f1_no_mod, 4),
            "macro_f1_120d_with_modulation": benchmark_rows[champion_name]["macro_f1"],
            "modulation_6d_total_importance_pct": mod_importance_sum_pct,
        },
        "per_class_metrics": {
            c: {
                "precision": round(float(cls_rep[c]["precision"]), 4),
                "recall": round(float(cls_rep[c]["recall"]), 4),
                "f1_score": round(float(cls_rep[c]["f1-score"]), 4),
                "support": int(cls_rep[c]["support"]),
            }
            for c in CLASS_ORDER
        },
        "confusion_matrix": cm,
        "top_15_features": top_features,
    }

    json_out = REPORTS_DIR / "multiclass_attribution_report.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    champ_m = benchmark_rows[champion_name]
    md = f"""# Laporan Eksperimen Atribusi Multi-Kelas Asal Arsitektur Generator

**Tanggal Eksekusi:** `{summary['timestamp']}`  
**Cakupan Kelas (5 Kelas):** `BONAFIDE` (MUSDB18), `ACESTEP` (50,0 Hz DAC), `DIFFRHYTHM` (21,5 Hz VAE), `HEARTMULA` (12,5 Hz HeartCodec), `MUSE` (25,0 Hz MuCodec)  
**Skema Isolasi Lagu:** Stratified Track-Level Split (`{summary['train_samples']}` latih / `{summary['test_samples']}` uji dari `{summary['num_tracks']}` lagu unik) & 5-Fold `StratifiedGroupKFold`.

---

## 1. Perbandingan Model Klasifikasi Multi-Kelas (5 Kelas)

| Arsitektur Model | Akurasi | Balanced Acc | Macro F1-Score | Macro OvR ROC-AUC | Waktu Latih |
| :--- | :---: | :---: | :---: | :---: | :---: |
"""
    for mname, mres in benchmark_rows.items():
        md += f"| **{mname}** | {mres['accuracy']*100:.2f}% | {mres['balanced_accuracy']*100:.2f}% | {mres['macro_f1']*100:.2f}% | {mres['macro_ovr_roc_auc']*100:.2f}% | {mres['train_time_sec']:.3f}s |\n"

    md += f"""
- **Validasi Silang 5-Fold `StratifiedGroupKFold` (Random Forest):** Akurasi = **`{summary['kfold_5_summary']['mean_accuracy']*100:.2f}% ± {summary['kfold_5_summary']['std_accuracy']*100:.2f}%`**, Macro-F1 = **`{summary['kfold_5_summary']['mean_macro_f1']*100:.2f}% ± {summary['kfold_5_summary']['std_macro_f1']*100:.2f}%`**.

---

## 2. Performa Atribusi Per Keluarga Generator (Champion Model)

| Kelas / Arsitektur | Precision | Recall (Sensitivitas) | F1-Score | Segmen Uji |
| :--- | :---: | :---: | :---: | :---: |
"""
    for c in CLASS_ORDER:
        pm = summary["per_class_metrics"][c]
        md += f"| **{CLASS_LABELS_PRETTY[c]}** | {pm['precision']*100:.2f}% | {pm['recall']*100:.2f}% | {pm['f1_score']*100:.2f}% | {pm['support']} |\n"

    md += f"""
---

## 3. Uji Ablasi Fitur Periodisitas Modulasi Sub-Audio (6 Dimensi)

- **Tanpa Fitur Modulasi (114-D DSP Standar):** Akurasi = `{acc_no_mod*100:.2f}%`, Macro-F1 = `{f1_no_mod*100:.2f}%`
- **Dengan Fitur Modulasi Kodek (120-D Penuh):** Akurasi = **`{champ_m['accuracy']*100:.2f}%`**, Macro-F1 = **`{champ_m['macro_f1']*100:.2f}%`**
- **Total Kontribusi Importance 6 Fitur Modulasi (`mod_*`):** `{mod_importance_sum_pct}%`

### 10 Fitur Pembeda Antar-Generator Teratas:
"""
    for idx_f, item in enumerate(top_features[:10], 1):
        md += f"{idx_f}. `{item['feature']}`: **{item['importance_pct']}%**\n"

    md_out = REPORTS_DIR / "multiclass_attribution_report.md"
    with open(md_out, "w", encoding="utf-8") as f:
        f.write(md)

    print(f"[OK] Saved Multi-Class Generator Attribution Model: {artifact_path}")
    print(f"[OK] Saved Multi-Class Report: {md_out}")
    return summary


if __name__ == "__main__":
    res = run_multiclass_attribution()
    print("Champion Multi-Class Metrics:", res["models_benchmark"]["Random Forest (Multi-Class Champion)"])
    print("5-Fold Summary:", res["kfold_5_summary"])
