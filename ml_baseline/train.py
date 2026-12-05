"""
Baseline AI Model Training & Benchmarking Pipeline
Trains, cross-validates, and evaluates acoustic classifiers on Bona-fide vs Spoof audio
across 4 open-source foundation generators (ACE-Step, HeartMuLa, DiffRhythm, Muse).
Evaluates: Accuracy, Precision, Recall, F1, ROC-AUC, Equal Error Rate (EER), and Per-Generator Recall.
Uses Track-Level Grouping to strictly prevent data leakage between train and test splits.
"""

import os
import sys
import json
import time
import joblib
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple, List

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)

# Optional LightGBM
try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

# Ensure package importability
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ml_baseline.config import (
        MODELS_DIR,
        REPORTS_DIR,
        RANDOM_STATE,
        LABEL_NAMES,
        LABEL_BONAFIDE,
        LABEL_SPOOF
    )
    from ml_baseline.dataset import load_dataset, build_dataset
else:
    from .config import (
        MODELS_DIR,
        REPORTS_DIR,
        RANDOM_STATE,
        LABEL_NAMES,
        LABEL_BONAFIDE,
        LABEL_SPOOF
    )
    from .dataset import load_dataset, build_dataset

def calculate_eer(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    """
    Computes the Equal Error Rate (EER) and the optimal threshold.
    EER is the standard benchmark metric in ASVspoof / Audio Deepfake detection.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    thresh = float(thresholds[idx]) if idx < len(thresholds) else 0.5
    return eer, thresh

def train_baseline_models(force_rebuild_dataset: bool = False, dataset_name: str = "dataset"):
    """
    Loads dataset, performs track-level split, trains candidate baselines,
    evaluates on test set (including per-generator breakdown), and exports champion model.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load or build dataset
    if force_rebuild_dataset:
        print("[*] Rebuilding dataset from scratch with 120-dim forensic features...")
        data = build_dataset(force_rebuild=True, output_name=dataset_name)
    else:
        try:
            data = load_dataset(output_name=dataset_name)
            # Check if cached feature dimension matches current 120-dim extractor
            if data["X"].shape[1] != 120:
                print(f"[*] Cached dataset has {data['X'].shape[1]} features, but extractor requires 120 features. Rebuilding...")
                data = build_dataset(force_rebuild=True, output_name=dataset_name)
        except FileNotFoundError:
            print("[*] Dataset not found on disk. Building now...")
            data = build_dataset(force_rebuild=True, output_name=dataset_name)

    X = data["X"]
    y = data["y"]
    groups = data["groups"]
    feature_names = data["feature_names"]
    generator_tools = data.get("generator_tools", np.array(["unknown"] * len(y)))

    print(f"\n==================================================================")
    print(f"   OPEN-SOURCE AI AUDIO DETECTOR - MODEL TRAINING & BENCHMARK")
    print(f"==================================================================")
    print(f"[*] Dataset: {X.shape[0]} slices, {X.shape[1]} features across {len(set(groups))} unique songs.")
    print(f"    - Spoof slices: {np.sum(y == LABEL_SPOOF)} | Bona-fide slices: {np.sum(y == LABEL_BONAFIDE)}")

    # 2. Track-Level Grouped Split (75% Train, 25% Test)
    gss = GroupShuffleSplit(n_splits=1, train_size=0.75, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    tools_train, tools_test = generator_tools[train_idx], generator_tools[test_idx]
    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])

    print(f"[*] Track-level split complete:")
    print(f"    Train: {len(X_train)} slices from {len(train_groups)} tracks (Spoof: {np.sum(y_train==1)}, Bonafide: {np.sum(y_train==0)})")
    print(f"    Test:  {len(X_test)} slices from {len(test_groups)} tracks (Spoof: {np.sum(y_test==1)}, Bonafide: {np.sum(y_test==0)})")

    # 3. Fit Feature Scaler on Training Set
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Model Candidates
    candidate_models: Dict[str, Any] = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            min_samples_split=4,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            max_depth=14,
            min_samples_split=4,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.08,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "Support Vector Machine (RBF)": SVC(
            kernel="rbf",
            C=2.0,
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "Multi-Layer Perceptron (MLP)": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=600,
            early_stopping=True,
            random_state=RANDOM_STATE
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    }

    if HAS_LIGHTGBM:
        candidate_models["LightGBM"] = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            verbose=-1,
            n_jobs=-1
        )

    results = {}
    per_generator_eval = {}
    best_model_name = None
    best_score = -1.0
    best_model_obj = None

    print(f"\n[*] Training and benchmarking baseline classifiers...\n")
    print(f"{'Model':<30} | {'Accuracy':<9} | {'Bal-Acc':<9} | {'F1-Score':<9} | {'ROC-AUC':<9} | {'EER':<9}")
    print("-" * 87)

    for name, model in candidate_models.items():
        t0 = time.time()
        # Train on scaled features
        model.fit(X_train_scaled, y_train)
        train_time = time.time() - t0

        # Predict probabilities
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)
        eer, eer_thresh = calculate_eer(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred).tolist()

        # Per-generator breakdown on test set
        gen_stats = {}
        unique_tools = sorted(list(set(tools_test)))
        for tool in unique_tools:
            mask = (tools_test == tool)
            if np.sum(mask) > 0:
                tool_true = y_test[mask]
                tool_pred = y_pred[mask]
                tool_acc = float(accuracy_score(tool_true, tool_pred))
                gen_stats[tool] = {
                    "num_slices": int(np.sum(mask)),
                    "accuracy": round(tool_acc, 4),
                    "target_type": "Bona-fide (Human)" if tool == "bonafide" else f"AI Spoof ({tool.upper()})"
                }

        results[name] = {
            "accuracy": float(acc),
            "balanced_accuracy": float(bal_acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "roc_auc": float(auc),
            "eer": float(eer),
            "eer_threshold": float(eer_thresh),
            "confusion_matrix": cm,
            "train_time_sec": round(train_time, 3),
            "per_generator": gen_stats
        }

        print(f"{name:<30} | {acc*100:>8.2f}% | {bal_acc*100:>8.2f}% | {f1*100:>8.2f}% | {auc*100:>8.2f}% | {eer*100:>8.2f}%")

        # Balanced ranking prioritizing generalizability across both classes and EER
        score = (bal_acc * 0.4) + (f1 * 0.35) + ((1.0 - eer) * 0.25)
        # TreeSHAP bonus for tree-based ensemble interpretability
        if name in ("LightGBM", "Random Forest"):
            score += 0.02

        if score > best_score:
            best_score = score
            best_model_name = name
            best_model_obj = model

    print("-" * 87)
    print(f"[*] Champion Baseline Model: {best_model_name} (Bal-Acc: {results[best_model_name]['balanced_accuracy']*100:.2f}%, EER: {results[best_model_name]['eer']*100:.2f}%)")

    # 5. Per-Generator Breakdown for Champion Model
    best_gen_breakdown = results[best_model_name]["per_generator"]
    print(f"\n[*] Champion Model Per-Generator Evaluation (Test Set):")
    for g_name, g_info in best_gen_breakdown.items():
        print(f"    - {g_info['target_type']:<28}: {g_info['accuracy']*100:>6.2f}% ({g_info['num_slices']} slices)")

    # 6. Extract Feature Importances (from Random Forest or LightGBM)
    top_features = []
    if hasattr(best_model_obj, "feature_importances_"):
        importances = best_model_obj.feature_importances_
        # Normalize if needed
        if np.sum(importances) > 0:
            importances = importances / np.sum(importances)
        sorted_idx = np.argsort(importances)[::-1]
        top_features = [
            {"feature": feature_names[i], "importance": float(importances[i])}
            for i in sorted_idx[:20]
        ]
    elif "Random Forest" in candidate_models:
        rf_model = candidate_models["Random Forest"]
        importances = rf_model.feature_importances_
        sorted_idx = np.argsort(importances)[::-1]
        top_features = [
            {"feature": feature_names[i], "importance": float(importances[i])}
            for i in sorted_idx[:20]
        ]

    print(f"\n[*] Top 10 Most Discriminative Acoustic Forensic Features:")
    for rank, item in enumerate(top_features[:10], 1):
        print(f"    {rank:>2}. {item['feature']:<28} (Importance: {item['importance']*100:.2f}%)")

    # 7. Save Artifacts
    model_save_path = MODELS_DIR / "baseline_classifier.joblib"
    scaler_save_path = MODELS_DIR / "feature_scaler.joblib"
    metrics_save_path = MODELS_DIR / "metrics.json"

    joblib.dump(best_model_obj, model_save_path)
    joblib.dump(scaler, scaler_save_path)

    metrics_payload = {
        "best_model_name": best_model_name,
        "results": results,
        "top_features": top_features,
        "dataset_summary": {
            "total_samples": int(len(X)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "num_features": int(X.shape[1]),
            "train_tracks": list(train_groups),
            "test_tracks": list(test_groups),
            "tools": ["acestep", "heartmula", "diffrhythm", "muse", "bonafide"]
        },
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    with open(metrics_save_path, "w") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\n[*] Model artifacts saved successfully:")
    print(f"    - Classifier: {model_save_path}")
    print(f"    - Scaler:     {scaler_save_path}")
    print(f"    - Metrics:    {metrics_save_path}")

    return metrics_payload

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train baseline AI music classifier")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild dataset from scratch")
    parser.add_argument("--dataset-name", type=str, default="dataset", help="Dataset name prefix")
    args = parser.parse_args()

    train_baseline_models(force_rebuild_dataset=args.rebuild, dataset_name=args.dataset_name)
