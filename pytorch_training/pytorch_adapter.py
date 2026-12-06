"""
PyTorch DeepAudioClassifier Adapter for MY-AIDETECTOR Backend Integration
Loads the trained v3 Residual MLP checkpoint (best_deep_audio_classifier.pt)
and performs slice-level and track-level inference on 120-D feature matrices.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np

logger = logging.getLogger("pytorch_adapter")


class PyTorchModelAdapter:
    """Singleton adapter to load and query PyTorch DeepAudioClassifier."""

    def __init__(self, checkpoint_path: Optional[Path] = None):
        self.model = None
        self.scaler_mean: Optional[np.ndarray] = None
        self.scaler_scale: Optional[np.ndarray] = None
        self.checkpoint_meta: Dict[str, Any] = {}
        self.is_loaded = False
        self.checkpoint_path = checkpoint_path or (
            Path(__file__).resolve().parent / "checkpoints" / "best_deep_audio_classifier.pt"
        )
        self._initialize()

    def _initialize(self):
        if not self.checkpoint_path.exists():
            logger.warning(f"PyTorch checkpoint not found at {self.checkpoint_path}")
            return
        try:
            import torch
            from .models.deep_audio_classifier import DeepAudioClassifier

            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            state_dict = ckpt.get("model_state_dict", {})
            input_dim = int(state_dict["fc1.weight"].shape[1]) if "fc1.weight" in state_dict else 120

            model = DeepAudioClassifier(input_dim=input_dim)
            model.load_state_dict(state_dict)
            model.eval()
            self.model = model

            if ckpt.get("scaler_mean") is not None and ckpt.get("scaler_scale") is not None:
                self.scaler_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
                self.scaler_scale = np.asarray(ckpt["scaler_scale"], dtype=np.float32)
                self.scaler_scale = np.where(np.abs(self.scaler_scale) < 1e-12, 1.0, self.scaler_scale)

            self.checkpoint_meta = {
                "model_name": ckpt.get("model_name", "DeepAudioClassifier (v3 ResMLP)"),
                "epoch": ckpt.get("epoch"),
                "val_acc": ckpt.get("metrics", {}).get("val_acc"),
                "val_eer": ckpt.get("metrics", {}).get("val_eer"),
            }
            self.is_loaded = True
            logger.info("PyTorch DeepAudioClassifier checkpoint loaded successfully.")
        except Exception as e:
            logger.warning(f"Could not initialize PyTorch DeepAudioClassifier: {e}")
            self.is_loaded = False

    def predict_features(self, X_raw: np.ndarray, fallback_scaled: Optional[np.ndarray] = None) -> Optional[Dict[str, Any]]:
        """
        Runs DeepAudioClassifier inference on (K, 120) raw feature matrix.
        """
        if not self.is_loaded or self.model is None:
            return None

        try:
            import torch

            if X_raw.ndim == 1:
                X_raw = X_raw.reshape(1, -1)

            if self.scaler_mean is not None and self.scaler_scale is not None and X_raw.shape[1] == len(self.scaler_mean):
                X_in = (X_raw - self.scaler_mean) / self.scaler_scale
            elif fallback_scaled is not None:
                X_in = fallback_scaled.reshape(1, -1) if fallback_scaled.ndim == 1 else fallback_scaled
            else:
                X_in = X_raw

            with torch.no_grad():
                tensor_x = torch.as_tensor(X_in, dtype=torch.float32)
                probs = self.model.predict_proba(tensor_x).cpu().numpy().reshape(-1)

            mean_prob = float(np.mean(probs))
            verdict = "SPOOF (AI-GENERATED)" if mean_prob >= 0.5 else "BONA-FIDE (HUMAN)"
            return {
                "architecture": "DeepAudioClassifier (v3 Residual MLP)",
                "prediction": verdict,
                "overall_ai_probability": round(mean_prob, 4),
                "overall_human_probability": round(1.0 - mean_prob, 4),
                "confidence_percent": round(abs(mean_prob - 0.5) * 200.0, 1),
                "slice_probabilities": [round(float(p), 4) for p in probs],
                "checkpoint_epoch": self.checkpoint_meta.get("epoch"),
            }
        except Exception as e:
            logger.error(f"Error during PyTorch DeepAudioClassifier inference: {e}")
            return None


_PYTORCH_ADAPTER_INSTANCE: Optional[PyTorchModelAdapter] = None


def get_pytorch_adapter() -> PyTorchModelAdapter:
    """Returns global singleton PyTorch adapter."""
    global _PYTORCH_ADAPTER_INSTANCE
    if _PYTORCH_ADAPTER_INSTANCE is None:
        _PYTORCH_ADAPTER_INSTANCE = PyTorchModelAdapter()
    return _PYTORCH_ADAPTER_INSTANCE
