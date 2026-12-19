"""ML inference service with SHAP explainability, batch scoring, and dataset retraining."""

import json
import math
import os
import threading
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

from config import BASE_DIR, Config
from ml.generate_sample_data import FEATURE_COLUMNS

try:
    import shap
except ImportError:
    shap = None


class FraudModelService:
    """Thread-safe wrapper around the saved scikit-learn fraud pipeline and SHAP explainer."""

    def __init__(self) -> None:
        self._bundle: dict[str, Any] | None = None
        self._explainer: Any = None
        self._retrain_lock = threading.Lock()

    def load(self, force_reload: bool = False) -> dict[str, Any]:
        """Load the trained model artifact, retraining if missing or version-mismatched."""
        if self._bundle is not None and not force_reload:
            return self._bundle

        from ml.train_model import train_and_save

        needs_retrain = not os.path.exists(Config.MODEL_PATH)
        loaded_bundle: dict[str, Any] | None = None

        if not needs_retrain:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", InconsistentVersionWarning)
                    loaded_bundle = joblib.load(Config.MODEL_PATH)
                if loaded_bundle.get("sklearn_version") != sklearn.__version__:
                    needs_retrain = True
            except Exception as exc:
                print(
                    f"Existing model artifact is incompatible with scikit-learn "
                    f"{sklearn.__version__} ({exc}). Retraining automatically..."
                )
                needs_retrain = True

        if needs_retrain:
            train_and_save()
            loaded_bundle = joblib.load(Config.MODEL_PATH)

        self._bundle = loaded_bundle
        self._explainer = None
        return self._bundle

    def retrain(self, dataset_path: str | None = None, dataset_name: str | None = None) -> dict[str, Any]:
        """Retrain, keeping the current model unless the new one has a higher F1-score."""
        from ml.train_model import train_and_save

        if not self._retrain_lock.acquire(blocking=False):
            raise RuntimeError("Another retraining run is already in progress.")
        try:
            summary = train_and_save(dataset_path, dataset_name, only_if_better=True)
            if summary["saved"]:
                self.load(force_reload=True)
            return summary
        finally:
            self._retrain_lock.release()

    def get_thresholds(self) -> dict[str, float]:
        """Return the Medium and High risk cut-offs stored with the active model."""
        return self.load().get("thresholds") or {
            "medium": Config.MEDIUM_RISK_THRESHOLD,
            "high": Config.HIGH_RISK_THRESHOLD,
        }

    def _get_explainer(self, bundle: dict[str, Any]):
        """Build or return cached SHAP explainer for the active pipeline."""
        if shap is None:
            return None
        if self._explainer is not None:
            return self._explainer

        pipeline = bundle.get("explain_pipeline", bundle["model"])
        classifier = pipeline.named_steps.get("classifier")
        if classifier is None:
            return None

        try:
            # Tree ensembles (XGBoost booster or sklearn forests) use exact TreeSHAP
            if hasattr(classifier, "get_booster") or hasattr(classifier, "estimators_"):
                self._explainer = shap.TreeExplainer(classifier)
            else:
                bg = bundle.get("background_scaled")
                if bg is None:
                    bg = np.zeros((1, len(bundle.get("feature_columns", FEATURE_COLUMNS))))
                self._explainer = shap.LinearExplainer(classifier, bg)
        except Exception:
            self._explainer = None
        return self._explainer

    def validate_and_extract_features(self, payload: dict[str, Any]) -> dict[str, float]:
        """Validate numeric fields (Time, Amount, V1..V28) and return clean floats."""
        features: dict[str, float] = {}

        for col in FEATURE_COLUMNS:
            raw_val = payload.get(col)
            if raw_val is None or raw_val == "":
                raise ValueError(f"Missing required feature: {col}")
            try:
                num_val = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Feature '{col}' must be a valid number.") from exc

            if not math.isfinite(num_val):
                raise ValueError(f"Feature '{col}' must be a finite number.")

            if col == "Amount" and num_val < 0:
                raise ValueError("Transaction Amount cannot be negative.")
            if col == "Time" and num_val < 0:
                raise ValueError("Transaction Time cannot be negative.")

            features[col] = num_val

        return features

    def _classify_risk(self, fraud_prob: float, pred_class: int) -> tuple[str, str, bool]:
        """Map predicted probability and class into risk level and label."""
        thresholds = self.get_thresholds()
        if fraud_prob >= thresholds["high"]:
            risk_level = "High"
        elif fraud_prob >= thresholds["medium"]:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        prediction_label = "Fraudulent" if pred_class == 1 else "Genuine"
        is_suspicious = bool(pred_class == 1 or risk_level in ("Medium", "High"))
        return prediction_label, risk_level, is_suspicious

    def explain_transaction(self, features: dict[str, float], top_k: int = 8) -> dict[str, Any]:
        """Compute SHAP feature attributions explaining why the model scored a transaction."""
        bundle = self.load()
        pipeline = bundle.get("explain_pipeline", bundle["model"])
        cols = bundle.get("feature_columns", FEATURE_COLUMNS)

        input_df = pd.DataFrame([features])[cols]
        scaler = pipeline.named_steps.get("scaler")
        classifier = pipeline.named_steps.get("classifier")
        X_scaled = scaler.transform(input_df) if scaler is not None else input_df.to_numpy()

        explainer = self._get_explainer(bundle)
        shap_vector: np.ndarray | None = None
        base_value = 0.0
        method = "SHAP"

        if explainer is not None:
            try:
                raw_sv = explainer.shap_values(X_scaled)
                if isinstance(raw_sv, list):
                    shap_vector = np.asarray(raw_sv[1])[0]
                else:
                    arr = np.asarray(raw_sv)
                    if arr.ndim == 3:
                        shap_vector = arr[0, :, 1]
                    elif arr.ndim == 2:
                        shap_vector = arr[0]

                exp_val = explainer.expected_value
                if isinstance(exp_val, (list, tuple, np.ndarray)) and len(np.atleast_1d(exp_val)) > 1:
                    base_value = float(np.atleast_1d(exp_val)[1])
                else:
                    base_value = float(np.atleast_1d(exp_val)[0])
            except Exception:
                shap_vector = None

        # Graceful fallback if SHAP package is unavailable
        if shap_vector is None:
            method = "Model Feature Contribution"
            if hasattr(classifier, "feature_importances_"):
                weights = np.asarray(classifier.feature_importances_)
                shap_vector = weights * X_scaled[0]
            elif hasattr(classifier, "coef_"):
                weights = np.asarray(classifier.coef_[0])
                shap_vector = weights * X_scaled[0]
            else:
                shap_vector = np.zeros(len(cols))

        contributions = []
        for idx, col in enumerate(cols):
            val = float(features[col])
            sv = float(shap_vector[idx])
            contributions.append(
                {
                    "feature": col,
                    "value": round(val, 4),
                    "shap_value": round(sv, 4),
                    "abs_shap": round(abs(sv), 4),
                    "impact": "increases_fraud" if sv > 0 else "reduces_fraud",
                }
            )

        contributions.sort(key=lambda item: item["abs_shap"], reverse=True)
        top_features = contributions[:top_k]

        pos_drivers = [f for f in top_features if f["shap_value"] > 0][:3]
        neg_drivers = [f for f in top_features if f["shap_value"] < 0][:2]

        parts = []
        if pos_drivers:
            names = ", ".join(f"{d['feature']} ({d['value']})" for d in pos_drivers)
            parts.append(f"Risk-increasing factors: {names}")
        if neg_drivers:
            names = ", ".join(f"{d['feature']} ({d['value']})" for d in neg_drivers)
            parts.append(f"Risk-reducing factors: {names}")
        summary_text = ". ".join(parts) + "." if parts else "Balanced feature contributions."

        return {
            "method": method,
            "base_value": round(base_value, 4),
            "top_features": top_features,
            "summary_text": summary_text,
        }

    def predict_transaction(
        self, payload: dict[str, Any], include_explanation: bool = True
    ) -> dict[str, Any]:
        """Run the ML model on validated transaction features, classify risk, and explain."""
        bundle = self.load()
        model = bundle["model"]
        model_name = bundle.get("model_name", "XGBoost")
        cols = bundle.get("feature_columns", FEATURE_COLUMNS)

        features = self.validate_and_extract_features(payload)
        input_df = pd.DataFrame([features])[cols]

        prob_array = model.predict_proba(input_df)[0]
        fraud_prob = float(prob_array[1])
        genuine_prob = float(prob_array[0])
        pred_class = int(model.predict(input_df)[0])

        prediction_label, risk_level, is_suspicious = self._classify_risk(fraud_prob, pred_class)
        confidence = fraud_prob if pred_class == 1 else genuine_prob

        result = {
            "prediction": prediction_label,
            "is_fraud": pred_class == 1,
            "is_suspicious": is_suspicious,
            "fraud_probability": round(fraud_prob * 100.0, 2),
            "confidence": round(confidence * 100.0, 2),
            "risk_level": risk_level,
            "model_name": model_name,
            "features": features,
        }
        if include_explanation:
            result["explanation"] = self.explain_transaction(features)
        return result

    def predict_batch(self, feature_rows: list[dict[str, float]]) -> list[dict[str, Any]]:
        """Run vectorized ML predictions across many validated transaction rows."""
        if not feature_rows:
            return []

        bundle = self.load()
        model = bundle["model"]
        model_name = bundle.get("model_name", "XGBoost")
        cols = bundle.get("feature_columns", FEATURE_COLUMNS)

        input_df = pd.DataFrame(feature_rows)[cols]
        probs = model.predict_proba(input_df)
        preds = model.predict(input_df)

        results = []
        for idx, features in enumerate(feature_rows):
            fraud_prob = float(probs[idx, 1])
            genuine_prob = float(probs[idx, 0])
            pred_class = int(preds[idx])
            prediction_label, risk_level, is_suspicious = self._classify_risk(
                fraud_prob, pred_class
            )
            confidence = fraud_prob if pred_class == 1 else genuine_prob
            results.append(
                {
                    "prediction": prediction_label,
                    "is_fraud": pred_class == 1,
                    "is_suspicious": is_suspicious,
                    "fraud_probability": round(fraud_prob * 100.0, 2),
                    "confidence": round(confidence * 100.0, 2),
                    "risk_level": risk_level,
                    "model_name": model_name,
                    "features": features,
                }
            )
        return results

    def get_model_metrics(self) -> dict[str, Any]:
        """Return saved model evaluation metrics from disk."""
        if not os.path.exists(Config.METRICS_PATH):
            return {}
        with open(Config.METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_sample_cases(self) -> dict[str, Any]:
        """Return saved sample test cases for UI preset loading."""
        if not os.path.exists(Config.SAMPLE_CASES_PATH):
            return {}
        with open(Config.SAMPLE_CASES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_dataset_status(self) -> dict[str, Any]:
        """Return details about whether real Kaggle creditcard.csv or sample dataset is active."""
        real_path = Config.get_real_dataset_path()
        kaggle_exists = real_path is not None
        active_path = real_path or Config.SAMPLE_DATASET_PATH
        file_size_mb = (
            round(os.path.getsize(active_path) / (1024 * 1024), 2)
            if os.path.exists(active_path)
            else 0.0
        )
        metrics = self.get_model_metrics()
        name = os.path.basename(active_path)
        return {
            "is_kaggle_active": kaggle_exists,
            "active_dataset_name": f"{name} (Kaggle)" if kaggle_exists else f"{name} (Generated)",
            "active_dataset_path": os.path.relpath(active_path, BASE_DIR),
            "file_size_mb": file_size_mb,
            # Model is stale if the dataset on disk differs from what it was trained on
            "model_trained_on_real_data": str(metrics.get("dataset_source", "")).startswith("Kaggle"),
            "shap_available": shap is not None,
            "metrics": metrics,
        }


ml_service = FraudModelService()
