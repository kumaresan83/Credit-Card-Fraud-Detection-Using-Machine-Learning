import os


BASE_DIR = os.path.abspath(os.path.dirname(__file__))


class Config:
    """Application configuration for Credit Card Fraud Detection."""

    SECRET_KEY = os.environ.get("SECRET_KEY", "credit-card-fraud-detection-dev-key-2026")

    # Session cookie hardening (blocks the cookie on cross-site form posts)
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

    # Seeded administrator account (Settings, dataset & email config are admin-only)
    DEFAULT_ADMIN_EMAIL = "admin@fraudguard.local"
    # Password reset links expire after this many seconds
    PASSWORD_RESET_MAX_AGE = 30 * 60
    DATABASE_PATH = os.path.join(BASE_DIR, "database", "fraud_detection.db")
    DATA_DIR = os.path.join(BASE_DIR, "data")
    # Where datasets uploaded through the Settings page are stored (highest priority)
    KAGGLE_DATASET_PATH = os.path.join(DATA_DIR, "creditcard.csv")
    # Real Kaggle dataset locations checked in order; DATASET_PATH env var overrides all
    DATASET_CANDIDATE_PATHS = [
        os.environ.get("DATASET_PATH", ""),
        KAGGLE_DATASET_PATH,
        os.path.join(BASE_DIR, "Cridit_Card_Fraud_Detection", "DATASET.csv"),
    ]
    SAMPLE_DATASET_PATH = os.path.join(DATA_DIR, "sample_creditcard.csv")
    SAMPLE_CASES_PATH = os.path.join(DATA_DIR, "sample_test_cases.json")

    ML_DIR = os.path.join(BASE_DIR, "ml")
    MODEL_PATH = os.path.join(ML_DIR, "fraud_model.joblib")
    METRICS_PATH = os.path.join(ML_DIR, "model_metrics.json")

    # Costs per transaction used to derive the Low/Medium/High cut-offs during training.
    # These are project assumptions: change them to match the bank, then retrain.
    # The loss from a missed fraud is the average fraud Amount in the training data.
    REVIEW_COST = 5.0        # analyst checks one transaction
    FALSE_BLOCK_COST = 25.0  # a genuine customer is wrongly blocked

    # How CalibratedClassifierCV maps scores to probabilities: "sigmoid" or "isotonic"
    CALIBRATION_METHOD = "sigmoid"

    # Fallback risk thresholds, used only if the saved model has no cost-based ones
    MEDIUM_RISK_THRESHOLD = 0.30
    HIGH_RISK_THRESHOLD = 0.70

    # Upload limits
    MAX_CONTENT_LENGTH = 250 * 1024 * 1024  # Allow up to 250 MB for real Kaggle creditcard.csv
    MAX_BATCH_PREDICT_ROWS = 2000

    # Default SMTP settings (can be overridden in the UI or via environment variables)
    ADMIN_ALERT_EMAIL = os.environ.get("ADMIN_ALERT_EMAIL", "admin@fraudguard.local")
    SMTP_HOST = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
    SMTP_USER = os.environ.get("SMTP_USER", "")
    SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")
    SMTP_USE_TLS = os.environ.get("SMTP_USE_TLS", "1") == "1"

    @classmethod
    def get_real_dataset_path(cls) -> str | None:
        """Return the first existing real (Kaggle) dataset path, or None to use sample data."""
        for path in cls.DATASET_CANDIDATE_PATHS:
            if path and os.path.isfile(path):
                return path
        return None
