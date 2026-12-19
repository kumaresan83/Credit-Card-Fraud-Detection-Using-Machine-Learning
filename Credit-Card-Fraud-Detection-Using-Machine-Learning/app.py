"""Main Flask application entry point for Credit Card Fraud Detection."""

from flask import Flask, jsonify, session

from backend.auth import auth_bp
from backend.ml_service import ml_service
from backend.routes import main_bp
from config import Config
from database.db import get_connection, init_db


def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    app.config.from_object(Config)

    # Load model (automatically trains if missing or scikit-learn version differs)
    ml_service.load()
    init_db(predict_fn=ml_service.predict_transaction)

    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)

    @app.context_processor
    def inject_global_ui_state():
        """Provide logged-in user info and pending alert counts to all templates."""
        pending_alerts_count = 0
        if session.get("user_id"):
            conn = get_connection()
            try:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM transactions WHERE alert_status = 'Pending Review'"
                ).fetchone()
                pending_alerts_count = row["cnt"] if row else 0
            finally:
                conn.close()

        return {
            "current_user_name": session.get("user_name", ""),
            "current_user_email": session.get("user_email", ""),
            "current_user_role": session.get("user_role", "Fraud Analyst"),
            "current_user_is_admin": bool(session.get("is_admin")),
            "pending_alerts_count": pending_alerts_count,
        }

    @app.errorhandler(404)
    def not_found(_error):
        return jsonify({"error": "Requested resource was not found."}), 404

    @app.errorhandler(500)
    def server_error(_error):
        return jsonify({"error": "An unexpected internal server error occurred."}), 500

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)

