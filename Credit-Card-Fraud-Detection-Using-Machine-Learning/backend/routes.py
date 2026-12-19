"""Main application page routes and REST API endpoints."""

import csv
from datetime import datetime
import io
import json
import os
import uuid

from flask import Blueprint, Response, jsonify, render_template, request, session
import pandas as pd

from backend.auth import admin_required, login_required
from backend.email_service import (
    get_email_logs,
    get_notification_settings,
    save_notification_settings,
    send_batch_fraud_alert_email,
    send_fraud_alert_email,
    send_test_email,
)
from backend.ml_service import ml_service
from backend.pdf_service import generate_transaction_pdf
from config import Config
from database.db import get_connection
from ml.generate_sample_data import FEATURE_COLUMNS
from ml.train_model import validate_dataset_columns

main_bp = Blueprint("main", __name__)


def _row_to_dict(row) -> dict:
    """Convert a sqlite3.Row transaction record to a serializable dictionary."""
    data = dict(row)
    if "features_json" in data and data["features_json"]:
        try:
            data["features"] = json.loads(data["features_json"])
        except json.JSONDecodeError:
            data["features"] = {}
        data.pop("features_json", None)

    if "explanation_json" in data:
        raw_exp = data.pop("explanation_json", None)
        if raw_exp:
            try:
                data["explanation"] = json.loads(raw_exp)
            except json.JSONDecodeError:
                data["explanation"] = {}
        else:
            data["explanation"] = {}
    return data


def _build_transaction_filters(args) -> tuple[str, list]:
    """Build parameterized SQL WHERE clause from query arguments."""
    clauses = ["1=1"]
    params: list = []

    search = (args.get("search") or "").strip()
    if search:
        clauses.append("transaction_id LIKE ?")
        params.append(f"%{search}%")

    status = (args.get("status") or "all").strip()
    if status in ("Genuine", "Fraudulent"):
        clauses.append("prediction = ?")
        params.append(status)

    risk_level = (args.get("risk_level") or "all").strip()
    if risk_level in ("Low", "Medium", "High"):
        clauses.append("risk_level = ?")
        params.append(risk_level)

    start_date = (args.get("start_date") or "").strip()
    if start_date:
        clauses.append("substr(created_at, 1, 10) >= ?")
        params.append(start_date)

    end_date = (args.get("end_date") or "").strip()
    if end_date:
        clauses.append("substr(created_at, 1, 10) <= ?")
        params.append(end_date)

    min_amount = (args.get("min_amount") or "").strip()
    if min_amount != "":
        try:
            clauses.append("amount >= ?")
            params.append(float(min_amount))
        except ValueError:
            raise ValueError("Minimum amount must be a valid number.")

    max_amount = (args.get("max_amount") or "").strip()
    if max_amount != "":
        try:
            clauses.append("amount <= ?")
            params.append(float(max_amount))
        except ValueError:
            raise ValueError("Maximum amount must be a valid number.")

    return " AND ".join(clauses), params


# ---------------------------------------------------------------------------
# HTML Page Routes
# ---------------------------------------------------------------------------


@main_bp.route("/")
@main_bp.route("/dashboard")
@login_required
def dashboard():
    """Render the main Dashboard page."""
    return render_template("dashboard.html", active_page="dashboard")


@main_bp.route("/new-transaction")
@login_required
def new_transaction():
    """Render the New Transaction prediction & CSV batch upload page."""
    default_txn_id = f"TXN-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    pca_features = [f"V{i}" for i in range(1, 29)]
    key_pca_features = ["V3", "V4", "V10", "V11", "V12", "V14", "V17"]
    other_pca_features = [col for col in pca_features if col not in key_pca_features]
    return render_template(
        "new_transaction.html",
        active_page="new_transaction",
        default_txn_id=default_txn_id,
        key_pca_features=key_pca_features,
        other_pca_features=other_pca_features,
        all_feature_columns=FEATURE_COLUMNS,
        thresholds=ml_service.get_thresholds(),
    )


@main_bp.route("/history")
@login_required
def history():
    """Render the Transaction History page."""
    return render_template("history.html", active_page="history")


@main_bp.route("/alerts")
@login_required
def alerts():
    """Render the Fraud Alerts page."""
    return render_template("alerts.html", active_page="alerts")


@main_bp.route("/reports")
@login_required
def reports():
    """Render the Reports & Analytics page."""
    return render_template("reports.html", active_page="reports")


@main_bp.route("/settings")
@admin_required
def settings():
    """Render the Dataset Integration & Admin Email Notification Settings page."""
    return render_template("settings.html", active_page="settings")


# ---------------------------------------------------------------------------
# Dashboard & Sample Presets
# ---------------------------------------------------------------------------


@main_bp.route("/api/dashboard", methods=["GET"])
@login_required
def api_dashboard():
    """Return summary KPIs, chart series, and recent transactions."""
    conn = get_connection()
    try:
        summary_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_transactions,
                COALESCE(SUM(CASE WHEN prediction = 'Genuine' THEN 1 ELSE 0 END), 0) AS genuine_transactions,
                COALESCE(SUM(CASE WHEN prediction = 'Fraudulent' THEN 1 ELSE 0 END), 0) AS fraud_transactions,
                COALESCE(SUM(CASE WHEN alert_status = 'Pending Review' THEN 1 ELSE 0 END), 0) AS pending_alerts,
                COALESCE(SUM(amount), 0) AS total_amount,
                COALESCE(SUM(CASE WHEN prediction = 'Fraudulent' THEN amount ELSE 0 END), 0) AS fraud_amount
            FROM transactions
            """
        ).fetchone()

        total = summary_row["total_transactions"] or 0
        fraud_count = summary_row["fraud_transactions"] or 0
        genuine_count = summary_row["genuine_transactions"] or 0
        fraud_pct = round((fraud_count / total) * 100.0, 2) if total > 0 else 0.0

        recent_rows = conn.execute(
            """
            SELECT id, transaction_id, amount, transaction_time, prediction,
                   fraud_probability, confidence, risk_level, alert_status, created_at
            FROM transactions
            ORDER BY created_at DESC, id DESC
            LIMIT 8
            """
        ).fetchall()

        daily_rows = conn.execute(
            """
            SELECT
                substr(created_at, 1, 10) AS tx_date,
                SUM(CASE WHEN prediction = 'Genuine' THEN 1 ELSE 0 END) AS genuine_count,
                SUM(CASE WHEN prediction = 'Fraudulent' THEN 1 ELSE 0 END) AS fraud_count
            FROM transactions
            GROUP BY substr(created_at, 1, 10)
            ORDER BY tx_date ASC
            LIMIT 14
            """
        ).fetchall()

        risk_rows = conn.execute(
            """
            SELECT risk_level, COUNT(*) AS count
            FROM transactions
            GROUP BY risk_level
            """
        ).fetchall()
    finally:
        conn.close()

    risk_map = {"Low": 0, "Medium": 0, "High": 0}
    for r in risk_rows:
        if r["risk_level"] in risk_map:
            risk_map[r["risk_level"]] = r["count"]

    return jsonify(
        {
            "summary": {
                "total_transactions": total,
                "genuine_transactions": genuine_count,
                "fraud_transactions": fraud_count,
                "fraud_percentage": fraud_pct,
                "pending_alerts": summary_row["pending_alerts"] or 0,
                "total_amount": round(float(summary_row["total_amount"] or 0), 2),
                "fraud_amount": round(float(summary_row["fraud_amount"] or 0), 2),
            },
            "recent_transactions": [dict(r) for r in recent_rows],
            "daily_stats": [dict(r) for r in daily_rows],
            "risk_distribution": risk_map,
        }
    )


@main_bp.route("/api/samples", methods=["GET"])
@login_required
def api_samples():
    """Return sample genuine, borderline, and fraud feature sets for quick testing."""
    return jsonify(ml_service.get_sample_cases())


# ---------------------------------------------------------------------------
# Single & Batch CSV Transaction Predictions + SHAP
# ---------------------------------------------------------------------------


@main_bp.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    """Validate inputs, run ML prediction + SHAP explanation, save to SQLite, and notify admin."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be valid JSON."}), 400

    txn_id = str(payload.get("transaction_id") or "").strip()
    if not txn_id:
        txn_id = f"TXN-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    if len(txn_id) > 64:
        return jsonify({"error": "Transaction ID must be 64 characters or fewer."}), 400

    try:
        result = ml_service.predict_transaction(payload, include_explanation=True)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    alert_status = "Pending Review" if result["is_suspicious"] else "None"
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    amount = result["features"]["Amount"]
    txn_time = result["features"]["Time"]
    explanation = result.get("explanation", {})

    conn = get_connection()
    try:
        existing = conn.execute(
            "SELECT id FROM transactions WHERE transaction_id = ?", (txn_id,)
        ).fetchone()
        if existing:
            return jsonify(
                {"error": f"Transaction ID '{txn_id}' already exists. Please enter a unique ID."}
            ), 400

        cursor = conn.execute(
            """
            INSERT INTO transactions (
                transaction_id, user_id, amount, transaction_time, features_json,
                explanation_json, prediction, fraud_probability, confidence, risk_level,
                alert_status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                txn_id,
                session.get("user_id"),
                amount,
                txn_time,
                json.dumps(result["features"]),
                json.dumps(explanation),
                result["prediction"],
                result["fraud_probability"],
                result["confidence"],
                result["risk_level"],
                alert_status,
                created_at,
            ),
        )
        conn.commit()
        new_id = cursor.lastrowid
    finally:
        conn.close()

    email_notification = None
    if result["is_fraud"]:
        email_notification = send_fraud_alert_email(
            {
                "transaction_id": txn_id,
                "amount": round(amount, 2),
                "fraud_probability": result["fraud_probability"],
                "risk_level": result["risk_level"],
                "created_at": created_at,
                "explanation": explanation,
            }
        )

    return (
        jsonify(
            {
                "id": new_id,
                "transaction_id": txn_id,
                "amount": round(amount, 2),
                "transaction_time": round(txn_time, 2),
                "prediction": result["prediction"],
                "is_fraud": result["is_fraud"],
                "is_suspicious": result["is_suspicious"],
                "fraud_probability": result["fraud_probability"],
                "confidence": result["confidence"],
                "risk_level": result["risk_level"],
                "alert_status": alert_status,
                "model_name": result["model_name"],
                "created_at": created_at,
                "explanation": explanation,
                "email_notification": email_notification,
            }
        ),
        201,
    )


@main_bp.route("/api/transactions/batch-template", methods=["GET"])
@login_required
def api_batch_template():
    """Download a ready-to-test sample CSV file for Batch CSV Upload."""
    samples = ml_service.get_sample_cases()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["transaction_id"] + FEATURE_COLUMNS)

    batch_specs = [
        ("BATCH-DEMO-01", "genuine", 39.95),
        ("BATCH-DEMO-02", "genuine", 124.50),
        ("BATCH-DEMO-03", "medium", 490.00),
        ("BATCH-DEMO-04", "fraud", 1850.00),
        ("BATCH-DEMO-05", "genuine", 62.10),
    ]
    for txn_id, case_key, amount in batch_specs:
        feats = dict((samples.get(case_key) or samples.get("genuine") or {}).get("features", {}))
        if not feats:
            feats = {col: 0.0 for col in FEATURE_COLUMNS}
        feats["Amount"] = amount
        writer.writerow([txn_id] + [feats.get(col, 0.0) for col in FEATURE_COLUMNS])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_batch_transactions.csv"},
    )


@main_bp.route("/api/transactions/batch-upload", methods=["POST"])
@login_required
def api_batch_upload():
    """Upload a CSV of transactions, validate, run batch ML predictions, save & alert admin."""
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify({"error": "Please select a CSV file to upload."}), 400
    if not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Uploaded file must be a .csv file."}), 400

    try:
        df = pd.read_csv(file)
    except Exception as exc:
        return jsonify({"error": f"Could not parse CSV file: {exc}"}), 400

    if df.empty:
        return jsonify({"error": "The uploaded CSV file contains no transaction rows."}), 400

    if len(df) > Config.MAX_BATCH_PREDICT_ROWS:
        return jsonify(
            {"error": f"Batch size exceeds limit of {Config.MAX_BATCH_PREDICT_ROWS} rows per upload."}
        ), 400

    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        return jsonify({"error": f"CSV is missing required feature columns: {missing_cols}"}), 400

    validated_rows: list[dict[str, float]] = []
    txn_ids: list[str] = []
    batch_stamp = datetime.now().strftime("%Y%m%d%H%M%S")

    for idx, row in df.iterrows():
        row_dict = row.to_dict()
        raw_id = str(row_dict.get("transaction_id") or "").strip()
        if not raw_id or raw_id.lower() == "nan":
            raw_id = f"TXN-CSV-{batch_stamp}-{idx + 1:04d}"
        if len(raw_id) > 64:
            return jsonify({"error": f"Row {idx + 1}: transaction_id exceeds 64 characters."}), 400

        try:
            clean_features = ml_service.validate_and_extract_features(row_dict)
        except ValueError as exc:
            return jsonify({"error": f"Row {idx + 1} ({raw_id}): {exc}"}), 400

        txn_ids.append(raw_id)
        validated_rows.append(clean_features)

    if len(set(txn_ids)) != len(txn_ids):
        return jsonify({"error": "CSV contains duplicate transaction_id values."}), 400

    conn = get_connection()
    try:
        placeholders = ",".join("?" for _ in txn_ids)
        existing_rows = conn.execute(
            f"SELECT transaction_id FROM transactions WHERE transaction_id IN ({placeholders})",
            txn_ids,
        ).fetchall()
        if existing_rows:
            dups = [r["transaction_id"] for r in existing_rows[:5]]
            return jsonify(
                {
                    "error": f"Transaction ID(s) already exist in database: {dups}. "
                    "This file (or some of its rows) was already uploaded. Change the "
                    "transaction_id values, or remove the transaction_id column so new IDs "
                    "are generated automatically."
                }
            ), 400

        results = ml_service.predict_batch(validated_rows)
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        saved_items = []
        flagged_for_email = []

        for txn_id, res in zip(txn_ids, results):
            alert_status = "Pending Review" if res["is_suspicious"] else "None"
            amount = res["features"]["Amount"]
            txn_time = res["features"]["Time"]

            cursor = conn.execute(
                """
                INSERT INTO transactions (
                    transaction_id, user_id, amount, transaction_time, features_json,
                    explanation_json, prediction, fraud_probability, confidence, risk_level,
                    alert_status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    txn_id,
                    session.get("user_id"),
                    amount,
                    txn_time,
                    json.dumps(res["features"]),
                    None,
                    res["prediction"],
                    res["fraud_probability"],
                    res["confidence"],
                    res["risk_level"],
                    alert_status,
                    created_at,
                ),
            )
            item = {
                "id": cursor.lastrowid,
                "transaction_id": txn_id,
                "amount": round(amount, 2),
                "prediction": res["prediction"],
                "fraud_probability": res["fraud_probability"],
                "confidence": res["confidence"],
                "risk_level": res["risk_level"],
                "alert_status": alert_status,
                "created_at": created_at,
            }
            saved_items.append(item)
            if res["is_fraud"]:
                flagged_for_email.append(item)

        conn.commit()
    finally:
        conn.close()

    email_notification = None
    if flagged_for_email:
        email_notification = send_batch_fraud_alert_email(flagged_for_email)

    fraud_count = sum(1 for item in saved_items if item["prediction"] == "Fraudulent")
    genuine_count = len(saved_items) - fraud_count

    return (
        jsonify(
            {
                "total_processed": len(saved_items),
                "genuine_count": genuine_count,
                "fraud_count": fraud_count,
                "suspicious_count": sum(1 for item in saved_items if item["alert_status"] == "Pending Review"),
                "email_notification": email_notification,
                "transactions": saved_items,
            }
        ),
        201,
    )


# ---------------------------------------------------------------------------
# History & Transaction Details (with SHAP Explanation)
# ---------------------------------------------------------------------------


@main_bp.route("/api/transactions", methods=["GET"])
@login_required
def api_transactions():
    """Return filtered transaction history list."""
    try:
        where_sql, params = _build_transaction_filters(request.args)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    conn = get_connection()
    try:
        rows = conn.execute(
            f"""
            SELECT id, transaction_id, amount, transaction_time, prediction,
                   fraud_probability, confidence, risk_level, alert_status,
                   reviewed_by, reviewed_at, created_at
            FROM transactions
            WHERE {where_sql}
            ORDER BY created_at DESC, id DESC
            """,
            params,
        ).fetchall()
    finally:
        conn.close()

    return jsonify({"transactions": [dict(r) for r in rows], "count": len(rows)})


@main_bp.route("/api/transactions/<int:txn_pk>", methods=["GET"])
@login_required
def api_transaction_detail(txn_pk: int):
    """Return full details including PCA features and SHAP explanation."""
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM transactions WHERE id = ?", (txn_pk,)).fetchone()
    finally:
        conn.close()

    if row is None:
        return jsonify({"error": "Transaction not found."}), 404

    data = _row_to_dict(row)
    if (not data.get("explanation") or not data["explanation"].get("top_features")) and data.get("features"):
        try:
            data["explanation"] = ml_service.explain_transaction(data["features"])
        except Exception:
            data["explanation"] = {}
    return jsonify(data)


# ---------------------------------------------------------------------------
# Fraud Alerts
# ---------------------------------------------------------------------------


@main_bp.route("/api/alerts", methods=["GET"])
@login_required
def api_alerts():
    """Return suspicious transactions for the Fraud Alerts page."""
    alert_filter = (request.args.get("alert_status") or "all").strip()
    risk_filter = (request.args.get("risk_level") or "all").strip()

    clauses = ["(alert_status != 'None' OR prediction = 'Fraudulent' OR risk_level IN ('Medium', 'High'))"]
    params: list = []

    if alert_filter in ("Pending Review", "Reviewed"):
        clauses.append("alert_status = ?")
        params.append(alert_filter)

    if risk_filter in ("Low", "Medium", "High"):
        clauses.append("risk_level = ?")
        params.append(risk_filter)

    where_sql = " AND ".join(clauses)

    conn = get_connection()
    try:
        rows = conn.execute(
            f"""
            SELECT id, transaction_id, amount, transaction_time, prediction,
                   fraud_probability, confidence, risk_level, alert_status,
                   reviewed_by, reviewed_at, review_note, created_at
            FROM transactions
            WHERE {where_sql}
            ORDER BY
                CASE WHEN alert_status = 'Pending Review' THEN 0 ELSE 1 END,
                fraud_probability DESC,
                created_at DESC
            """,
            params,
        ).fetchall()

        counts_row = conn.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN alert_status = 'Pending Review' THEN 1 ELSE 0 END), 0) AS pending_count,
                COALESCE(SUM(CASE WHEN alert_status = 'Reviewed' THEN 1 ELSE 0 END), 0) AS reviewed_count
            FROM transactions
            """
        ).fetchone()
    finally:
        conn.close()

    return jsonify(
        {
            "alerts": [dict(r) for r in rows],
            "pending_count": counts_row["pending_count"] or 0,
            "reviewed_count": counts_row["reviewed_count"] or 0,
        }
    )


@main_bp.route("/api/alerts/<int:txn_pk>/review", methods=["POST"])
@login_required
def api_review_alert(txn_pk: int):
    """Mark a suspicious transaction alert as Reviewed."""
    payload = request.get_json(silent=True) or {}
    review_note = str(payload.get("review_note") or "").strip()[:300]
    reviewer = session.get("user_name") or session.get("user_email") or "Analyst"
    reviewed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = get_connection()
    try:
        existing = conn.execute(
            "SELECT id, alert_status FROM transactions WHERE id = ?", (txn_pk,)
        ).fetchone()
        if existing is None:
            return jsonify({"error": "Transaction alert not found."}), 404

        conn.execute(
            """
            UPDATE transactions
            SET alert_status = 'Reviewed',
                reviewed_by = ?,
                reviewed_at = ?,
                review_note = ?
            WHERE id = ?
            """,
            (reviewer, reviewed_at, review_note or "Reviewed and verified by analyst.", txn_pk),
        )
        conn.commit()

        updated = conn.execute(
            """
            SELECT id, transaction_id, amount, transaction_time, prediction,
                   fraud_probability, confidence, risk_level, alert_status,
                   reviewed_by, reviewed_at, review_note, created_at
            FROM transactions
            WHERE id = ?
            """,
            (txn_pk,),
        ).fetchone()
    finally:
        conn.close()

    return jsonify({"message": "Alert marked as Reviewed.", "alert": dict(updated)})


# ---------------------------------------------------------------------------
# Reports, CSV Export & PDF Export
# ---------------------------------------------------------------------------


@main_bp.route("/api/reports", methods=["GET"])
@login_required
def api_reports():
    """Return aggregated reports, genuine/fraud breakdowns, and ML metrics."""
    conn = get_connection()
    try:
        all_rows = conn.execute(
            """
            SELECT id, transaction_id, amount, transaction_time, prediction,
                   fraud_probability, confidence, risk_level, alert_status, created_at
            FROM transactions
            ORDER BY created_at DESC, id DESC
            """
        ).fetchall()

        daily_rows = conn.execute(
            """
            SELECT
                substr(created_at, 1, 10) AS tx_date,
                SUM(CASE WHEN prediction = 'Genuine' THEN 1 ELSE 0 END) AS genuine_count,
                SUM(CASE WHEN prediction = 'Fraudulent' THEN 1 ELSE 0 END) AS fraud_count,
                COALESCE(SUM(amount), 0) AS total_amount
            FROM transactions
            GROUP BY substr(created_at, 1, 10)
            ORDER BY tx_date ASC
            """
        ).fetchall()
    finally:
        conn.close()

    txns = [dict(r) for r in all_rows]
    fraud_txns = [t for t in txns if t["prediction"] == "Fraudulent"]
    genuine_txns = [t for t in txns if t["prediction"] == "Genuine"]

    total_count = len(txns)
    fraud_count = len(fraud_txns)
    genuine_count = len(genuine_txns)
    total_amount = round(sum(float(t["amount"]) for t in txns), 2)
    fraud_amount = round(sum(float(t["amount"]) for t in fraud_txns), 2)
    genuine_amount = round(sum(float(t["amount"]) for t in genuine_txns), 2)

    risk_counts = {"Low": 0, "Medium": 0, "High": 0}
    for t in txns:
        if t["risk_level"] in risk_counts:
            risk_counts[t["risk_level"]] += 1

    return jsonify(
        {
            "summary": {
                "total_count": total_count,
                "genuine_count": genuine_count,
                "fraud_count": fraud_count,
                "fraud_rate": round((fraud_count / total_count) * 100.0, 2) if total_count else 0.0,
                "total_amount": total_amount,
                "fraud_amount": fraud_amount,
                "genuine_amount": genuine_amount,
                "avg_amount": round(total_amount / total_count, 2) if total_count else 0.0,
            },
            "risk_counts": risk_counts,
            "daily_stats": [dict(r) for r in daily_rows],
            "fraud_transactions": fraud_txns,
            "genuine_transactions": genuine_txns,
            "model_metrics": ml_service.get_model_metrics(),
        }
    )


@main_bp.route("/api/reports/export", methods=["GET"])
@login_required
def api_export_csv():
    """Export all, fraud-only, or genuine-only transactions as a downloadable CSV."""
    report_type = (request.args.get("type") or "all").strip().lower()
    query_args = request.args.to_dict()

    if report_type == "fraud":
        query_args["status"] = "Fraudulent"
        filename = "fraud_transactions_report.csv"
    elif report_type == "genuine":
        query_args["status"] = "Genuine"
        filename = "genuine_transactions_report.csv"
    else:
        filename = "all_transactions_report.csv"

    try:
        where_sql, params = _build_transaction_filters(query_args)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    conn = get_connection()
    try:
        rows = conn.execute(
            f"""
            SELECT transaction_id, amount, transaction_time, prediction,
                   fraud_probability, confidence, risk_level, alert_status,
                   reviewed_by, reviewed_at, created_at
            FROM transactions
            WHERE {where_sql}
            ORDER BY created_at DESC, id DESC
            """,
            params,
        ).fetchall()
    finally:
        conn.close()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "Transaction ID",
            "Amount ($)",
            "Transaction Time (s)",
            "Prediction Result",
            "Fraud Probability (%)",
            "Model Confidence (%)",
            "Risk Level",
            "Alert Status",
            "Reviewed By",
            "Reviewed At",
            "Created At",
        ]
    )
    for row in rows:
        writer.writerow(
            [
                row["transaction_id"],
                f"{row['amount']:.2f}",
                f"{row['transaction_time']:.2f}",
                row["prediction"],
                f"{row['fraud_probability']:.2f}",
                f"{row['confidence']:.2f}",
                row["risk_level"],
                row["alert_status"],
                row["reviewed_by"] or "",
                row["reviewed_at"] or "",
                row["created_at"],
            ]
        )

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@main_bp.route("/api/reports/export-pdf", methods=["GET"])
@login_required
def api_export_pdf():
    """Generate and download a formatted PDF report (all, fraud, or genuine)."""
    report_type = (request.args.get("type") or "all").strip().lower()
    query_args = request.args.to_dict()

    if report_type == "fraud":
        query_args["status"] = "Fraudulent"
        title = "Fraud Transactions Report"
        filename = "fraud_transactions_report.pdf"
    elif report_type == "genuine":
        query_args["status"] = "Genuine"
        title = "Genuine Transactions Report"
        filename = "genuine_transactions_report.pdf"
    else:
        title = "Total Transactions Report"
        filename = "all_transactions_report.pdf"

    try:
        where_sql, params = _build_transaction_filters(query_args)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    conn = get_connection()
    try:
        rows = conn.execute(
            f"""
            SELECT transaction_id, amount, transaction_time, prediction,
                   fraud_probability, confidence, risk_level, alert_status, created_at
            FROM transactions
            WHERE {where_sql}
            ORDER BY created_at DESC, id DESC
            """,
            params,
        ).fetchall()

        all_summary_rows = conn.execute(
            "SELECT amount, prediction FROM transactions"
        ).fetchall()
    finally:
        conn.close()

    txns = [dict(r) for r in rows]
    total_all = len(all_summary_rows)
    fraud_all = sum(1 for r in all_summary_rows if r["prediction"] == "Fraudulent")
    genuine_all = total_all - fraud_all
    total_amt = sum(float(r["amount"]) for r in all_summary_rows)
    fraud_amt = sum(float(r["amount"]) for r in all_summary_rows if r["prediction"] == "Fraudulent")

    summary = {
        "total_count": total_all,
        "genuine_count": genuine_all,
        "fraud_count": fraud_all,
        "fraud_rate": round((fraud_all / total_all) * 100.0, 2) if total_all else 0.0,
        "total_amount": round(total_amt, 2),
        "fraud_amount": round(fraud_amt, 2),
    }

    pdf_bytes = generate_transaction_pdf(
        report_title=title,
        transactions=txns,
        summary=summary,
        model_metrics=ml_service.get_model_metrics(),
        generated_by=session.get("user_name") or "Fraud Analyst",
    )

    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ---------------------------------------------------------------------------
# Actual Dataset Integration & Admin Email Notification Settings
# ---------------------------------------------------------------------------


@main_bp.route("/api/dataset/status", methods=["GET"])
@admin_required
def api_dataset_status():
    """Return active training dataset status and model evaluation metrics."""
    return jsonify(ml_service.get_dataset_status())


def _retrain_message(summary: dict) -> str:
    """Explain to the admin whether the retrained model replaced the current one."""
    old_f1, new_f1 = summary["old_f1"], summary["new_f1"]
    if old_f1 is None:
        return "Model trained and saved."
    if summary["saved"]:
        return f"New model saved: F1-score improved from {old_f1:.4f} to {new_f1:.4f}."
    return (
        f"Current model kept: the new model's F1-score ({new_f1:.4f}) is not higher than "
        f"the current one ({old_f1:.4f})."
    )


@main_bp.route("/api/dataset/upload", methods=["POST"])
@admin_required
def api_dataset_upload():
    """Train on an uploaded dataset; adopt the dataset and model only if F1-score improves."""
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify({"error": "Please select a Kaggle creditcard.csv file to upload."}), 400
    if not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Dataset file must be a .csv file."}), 400

    os.makedirs(Config.DATA_DIR, exist_ok=True)
    temp_path = f"{Config.KAGGLE_DATASET_PATH}.{uuid.uuid4().hex}.tmp"

    try:
        file.save(temp_path)
        validate_dataset_columns(pd.read_csv(temp_path, nrows=20))
        summary = ml_service.retrain(temp_path, os.path.basename(file.filename))
        if summary["saved"]:
            os.replace(temp_path, Config.KAGGLE_DATASET_PATH)
    except Exception as exc:
        return jsonify({"error": f"Dataset integration failed: {exc}"}), 400
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    message = _retrain_message(summary)
    if not summary["saved"]:
        message += " The uploaded dataset was discarded."
    return jsonify(
        {"message": message, "saved": summary["saved"], "status": ml_service.get_dataset_status()}
    )


@main_bp.route("/api/dataset/retrain", methods=["POST"])
@admin_required
def api_dataset_retrain():
    """Retrain on the active dataset; the model is replaced only if F1-score improves."""
    try:
        summary = ml_service.retrain()
    except Exception as exc:
        return jsonify({"error": f"Retraining failed: {exc}"}), 500

    return jsonify(
        {
            "message": _retrain_message(summary),
            "saved": summary["saved"],
            "status": ml_service.get_dataset_status(),
        }
    )


@main_bp.route("/api/notifications/settings", methods=["GET", "POST"])
@admin_required
def api_notification_settings():
    """Get or update admin email notification settings and email delivery logs."""
    if request.method == "GET":
        return jsonify(
            {
                "settings": get_notification_settings(mask_password=True),
                "logs": get_email_logs(limit=30),
            }
        )

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload."}), 400

    try:
        updated = save_notification_settings(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(
        {
            "message": "Email notification settings saved.",
            "settings": updated,
            "logs": get_email_logs(limit=30),
        }
    )


@main_bp.route("/api/notifications/test", methods=["POST"])
@admin_required
def api_notification_test():
    """Trigger a test admin fraud alert email and return updated logs."""
    result = send_test_email()
    return jsonify({"result": result, "logs": get_email_logs(limit=30)})
