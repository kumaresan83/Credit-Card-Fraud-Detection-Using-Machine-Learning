"""Admin email fraud notification service using SMTP with audit logging."""

from datetime import datetime
from email.message import EmailMessage
import html
import smtplib
from typing import Any

from database.db import get_connection


def get_notification_settings(mask_password: bool = False) -> dict[str, Any]:
    """Fetch the singleton admin email notification configuration from SQLite."""
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM notification_settings WHERE id = 1").fetchone()
    finally:
        conn.close()

    if row is None:
        return {
            "enabled": True,
            "admin_email": "admin@fraudguard.local",
            "smtp_host": "smtp.gmail.com",
            "smtp_port": 587,
            "smtp_user": "",
            "smtp_password": "",
            "has_password": False,
            "use_tls": True,
            "updated_at": "",
        }

    data = dict(row)
    has_pw = bool(data.get("smtp_password"))
    return {
        "enabled": bool(data.get("enabled", 1)),
        "admin_email": data.get("admin_email", ""),
        "smtp_host": data.get("smtp_host", "smtp.gmail.com"),
        "smtp_port": int(data.get("smtp_port", 587)),
        "smtp_user": data.get("smtp_user", ""),
        "smtp_password": "" if mask_password else data.get("smtp_password", ""),
        "has_password": has_pw,
        "use_tls": bool(data.get("use_tls", 1)),
        "updated_at": data.get("updated_at", ""),
    }


def save_notification_settings(payload: dict[str, Any]) -> dict[str, Any]:
    """Update admin email notification settings in SQLite."""
    current = get_notification_settings(mask_password=False)

    enabled = 1 if payload.get("enabled", True) else 0
    admin_email = str(payload.get("admin_email") or "").strip()
    smtp_host = str(payload.get("smtp_host") or "smtp.gmail.com").strip()
    try:
        smtp_port = int(payload.get("smtp_port") or 587)
    except (TypeError, ValueError) as exc:
        raise ValueError("SMTP port must be a valid integer.") from exc

    if not admin_email or "@" not in admin_email:
        raise ValueError("Please enter a valid Admin Email address.")
    if smtp_port <= 0 or smtp_port > 65535:
        raise ValueError("SMTP port must be between 1 and 65535.")

    smtp_user = str(payload.get("smtp_user") or "").strip()
    raw_password = payload.get("smtp_password")
    # Preserve existing password if blank was submitted
    smtp_password = str(raw_password) if raw_password else current.get("smtp_password", "")
    use_tls = 1 if payload.get("use_tls", True) else 0
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = get_connection()
    try:
        conn.execute(
            """
            UPDATE notification_settings
            SET enabled = ?, admin_email = ?, smtp_host = ?, smtp_port = ?,
                smtp_user = ?, smtp_password = ?, use_tls = ?, updated_at = ?
            WHERE id = 1
            """,
            (enabled, admin_email, smtp_host, smtp_port, smtp_user, smtp_password, use_tls, now_str),
        )
        conn.commit()
    finally:
        conn.close()

    return get_notification_settings(mask_password=True)


def _log_email_event(
    recipient: str,
    subject: str,
    status: str,
    detail: str,
    transaction_id: str | None = None,
    fraud_probability: float | None = None,
) -> None:
    """Persist an audit log entry for every triggered email alert."""
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO email_logs (
                recipient, subject, transaction_id, fraud_probability, status, detail, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                recipient,
                subject,
                transaction_id,
                fraud_probability,
                status,
                detail,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def get_email_logs(limit: int = 30) -> list[dict[str, Any]]:
    """Return recent admin email notification logs."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT id, recipient, subject, transaction_id, fraud_probability, status, detail, created_at
            FROM email_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def _deliver_email(
    settings: dict[str, Any],
    subject: str,
    plain_body: str,
    html_body: str,
    transaction_id: str | None = None,
    fraud_probability: float | None = None,
    recipient: str | None = None,
    respect_enabled: bool = True,
) -> dict[str, Any]:
    """Send email over SMTP when configured, or record a Simulated log entry otherwise.

    recipient defaults to the admin address; respect_enabled=False sends even when
    fraud alert emails are switched off (used for account emails like password reset).
    """
    recipient = (recipient or settings.get("admin_email", "")).strip()
    if respect_enabled and not settings.get("enabled"):
        return {
            "status": "Disabled",
            "detail": "Admin email notifications are currently disabled.",
            "recipient": recipient,
        }

    if not settings.get("smtp_user") or not settings.get("smtp_password"):
        detail = (
            "SMTP sender credentials not configured; alert recorded in Email Notification Log "
            "(configure SMTP username & app password in Settings to send live emails)."
        )
        _log_email_event(recipient, subject, "Simulated", detail, transaction_id, fraud_probability)
        return {"status": "Simulated", "detail": detail, "recipient": recipient}

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = settings["smtp_user"]
    msg["To"] = recipient
    msg.set_content(plain_body)
    msg.add_alternative(html_body, subtype="html")

    try:
        with smtplib.SMTP(settings["smtp_host"], int(settings["smtp_port"]), timeout=10) as server:
            if settings.get("use_tls"):
                server.starttls()
            server.login(settings["smtp_user"], settings["smtp_password"])
            server.send_message(msg)
        detail = f"Delivered via {settings['smtp_host']}:{settings['smtp_port']}."
        _log_email_event(recipient, subject, "Sent", detail, transaction_id, fraud_probability)
        return {"status": "Sent", "detail": detail, "recipient": recipient}
    except Exception as exc:
        detail = f"SMTP delivery failed: {exc}"
        _log_email_event(recipient, subject, "Failed", detail, transaction_id, fraud_probability)
        return {"status": "Failed", "detail": detail, "recipient": recipient}


def send_fraud_alert_email(txn_summary: dict[str, Any]) -> dict[str, Any]:
    """Send an admin notification email when a single transaction is predicted as Fraudulent."""
    settings = get_notification_settings(mask_password=False)
    txn_id = txn_summary.get("transaction_id", "Unknown")
    amount = float(txn_summary.get("amount", 0.0))
    prob = float(txn_summary.get("fraud_probability", 0.0))
    risk = txn_summary.get("risk_level", "High")
    created_at = txn_summary.get("created_at", "")
    explanation = txn_summary.get("explanation") or {}
    summary_text = explanation.get("summary_text", "Inspect transaction details in Credit Card Fraud Detection.")

    subject = f"[Credit Card Fraud Detection Alert] Fraudulent Transaction {txn_id} ({prob:.1f}% Risk)"
    plain_body = (
        f"Fraudulent Transaction Detected\n\n"
        f"Transaction ID: {txn_id}\n"
        f"Amount: ${amount:,.2f}\n"
        f"Fraud Probability: {prob:.2f}%\n"
        f"Risk Level: {risk}\n"
        f"Detected At: {created_at}\n"
        f"AI Explanation: {summary_text}\n\n"
        f"Please review this alert in the Fraud Alerts queue."
    )
    html_body = f"""
    <div style="font-family: Segoe UI, Arial, sans-serif; color: #0f2544; max-width: 600px;">
        <div style="background:#b42318; color:#ffffff; padding:14px 18px; border-radius:8px 8px 0 0;">
            <h2 style="margin:0; font-size:18px;">Fraudulent Transaction Alert</h2>
        </div>
        <div style="border:1px solid #d9e6fa; border-top:none; padding:18px; border-radius:0 0 8px 8px;">
            <p style="margin-top:0;">A credit card transaction was flagged as <strong>Fraudulent</strong>.</p>
            <table style="width:100%; border-collapse:collapse; font-size:14px;">
                <tr><td style="padding:6px 0; color:#526580;">Transaction ID</td><td style="font-weight:bold;">{html.escape(str(txn_id))}</td></tr>
                <tr><td style="padding:6px 0; color:#526580;">Amount</td><td style="font-weight:bold;">${amount:,.2f}</td></tr>
                <tr><td style="padding:6px 0; color:#526580;">Fraud Probability</td><td style="font-weight:bold; color:#b42318;">{prob:.2f}%</td></tr>
                <tr><td style="padding:6px 0; color:#526580;">Risk Level</td><td style="font-weight:bold;">{html.escape(str(risk))}</td></tr>
                <tr><td style="padding:6px 0; color:#526580;">Timestamp</td><td>{html.escape(str(created_at))}</td></tr>
            </table>
            <p style="margin-top:14px; padding:10px; background:#f4f8ff; border-radius:6px; font-size:13px;">
                <strong>Explainable AI Summary:</strong> {html.escape(str(summary_text))}
            </p>
        </div>
    </div>
    """
    return _deliver_email(settings, subject, plain_body, html_body, txn_id, prob)


def send_batch_fraud_alert_email(flagged_txns: list[dict[str, Any]]) -> dict[str, Any]:
    """Send one consolidated admin alert email for suspicious transactions in a CSV batch."""
    settings = get_notification_settings(mask_password=False)
    count = len(flagged_txns)
    max_prob = max((float(t.get("fraud_probability", 0)) for t in flagged_txns), default=0.0)
    subject = f"[Credit Card Fraud Detection Batch Alert] {count} Fraudulent Transaction(s) Detected in CSV Upload"

    lines = [f"- {t['transaction_id']}: ${t['amount']:,.2f} ({t['fraud_probability']:.1f}% risk, {t['risk_level']})" for t in flagged_txns[:15]]
    plain_body = (
        f"Batch CSV Fraud Alert Summary\n\n"
        f"Total Flagged Transactions: {count}\n"
        + "\n".join(lines)
        + ("\n...and more in Fraud Alerts." if count > 15 else "")
    )
    rows_html = "".join(
        f"<tr><td style='padding:6px; border-bottom:1px solid #ebf2fc;'>{html.escape(str(t['transaction_id']))}</td>"
        f"<td style='padding:6px; border-bottom:1px solid #ebf2fc;'>${t['amount']:,.2f}</td>"
        f"<td style='padding:6px; border-bottom:1px solid #ebf2fc; color:#b42318; font-weight:bold;'>{t['fraud_probability']:.1f}%</td>"
        f"<td style='padding:6px; border-bottom:1px solid #ebf2fc;'>{html.escape(str(t['risk_level']))}</td></tr>"
        for t in flagged_txns[:15]
    )
    html_body = f"""
    <div style="font-family: Segoe UI, Arial, sans-serif; color:#0f2544; max-width:620px;">
        <div style="background:#b42318; color:#ffffff; padding:14px 18px; border-radius:8px 8px 0 0;">
            <h2 style="margin:0; font-size:18px;">Batch CSV Upload: {count} Fraud Alert(s)</h2>
        </div>
        <div style="border:1px solid #d9e6fa; border-top:none; padding:18px; border-radius:0 0 8px 8px;">
            <table style="width:100%; border-collapse:collapse; font-size:13px;">
                <thead>
                    <tr style="background:#eaf2ff; text-align:left;">
                        <th style="padding:6px;">Transaction ID</th>
                        <th style="padding:6px;">Amount</th>
                        <th style="padding:6px;">Fraud %</th>
                        <th style="padding:6px;">Risk</th>
                    </tr>
                </thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>
    </div>
    """
    return _deliver_email(settings, subject, plain_body, html_body, f"BATCH-{count}-ALERTS", max_prob)


def send_password_reset_email(to_email: str, full_name: str, reset_link: str) -> dict[str, Any]:
    """Email a time-limited password reset link to a user (the link is never logged)."""
    settings = get_notification_settings(mask_password=False)
    subject = "[Credit Card Fraud Detection] Password Reset Request"
    plain_body = (
        f"Hello {full_name},\n\n"
        f"We received a request to reset your Credit Card Fraud Detection password.\n"
        f"Open this link within 30 minutes to choose a new password:\n\n{reset_link}\n\n"
        f"If you did not request this, you can ignore this email; your password will not change."
    )
    html_body = f"""
    <div style="font-family: Segoe UI, Arial, sans-serif; color:#0f2544; max-width:560px;">
        <p>Hello {html.escape(full_name)},</p>
        <p>We received a request to reset your Credit Card Fraud Detection password. This link expires in 30 minutes:</p>
        <p><a href="{html.escape(reset_link)}" style="background:#1d63dc; color:#ffffff; padding:10px 16px;
            border-radius:6px; text-decoration:none; display:inline-block;">Reset Password</a></p>
        <p style="font-size:13px; color:#526580;">If you did not request this, ignore this email; your password will not change.</p>
    </div>
    """
    return _deliver_email(
        settings, subject, plain_body, html_body, "PASSWORD-RESET", None,
        recipient=to_email, respect_enabled=False,
    )


def send_test_email() -> dict[str, Any]:
    """Send a test email to verify admin SMTP configuration."""
    settings = get_notification_settings(mask_password=False)
    subject = "[Credit Card Fraud Detection] Test Admin Notification"
    plain_body = "This is a test notification from Credit Card Fraud Detection."
    html_body = "<p>This is a <strong>test notification</strong> from Credit Card Fraud Detection.</p>"
    return _deliver_email(settings, subject, plain_body, html_body, "TEST-EMAIL", 0.0)

