"""Authentication blueprint: Login, Registration, Password Reset, Logout, and access control."""

from datetime import datetime
from functools import wraps
import re
import sqlite3

from flask import (
    Blueprint,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from markupsafe import Markup, escape
from werkzeug.security import check_password_hash, generate_password_hash

from config import Config
from database.db import get_connection

auth_bp = Blueprint("auth", __name__)

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LENGTH = 6
LOGIN_TEMPLATE = "login.html"


# ---------------------------------------------------------------------------
# Session helpers & access control
# ---------------------------------------------------------------------------


def _start_session(user) -> None:
    """Store the authenticated user's identity in a fresh session."""
    session.clear()
    session["user_id"] = user["id"]
    session["user_name"] = user["full_name"]
    session["user_email"] = user["email"]
    session["user_role"] = user["role"]
    session["is_admin"] = bool(user["is_admin"])


def _load_user(user_id: int):
    conn = get_connection()
    try:
        return conn.execute(
            "SELECT id, full_name, email, role, is_admin FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    finally:
        conn.close()


def _deny(message: str, status: int, redirect_endpoint: str):
    if request.path.startswith("/api/"):
        return jsonify({"error": message}), status
    flash(message, "warning")
    return redirect(url_for(redirect_endpoint))


def login_required(view_func):
    """Allow only logged-in users whose account still exists in the database."""

    @wraps(view_func)
    def wrapped(*args, **kwargs):
        user_id = session.get("user_id")
        if not user_id:
            return _deny("Please log in to continue.", 401, "auth.login")

        user = _load_user(user_id)
        if user is None:
            # Stale cookie (e.g. database was reset): force a fresh login
            session.clear()
            return _deny("Your session has expired. Please log in again.", 401, "auth.login")

        # Keep role/admin flag in sync with the database on every request
        session["user_name"] = user["full_name"]
        session["user_role"] = user["role"]
        session["is_admin"] = bool(user["is_admin"])
        return view_func(*args, **kwargs)

    return wrapped


def admin_required(view_func):
    """Allow only administrators (dataset management, SMTP and notification settings)."""

    @wraps(view_func)
    @login_required
    def wrapped(*args, **kwargs):
        if not session.get("is_admin"):
            return _deny("Only administrators can access this page.", 403, "main.dashboard")
        return view_func(*args, **kwargs)

    return wrapped


# ---------------------------------------------------------------------------
# Login & Registration
# ---------------------------------------------------------------------------


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """Render login/registration page and authenticate user credentials."""
    if session.get("user_id") and _load_user(session["user_id"]) is not None:
        return redirect(url_for("main.dashboard"))

    active_tab = request.args.get("tab", "login")
    if active_tab not in ("login", "register", "forgot"):
        active_tab = "login"

    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        if not email or not password:
            flash("Email and password are required.", "danger")
            return render_template(LOGIN_TEMPLATE, active_tab="login", prefill_email=email)

        conn = get_connection()
        try:
            user = conn.execute(
                "SELECT id, full_name, email, password_hash, role, is_admin FROM users WHERE email = ?",
                (email,),
            ).fetchone()
        finally:
            conn.close()

        if user is None or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password. Please try again.", "danger")
            return render_template(LOGIN_TEMPLATE, active_tab="login", prefill_email=email)

        _start_session(user)
        flash(f"Welcome back, {user['full_name']}!", "success")
        return redirect(url_for("main.dashboard"))

    return render_template(LOGIN_TEMPLATE, active_tab=active_tab)


@auth_bp.route("/register", methods=["POST"])
def register():
    """Register a new (non-admin) analyst account in SQLite."""
    full_name = (request.form.get("full_name") or "").strip()
    email = (request.form.get("email") or "").strip().lower()
    password = request.form.get("password") or ""
    confirm_password = request.form.get("confirm_password") or ""

    def fail(message: str, category: str = "danger"):
        flash(message, category)
        return render_template(
            LOGIN_TEMPLATE, active_tab="register", prefill_name=full_name, prefill_reg_email=email
        )

    if len(full_name) < 2 or len(full_name) > 80:
        return fail("Full name must be between 2 and 80 characters.")
    if not EMAIL_REGEX.match(email) or len(email) > 120:
        return fail("Please enter a valid email address.")
    if len(password) < MIN_PASSWORD_LENGTH:
        return fail(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    if password != confirm_password:
        return fail("Passwords do not match.")

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_connection()
    try:
        cursor = conn.execute(
            """
            INSERT INTO users (full_name, email, password_hash, role, is_admin, created_at)
            VALUES (?, ?, ?, 'Fraud Analyst', 0, ?)
            """,
            (full_name, email, generate_password_hash(password), now_str),
        )
        conn.commit()
        user_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        # UNIQUE(email) also covers two simultaneous registrations
        return fail("An account with this email already exists. Please sign in instead.", "warning")
    finally:
        conn.close()

    _start_session(
        {"id": user_id, "full_name": full_name, "email": email, "role": "Fraud Analyst", "is_admin": 0}
    )
    flash("Registration successful! You are now logged in.", "success")
    return redirect(url_for("main.dashboard"))


# ---------------------------------------------------------------------------
# Password Reset (email link with signed, expiring, single-use token)
# ---------------------------------------------------------------------------


def _reset_serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(current_app.config["SECRET_KEY"], salt="password-reset")


def _password_fingerprint(password_hash: str) -> str:
    """Part of the current hash: the token stops working once the password changes."""
    return password_hash[-16:]


def _user_from_reset_token(token: str):
    """Return the user for a valid, unexpired, unused reset token, else None."""
    try:
        data = _reset_serializer().loads(token, max_age=Config.PASSWORD_RESET_MAX_AGE)
    except (SignatureExpired, BadSignature):
        return None

    conn = get_connection()
    try:
        user = conn.execute(
            "SELECT id, full_name, email, password_hash FROM users WHERE id = ?", (data.get("uid"),)
        ).fetchone()
    finally:
        conn.close()

    if user is None or _password_fingerprint(user["password_hash"]) != data.get("fp"):
        return None
    return user


@auth_bp.route("/forgot-password", methods=["POST"])
def forgot_password():
    """Email a password reset link. The response never reveals whether the email exists."""
    from backend.email_service import send_password_reset_email

    email = (request.form.get("email") or "").strip().lower()
    if not EMAIL_REGEX.match(email):
        flash("Please enter a valid email address.", "danger")
        return render_template(LOGIN_TEMPLATE, active_tab="forgot")

    conn = get_connection()
    try:
        user = conn.execute(
            "SELECT id, full_name, email, password_hash FROM users WHERE email = ?", (email,)
        ).fetchone()
    finally:
        conn.close()

    if user is not None:
        token = _reset_serializer().dumps(
            {"uid": user["id"], "fp": _password_fingerprint(user["password_hash"])}
        )
        reset_link = url_for("auth.reset_password", token=token, _external=True)
        result = send_password_reset_email(user["email"], user["full_name"], reset_link)

        if result.get("status") != "Sent" and current_app.debug:
            # Development fallback: SMTP is not configured, so show the link on screen.
            # Never shown when the app runs without debug mode.
            flash(
                Markup(
                    "<strong>Development mode:</strong> email could not be sent "
                    f"({escape(result.get('status'))}). Use this reset link: "
                    f'<a href="{escape(reset_link)}">Reset password</a>'
                ),
                "info",
            )

    flash(
        "If an account exists for that email, a password reset link has been sent. "
        "The link expires in 30 minutes.",
        "success",
    )
    return redirect(url_for("auth.login"))


@auth_bp.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token: str):
    """Let the user choose a new password using a valid reset link."""
    user = _user_from_reset_token(token)
    if user is None:
        flash("This password reset link is invalid, expired, or already used. Please request a new one.", "danger")
        return redirect(url_for("auth.login", tab="forgot"))

    if request.method == "POST":
        new_password = request.form.get("new_password") or ""
        confirm_password = request.form.get("confirm_password") or ""

        if len(new_password) < MIN_PASSWORD_LENGTH:
            flash(f"New password must be at least {MIN_PASSWORD_LENGTH} characters.", "danger")
        elif new_password != confirm_password:
            flash("Passwords do not match.", "danger")
        else:
            conn = get_connection()
            try:
                conn.execute(
                    "UPDATE users SET password_hash = ? WHERE id = ?",
                    (generate_password_hash(new_password), user["id"]),
                )
                conn.commit()
            finally:
                conn.close()
            session.clear()
            flash("Password updated successfully. You can now log in with your new password.", "success")
            return redirect(url_for("auth.login"))

    return render_template(
        LOGIN_TEMPLATE, active_tab="reset", reset_token=token, reset_email=user["email"]
    )


@auth_bp.route("/logout")
def logout():
    """Log out the current user and clear session."""
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("auth.login"))
