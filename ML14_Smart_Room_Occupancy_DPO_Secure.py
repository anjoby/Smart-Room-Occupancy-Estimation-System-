"""ML14 Smart Room Occupancy — single-file, multi-company DPO-controlled app.

Roles:
  ADMIN: configured by MANAGER_EMAIL; creates companies and appoints DPOs.
  DPO: manages (approve/reject/revoke) workers for their own company only.
  WORKER: can view company data only after their DPO approves the request.

Run:
  pip install streamlit pandas numpy scikit-learn joblib
  streamlit run ML14_Smart_Room_Occupancy_DPO_Secure.py

Required environment variables:
  MANAGER_EMAIL, OTP_HASH_SECRET (32+ chars), SMTP_EMAIL, SMTP_APP_PASSWORD
Optional:
  SMTP_HOST, SMTP_PORT, ML14_CSV_PATH, ML14_COMPANY_DATA_DIR,
  ML14_MODEL_DIR, ML14_DB_PATH, ALLOW_SHARED_DEMO_DATA

Company-specific CSVs:
  company_data/company_1/Occupancy_Estimation.csv
  company_data/company_2/Occupancy_Estimation.csv

The shared ML14 CSV fallback is for demonstration only. Set
ALLOW_SHARED_DEMO_DATA=false for production and supply a separate CSV for each
company. The sample dataset is historical, not live sensor data.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import smtplib
import sqlite3
import ssl
import time
from email.message import EmailMessage
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------- Configuration ----------------
APP_DIR = Path(__file__).resolve().parent
DEMO_CSV = Path(os.getenv("ML14_CSV_PATH", str(APP_DIR / "Occupancy_Estimation.csv")))
COMPANY_DATA_DIR = Path(os.getenv("ML14_COMPANY_DATA_DIR", str(APP_DIR / "company_data")))
MODEL_DIR = Path(os.getenv("ML14_MODEL_DIR", str(APP_DIR / "company_models")))
DB_PATH = Path(os.getenv("ML14_DB_PATH", str(APP_DIR / "ml14_users.sqlite3")))
MANAGER_EMAIL = os.getenv("MANAGER_EMAIL", "").strip().lower()
OTP_SECRET = os.getenv("OTP_HASH_SECRET", "")
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "465"))
SMTP_EMAIL = os.getenv("SMTP_EMAIL", "").strip()
SMTP_APP_PASSWORD = os.getenv("SMTP_APP_PASSWORD", "").strip()
ALLOW_SHARED_DEMO = os.getenv("ALLOW_SHARED_DEMO_DATA", "true").lower() in {"1", "true", "yes", "on"}
OTP_TTL, OTP_COOLDOWN, OTP_MAX_ATTEMPTS = 300, 60, 5
SESSION_IDLE_LIMIT = 30 * 60
SENSOR_REFRESH = 32
ADMIN, DPO, WORKER = "ADMIN", "DPO", "WORKER"
ACTIVE, PENDING, REVOKED = "ACTIVE", "PENDING", "REVOKED"
RANDOM_STATE = 42

st.set_page_config(page_title="ML14 Smart Room Occupancy", page_icon="🏢", layout="wide")

# ---------------- Database and audit ----------------
def db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=20)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con


def audit(con, company_id, actor, target, action, details=""):
    con.execute("""INSERT INTO access_audit
        (company_id, actor_email, target_email, action, details)
        VALUES (?, ?, ?, ?, ?)""",
        (company_id, str(actor).lower(), str(target).lower() if target else None,
         action, str(details)[:1000]))


def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS companies (
            company_id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_name TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        con.execute("""CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            company_id INTEGER,
            role TEXT NOT NULL CHECK(role IN ('ADMIN','DPO','WORKER')),
            status TEXT NOT NULL DEFAULT 'PENDING'
                CHECK(status IN ('ACTIVE','PENDING','REVOKED')),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            approved_by TEXT, approved_at TEXT,
            FOREIGN KEY(company_id) REFERENCES companies(company_id))""")
        con.execute("""CREATE TABLE IF NOT EXISTS access_audit (
            audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id INTEGER, actor_email TEXT NOT NULL, target_email TEXT,
            action TEXT NOT NULL, details TEXT DEFAULT '',
            event_time TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        con.execute("""CREATE UNIQUE INDEX IF NOT EXISTS one_active_dpo_per_company
            ON users(company_id) WHERE role='DPO' AND status='ACTIVE' AND company_id IS NOT NULL""")

        # Safe migration from the old authorised_users allow-list: no old user
        # retains automatic access; they become unassigned PENDING workers.
        table = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='authorised_users'").fetchone()
        if table:
            for row in con.execute("SELECT email FROM authorised_users").fetchall():
                email = str(row["email"]).strip().lower()
                if email and email != MANAGER_EMAIL:
                    con.execute("INSERT OR IGNORE INTO users(email,role,status) VALUES (?, 'WORKER','PENDING')", (email,))
        if MANAGER_EMAIL:
            con.execute("""INSERT INTO users(email,company_id,role,status)
                VALUES (?,NULL,'ADMIN','ACTIVE')
                ON CONFLICT(email) DO UPDATE SET company_id=NULL, role='ADMIN', status='ACTIVE'""",
                (MANAGER_EMAIL,))


def user_by_email(email: str) -> Optional[dict]:
    with db() as con:
        row = con.execute("SELECT * FROM users WHERE email=? COLLATE NOCASE", (email.strip().lower(),)).fetchone()
    return dict(row) if row else None


def companies() -> list[dict]:
    with db() as con:
        rows = con.execute("""SELECT c.company_id,c.company_name,c.created_at,
            (SELECT u.email FROM users u WHERE u.company_id=c.company_id
             AND u.role='DPO' AND u.status='ACTIVE' LIMIT 1) AS dpo_email
            FROM companies c ORDER BY c.company_name COLLATE NOCASE""").fetchall()
    return [dict(x) for x in rows]


def company_name(cid: int) -> Optional[str]:
    with db() as con:
        row = con.execute("SELECT company_name FROM companies WHERE company_id=?", (int(cid),)).fetchone()
    return row[0] if row else None


def create_company(name: str, actor: str) -> int:
    name = name.strip()
    if not 2 <= len(name) <= 120:
        raise ValueError("Company name must contain 2–120 characters.")
    with db() as con:
        a = con.execute("SELECT role,status FROM users WHERE email=? COLLATE NOCASE", (actor,)).fetchone()
        if not a or a["role"] != ADMIN or a["status"] != ACTIVE:
            raise PermissionError("Only the active System Administrator can create companies.")
        cur = con.execute("INSERT INTO companies(company_name) VALUES (?)", (name,))
        cid = int(cur.lastrowid)
        audit(con, cid, actor, None, "COMPANY_CREATED", name)
    return cid


def appoint_dpo(cid: int, email: str, actor: str):
    email, actor, cid = email.strip().lower(), actor.strip().lower(), int(cid)
    if "@" not in email or "." not in email.split("@")[-1]:
        raise ValueError("Enter a valid DPO email address.")
    with db() as con:
        con.execute("BEGIN IMMEDIATE")
        a = con.execute("SELECT role,status FROM users WHERE email=? COLLATE NOCASE", (actor,)).fetchone()
        if not a or a["role"] != ADMIN or a["status"] != ACTIVE:
            raise PermissionError("Only the active System Administrator can appoint a DPO.")
        comp = con.execute("SELECT company_name FROM companies WHERE company_id=?", (cid,)).fetchone()
        if not comp:
            raise ValueError("Company not found.")
        target = con.execute("SELECT company_id,role,status FROM users WHERE email=? COLLATE NOCASE", (email,)).fetchone()
        if target and target["role"] == ADMIN:
            raise ValueError("The System Administrator cannot also be a company DPO.")
        if target and target["company_id"] is not None and target["company_id"] != cid and target["status"] == ACTIVE:
            raise ValueError("This email already has an active role in another company.")
        old_dpos = con.execute("SELECT email FROM users WHERE company_id=? AND role='DPO' AND status='ACTIVE'", (cid,)).fetchall()
        for old in old_dpos:
            con.execute("UPDATE users SET status='REVOKED' WHERE email=? COLLATE NOCASE", (old["email"],))
            audit(con, cid, actor, old["email"], "DPO_REPLACED", "DPO appointment replaced by System Administrator.")
        if target:
            con.execute("""UPDATE users SET company_id=?,role='DPO',status='ACTIVE',
                approved_by=?,approved_at=CURRENT_TIMESTAMP WHERE email=? COLLATE NOCASE""", (cid, actor, email))
        else:
            con.execute("""INSERT INTO users(email,company_id,role,status,approved_by,approved_at)
                VALUES (?,?,'DPO','ACTIVE',?,CURRENT_TIMESTAMP)""", (email, cid, actor))
        audit(con, cid, actor, email, "DPO_APPOINTED", f"Appointed DPO for {comp['company_name']}.")


def request_worker_access(email: str, cid: int):
    email, cid = email.strip().lower(), int(cid)
    if email == MANAGER_EMAIL:
        raise PermissionError("The System Administrator cannot request worker access.")
    with db() as con:
        con.execute("BEGIN IMMEDIATE")
        comp = con.execute("SELECT company_name FROM companies WHERE company_id=?", (cid,)).fetchone()
        if not comp:
            raise ValueError("Company not found.")
        old = con.execute("SELECT company_id,role,status FROM users WHERE email=? COLLATE NOCASE", (email,)).fetchone()
        if old and old["role"] in (ADMIN, DPO):
            raise PermissionError("This email is assigned an administrative role; use the login form.")
        if old and old["status"] == ACTIVE:
            raise ValueError("This email already has active access. Use the login form.")
        if old and old["company_id"] is not None and int(old["company_id"]) != cid:
            raise PermissionError("This email is already associated with another company. Contact the System Administrator.")
        if old:
            con.execute("""UPDATE users SET company_id=?,role='WORKER',status='PENDING',
                approved_by=NULL,approved_at=NULL WHERE email=? COLLATE NOCASE""", (cid, email))
        else:
            con.execute("INSERT INTO users(email,company_id,role,status) VALUES (?,?,'WORKER','PENDING')", (email, cid))
        audit(con, cid, email, email, "WORKER_ACCESS_REQUESTED", f"Requested worker access to {comp['company_name']}.")


def require_dpo(con, actor: str, cid: int):
    row = con.execute("SELECT role,status,company_id FROM users WHERE email=? COLLATE NOCASE", (actor.strip().lower(),)).fetchone()
    if not row or row["role"] != DPO or row["status"] != ACTIVE or row["company_id"] is None or int(row["company_id"]) != int(cid):
        raise PermissionError("Only the active DPO for this company can manage its workers.")


def company_workers(cid: int, status: Optional[str] = None) -> list[dict]:
    sql = "SELECT email,status,created_at,approved_by,approved_at FROM users WHERE company_id=? AND role='WORKER'"
    args = [int(cid)]
    if status:
        sql += " AND status=?"
        args.append(status)
    sql += " ORDER BY created_at DESC,email COLLATE NOCASE"
    with db() as con:
        rows = con.execute(sql, args).fetchall()
    return [dict(x) for x in rows]


def dpo_worker_action(cid: int, target: str, actor: str, action: str):
    allowed = {"approve": (PENDING, ACTIVE, "WORKER_APPROVED"),
               "reject": (PENDING, REVOKED, "WORKER_REQUEST_REJECTED"),
               "revoke": (ACTIVE, REVOKED, "WORKER_ACCESS_REVOKED")}
    if action not in allowed:
        raise ValueError("Invalid worker action.")
    old_status, new_status, audit_action = allowed[action]
    with db() as con:
        con.execute("BEGIN IMMEDIATE")
        require_dpo(con, actor, cid)
        cur = con.execute("""UPDATE users SET status=?,approved_by=?,
            approved_at=CASE WHEN ?='ACTIVE' THEN CURRENT_TIMESTAMP ELSE approved_at END
            WHERE email=? COLLATE NOCASE AND company_id=? AND role='WORKER' AND status=?""",
            (new_status, actor.strip().lower(), new_status, target.strip().lower(), int(cid), old_status))
        if cur.rowcount != 1:
            raise ValueError("Worker account was not found in this company or its status has changed.")
        audit(con, cid, actor, target, audit_action, f"DPO action: {action}.")


def audit_rows(cid: Optional[int] = None, limit: int = 100) -> list[dict]:
    with db() as con:
        if cid is None:
            rows = con.execute("SELECT company_id,actor_email,target_email,action,details,event_time FROM access_audit ORDER BY audit_id DESC LIMIT ?", (limit,)).fetchall()
        else:
            rows = con.execute("SELECT company_id,actor_email,target_email,action,details,event_time FROM access_audit WHERE company_id=? ORDER BY audit_id DESC LIMIT ?", (int(cid), limit)).fetchall()
    return [dict(x) for x in rows]

# ---------------- Email OTP and sessions ----------------
def setup_missing() -> list[str]:
    missing = []
    if not MANAGER_EMAIL: missing.append("MANAGER_EMAIL")
    if len(OTP_SECRET) < 32: missing.append("OTP_HASH_SECRET (32+ random characters)")
    if not SMTP_EMAIL: missing.append("SMTP_EMAIL")
    if not SMTP_APP_PASSWORD: missing.append("SMTP_APP_PASSWORD")
    return missing


def send_email_otp(to_email: str, code: str, purpose: str):
    msg = EmailMessage()
    msg["Subject"] = "Your ML14 Smart Room verification code"
    msg["From"], msg["To"] = SMTP_EMAIL, to_email
    msg.set_content(f"Your ML14 {purpose} code is {code}.\n\nIt expires in 5 minutes, can be used once, and must not be shared.")
    context = ssl.create_default_context()
    if SMTP_PORT == 465:
        with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=context, timeout=20) as server:
            server.login(SMTP_EMAIL, SMTP_APP_PASSWORD)
            server.send_message(msg)
    else:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as server:
            server.starttls(context=context)
            server.login(SMTP_EMAIL, SMTP_APP_PASSWORD)
            server.send_message(msg)


def digest_otp(code: str) -> str:
    return hmac.new(OTP_SECRET.encode(), code.encode(), hashlib.sha256).hexdigest()


def clear_otp(clear_cooldown: bool = False):
    keys = ["otp_hash", "otp_expiry", "otp_attempts", "otp_mode", "otp_company_id", "otp_email"]
    if clear_cooldown:
        keys.append("otp_last_sent")
    for key in keys:
        st.session_state.pop(key, None)


def reset_login():
    clear_otp(clear_cooldown=True)
    for key in ("logged_in", "login_email", "session_last_activity", "sensor_order", "sensor_index"):
        st.session_state.pop(key, None)
    st.session_state.logged_in = False


def send_otp_request(email: str, mode: str, cid: Optional[int] = None):
    email = email.strip().lower()
    now = time.time()
    last = float(st.session_state.get("otp_last_sent", 0))
    if now - last < OTP_COOLDOWN:
        st.warning(f"Please wait {int(OTP_COOLDOWN - (now-last))} seconds before requesting another code.")
        return
    existing = user_by_email(email)
    if mode == "login":
        if not existing or existing["status"] != ACTIVE:
            st.error("No active access for this email. Use the worker access request form and wait for DPO approval.")
            return
    elif mode == "request":
        if cid is None:
            st.error("Select a company first.")
            return
        if existing and existing["status"] == ACTIVE:
            st.info("This email already has active access. Use the login form.")
            return
        if existing and existing["role"] in (ADMIN, DPO):
            st.error("This email is assigned an administrative role. Use the login form.")
            return
        if existing and existing["company_id"] is not None and int(existing["company_id"]) != int(cid):
            st.error("This email is associated with another company. Contact the System Administrator.")
            return
    else:
        st.error("Invalid OTP request.")
        return
    code = f"{secrets.randbelow(1_000_000):06d}"
    try:
        send_email_otp(email, code, "login" if mode == "login" else "worker access request")
        st.session_state.otp_email = email
        st.session_state.otp_hash = digest_otp(code)
        st.session_state.otp_expiry = now + OTP_TTL
        st.session_state.otp_attempts = 0
        st.session_state.otp_last_sent = now
        st.session_state.otp_mode = mode
        st.session_state.otp_company_id = int(cid) if cid is not None else None
        st.success(f"Verification code sent to {email}.")
    except Exception as exc:
        st.error(f"Email could not be sent. Check SMTP configuration. Details: {exc}")


def verify_otp(code: str):
    saved = st.session_state.get("otp_hash")
    if not saved:
        st.error("Request a verification code first.")
        return
    if time.time() > float(st.session_state.get("otp_expiry", 0)):
        clear_otp()
        st.error("The code expired. Request a new one.")
        return
    attempts = int(st.session_state.get("otp_attempts", 0))
    if attempts >= OTP_MAX_ATTEMPTS:
        clear_otp()
        st.error("Too many failed attempts. Request a new code.")
        return
    st.session_state.otp_attempts = attempts + 1
    valid = len(code) == 6 and code.isdigit() and hmac.compare_digest(digest_otp(code), saved)
    if not valid:
        st.error(f"Incorrect code. Attempts remaining: {OTP_MAX_ATTEMPTS-st.session_state.otp_attempts}.")
        return

    email = st.session_state.otp_email
    mode = st.session_state.otp_mode
    cid = st.session_state.get("otp_company_id")
    if mode == "request":
        try:
            request_worker_access(email, int(cid))
            clear_otp()
            st.success("Email verified. Your request is PENDING and the company's DPO must approve it before you can access occupancy data.")
        except Exception as exc:
            clear_otp()
            st.error(f"Access request failed: {exc}")
        return

    account = user_by_email(email)
    if not account or account["status"] != ACTIVE:
        clear_otp()
        st.error("Your access is no longer active. Contact the company's DPO.")
        return
    st.session_state.logged_in = True
    st.session_state.login_email = email
    st.session_state.session_last_activity = time.time()
    st.session_state.sensor_order = None
    st.session_state.sensor_index = 0
    try:
        with db() as con:
            audit(con, account["company_id"], email, email, "LOGIN_SUCCESS", f"Role: {account['role']}")
    except Exception:
        pass
    clear_otp()
    st.rerun()


def validate_session() -> Optional[dict]:
    if not st.session_state.get("logged_in"):
        return None
    email = st.session_state.get("login_email", "")
    account = user_by_email(email)
    if not account or account["status"] != ACTIVE:
        reset_login()
        st.error("Your access has been revoked or disabled. Sign in again.")
        st.stop()
    now = time.time()
    last = float(st.session_state.get("session_last_activity", now))
    if now - last > SESSION_IDLE_LIMIT:
        reset_login()
        st.warning("Your session expired after 30 minutes of inactivity. Sign in again.")
        st.stop()
    st.session_state.session_last_activity = now
    return account

# ---------------- Dataset and model ----------------
SENSOR_PREFIXES = ("S1_", "S2_", "S3_", "S4_", "S5_", "S6_", "S7_")
TIME_FEATURES = ["hour", "minute", "day_of_week", "day_of_month", "is_weekend"]


def prepare_data(frame: pd.DataFrame):
    required = {"Date", "Time", "Room_Occupancy_Count"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required dataset columns: {sorted(missing)}")
    df = frame.copy()
    df["timestamp"] = pd.to_datetime(df["Date"].astype(str).str.strip() + " " + df["Time"].astype(str).str.strip(), errors="coerce")
    df = df.dropna(subset=["timestamp", "Room_Occupancy_Count"]).drop_duplicates().sort_values("timestamp").reset_index(drop=True)
    sensors = [c for c in df.columns if c.startswith(SENSOR_PREFIXES)]
    if not sensors:
        raise ValueError("No sensor columns S1_ through S7_ were found.")
    for col in sensors:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["hour"] = df["timestamp"].dt.hour
    df["minute"] = df["timestamp"].dt.minute
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["day_of_month"] = df["timestamp"].dt.day
    df["is_weekend"] = (df["timestamp"].dt.dayofweek >= 5).astype(int)
    df["Room_Occupancy_Count"] = pd.to_numeric(df["Room_Occupancy_Count"], errors="coerce")
    df = df.dropna(subset=["Room_Occupancy_Count"])
    if df.empty:
        raise ValueError("No usable occupancy rows in this company's dataset.")
    return df, sensors, sensors + TIME_FEATURES


@st.cache_data(show_spinner="Loading occupancy dataset...")
def load_data(path: str, mtime: float):
    return prepare_data(pd.read_csv(path))


@st.cache_resource(show_spinner="Loading or training company model...")
def load_model(path: str, mtime: float, model_file: str):
    data, sensors, features = load_data(path, mtime)
    model_path = Path(model_file)
    if model_path.exists():
        try:
            candidate = joblib.load(model_path)
            old_features = getattr(candidate, "feature_names_in_", None)
            if old_features is None or list(old_features) == features:
                return candidate, sensors, features, data, "Company-specific saved model"
        except Exception:
            pass
    X = data[features].apply(pd.to_numeric, errors="coerce")
    y = data["Room_Occupancy_Count"].astype(float)
    split = max(1, int(len(data) * 0.8))
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regressor", RandomForestRegressor(n_estimators=180, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    pipeline.fit(X.iloc[:split], y.iloc[:split])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    return pipeline, sensors, features, data, "Random Forest trained from this company's CSV"


def company_csv(cid: int) -> tuple[Path, bool]:
    # cid is sourced from the authenticated DB record, never from user input.
    private_csv = COMPANY_DATA_DIR / f"company_{int(cid)}" / "Occupancy_Estimation.csv"
    if private_csv.is_file():
        return private_csv, False
    if ALLOW_SHARED_DEMO and DEMO_CSV.is_file():
        return DEMO_CSV, True
    raise FileNotFoundError(f"No company CSV found. Put it at: {private_csv}")


def make_model_input(row, sensors, features):
    now = pd.Timestamp.now()
    values = {col: pd.to_numeric(row[col], errors="coerce") for col in sensors}
    values.update({"hour": now.hour, "minute": now.minute, "day_of_week": now.dayofweek,
                   "day_of_month": now.day, "is_weekend": int(now.dayofweek >= 5)})
    return pd.DataFrame([[values.get(c, np.nan) for c in features]], columns=features)

# ---------------- UI: login ----------------
def show_login():
    st.title("🏢 ML14 Smart Room Occupancy")
    st.write("Email OTP login with company-specific DPO approval for every worker.")
    missing = setup_missing()
    if missing:
        st.error("Configure these environment variables before starting the app:")
        st.code("\n".join(missing))
        st.stop()

    all_companies = companies()
    labels = {int(c["company_id"]): c["company_name"] for c in all_companies}
    left, right = st.columns(2)
    with left:
        st.subheader("Existing account login")
        with st.form("login_request_form"):
            email = st.text_input("Work email", key="login_email_box").strip().lower()
            submitted = st.form_submit_button("Send login OTP", type="primary", use_container_width=True)
        if submitted:
            if "@" not in email or "." not in email.split("@")[-1]:
                st.error("Enter a valid email address.")
            else:
                send_otp_request(email, "login")

    with right:
        st.subheader("Request worker access")
        if not labels:
            st.info("No companies exist yet. Contact the System Administrator.")
        else:
            with st.form("worker_request_form"):
                req_email = st.text_input("Work email", key="request_email_box").strip().lower()
                cid = st.selectbox("Company", list(labels.keys()), format_func=lambda x: labels[x])
                req_submit = st.form_submit_button("Verify email and request access", use_container_width=True)
            if req_submit:
                if "@" not in req_email or "." not in req_email.split("@")[-1]:
                    st.error("Enter a valid email address.")
                else:
                    send_otp_request(req_email, "request", cid)

    if st.session_state.get("otp_hash"):
        st.divider()
        mode = st.session_state.get("otp_mode")
        if mode == "request":
            st.info(f"Enter the code sent to {st.session_state.otp_email}. Verification submits a PENDING request; it does not grant access.")
        else:
            st.info(f"Enter the 6-digit code sent to {st.session_state.otp_email}. It expires in 5 minutes.")
        with st.form("verify_otp_form"):
            code = st.text_input("One-time password", type="password", max_chars=6).strip()
            verify = st.form_submit_button("Verify code", type="primary", use_container_width=True)
        if verify:
            verify_otp(code)
    st.caption("OTP controls: single use, 5-minute expiry, 60-second resend cooldown, maximum 5 attempts.")

# ---------------- UI: System Administrator ----------------
def show_admin(account):
    st.title("🛡️ System Administrator Console")
    st.write("Create companies and appoint each company's DPO. This account does not approve workers or view occupancy data by default.")
    actor = account["email"]
    with st.container(border=True):
        st.subheader("Create company")
        with st.form("create_company_form", clear_on_submit=True):
            name = st.text_input("Company name", placeholder="Example: ABC Technologies")
            create = st.form_submit_button("Create company", type="primary")
        if create:
            try:
                cid = create_company(name, actor)
                st.success(f"Company created. Company ID: {cid}")
                st.rerun()
            except sqlite3.IntegrityError:
                st.error("A company with that name already exists.")
            except Exception as exc:
                st.error(f"Could not create company: {exc}")

    cs = companies()
    if cs:
        st.subheader("Appoint or replace company DPO")
        opts = {int(c["company_id"]): c["company_name"] for c in cs}
        with st.form("appoint_dpo_form"):
            cid = st.selectbox("Company", list(opts), format_func=lambda x: f"{opts[x]} (ID {x})")
            dpo_email = st.text_input("DPO email", placeholder="dpo@company.com").strip().lower()
            appoint = st.form_submit_button("Appoint DPO", type="primary")
        if appoint:
            try:
                appoint_dpo(cid, dpo_email, actor)
                st.success(f"{dpo_email} is now the active DPO for {opts[cid]}.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not appoint DPO: {exc}")
        st.subheader("Company directory")
        st.dataframe(pd.DataFrame([{"Company ID": c["company_id"], "Company": c["company_name"],
                                    "Active DPO": c["dpo_email"] or "Not appointed", "Created": c["created_at"]}
                                   for c in cs]), use_container_width=True, hide_index=True)

    with st.expander("Global security audit log"):
        rows = audit_rows(limit=100)
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No audit events yet.")

# ---------------- UI: Company DPO permissions ----------------
def show_dpo_tools(account):
    cid, actor = int(account["company_id"]), account["email"]
    name = company_name(cid) or f"Company {cid}"
    st.title(f"🔐 DPO Console — {name}")
    st.write("Only you, as the active DPO for this company, can approve, reject, or revoke its workers.")
    pending, active, revoked = company_workers(cid, PENDING), company_workers(cid, ACTIVE), company_workers(cid, REVOKED)
    m = st.columns(3)
    m[0].metric("Pending", len(pending)); m[1].metric("Active workers", len(active)); m[2].metric("Revoked/rejected", len(revoked))

    st.subheader("Pending worker requests")
    if not pending:
        st.info("No pending requests.")
    for item in pending:
        cols = st.columns([4, 1, 1])
        cols[0].write(f"**{item['email']}**")
        cols[0].caption(f"Requested: {item['created_at']}")
        if cols[1].button("Approve", key=f"approve_{cid}_{item['email']}", type="primary"):
            try:
                dpo_worker_action(cid, item["email"], actor, "approve"); st.success("Worker approved."); st.rerun()
            except Exception as exc: st.error(f"Approval failed: {exc}")
        if cols[2].button("Reject", key=f"reject_{cid}_{item['email']}"):
            try:
                dpo_worker_action(cid, item["email"], actor, "reject"); st.success("Request rejected."); st.rerun()
            except Exception as exc: st.error(f"Rejection failed: {exc}")

    st.subheader("Active workers")
    if not active: st.info("No active workers.")
    for item in active:
        cols = st.columns([4, 1])
        cols[0].write(item["email"])
        cols[0].caption(f"Approved by {item['approved_by'] or 'DPO'} on {item['approved_at'] or 'N/A'}")
        if cols[1].button("Revoke access", key=f"revoke_{cid}_{item['email']}"):
            try:
                dpo_worker_action(cid, item["email"], actor, "revoke"); st.success("Access revoked."); st.rerun()
            except Exception as exc: st.error(f"Revocation failed: {exc}")

    with st.expander("Rejected/revoked workers"):
        if revoked: st.dataframe(pd.DataFrame(revoked), use_container_width=True, hide_index=True)
        else: st.caption("None.")
    with st.expander("This company's audit log"):
        rows = audit_rows(cid)
        if rows: st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else: st.caption("No audit events yet.")

# ---------------- UI: Company occupancy ----------------
def show_occupancy(account):
    cid = int(account["company_id"])
    cname = company_name(cid)
    if not cname:
        st.error("Company assignment could not be verified."); st.stop()
    st.title(f"🏢 {cname} — Smart Room Occupancy")
    st.caption(f"{account['email']} | Role: {account['role']} | Company ID: {cid}")
    try:
        data_path, shared_demo = company_csv(cid)
        model_file = MODEL_DIR / f"company_{cid}_model.joblib"
        model, sensors, features, data, model_note = load_model(str(data_path), data_path.stat().st_mtime, str(model_file))
    except Exception as exc:
        st.error(f"Company dataset/model unavailable: {exc}")
        st.info(f"Place this company's CSV in: {COMPANY_DATA_DIR / f'company_{cid}'}")
        st.stop()
    if shared_demo:
        st.warning("DEMO ONLY: no company-specific CSV was found, so the shared historical ML14 sample is shown. This is not the company's real occupancy data. Set ALLOW_SHARED_DEMO_DATA=false in production.")
    else:
        st.success("Loaded company-specific occupancy data. Model file is stored separately for this company.")
    st.caption(f"Model: {model_note}. Refresh interval: {SENSOR_REFRESH} seconds.")

    @st.fragment(run_every=SENSOR_REFRESH)
    def sensor_panel():
        # Re-check authorization during periodic sensor refreshes as well as
        # full page reruns, so a DPO revocation takes effect promptly.
        live_account = user_by_email(account["email"])
        if (
            not live_account
            or live_account["status"] != ACTIVE
            or live_account["role"] != account["role"]
            or live_account["company_id"] is None
            or int(live_account["company_id"]) != cid
        ):
            reset_login()
            st.error("Your company access was revoked or changed. Please sign in again.")
            st.stop()

        order_key, index_key = f"sensor_order_{cid}", f"sensor_index_{cid}"
        if st.session_state.get(order_key) is None:
            order = np.arange(len(data)); np.random.default_rng().shuffle(order)
            st.session_state[order_key] = order.tolist(); st.session_state[index_key] = 0
        i = int(st.session_state.get(index_key, 0)) % len(data)
        row_index = st.session_state[order_key][i]
        st.session_state[index_key] = i + 1
        sample = data.iloc[int(row_index)]
        raw = float(model.predict(make_model_input(sample, sensors, features))[0])
        predicted = int(np.clip(np.rint(raw), 0, 3))
        st.subheader("Sensor readings")
        cols = st.columns(3)
        cols[0].metric("Estimated occupants", predicted)
        cols[1].metric("Regression output", f"{raw:.2f}")
        cols[2].metric("Refresh interval", "32 seconds")
        st.caption(f"Updated: {pd.Timestamp.now():%Y-%m-%d %H:%M:%S} | CSV sample {int(row_index)+1}")
        metric_cols = st.columns(4)
        for i, sensor in enumerate(sensors):
            value = pd.to_numeric(sample[sensor], errors="coerce")
            with metric_cols[i % 4]: st.metric(sensor, "N/A" if pd.isna(value) else f"{value:.2f}")
        st.warning("SAMPLE MODE: values come from CSV history, not physical live sensors. Connect a company-authenticated sensor API/MQTT feed for real-time hardware readings.")
    sensor_panel()
    with st.expander("Model notes"):
        st.write("Each company uses a separate dataset path and model artifact. The model is trained from the first 80% of that company's chronologically sorted records.")
        st.write("The demo prediction is clipped to 0–3 occupants, matching the observed range in the original ML14 sample. Evaluate each company's model on a chronological holdout before production deployment.")

# ---------------- Application entry ----------------
init_db()
if "logged_in" not in st.session_state: st.session_state.logged_in = False
st.sidebar.title("ML14 access structure")
st.sidebar.write("System Administrator → Company DPO → Approved Workers")
st.sidebar.caption("Company-scoped permissions; DPO decisions are audited.")

if not st.session_state.logged_in:
    show_login()
else:
    account = validate_session()
    cols = st.columns([5, 1])
    with cols[1]:
        if st.button("Sign out", use_container_width=True): reset_login(); st.rerun()
    if account["role"] == ADMIN:
        show_admin(account)
    elif account["role"] == DPO:
        if account["company_id"] is None: st.error("DPO account has no company assignment."); st.stop()
        show_dpo_tools(account)
        st.divider()
        show_occupancy(account)
    elif account["role"] == WORKER:
        if account["company_id"] is None: st.error("Worker account has no company assignment."); st.stop()
        show_occupancy(account)
    else:
        reset_login(); st.error("Unknown account role. Contact the System Administrator."); st.stop()
