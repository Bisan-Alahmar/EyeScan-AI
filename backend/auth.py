"""Minimal account system for the EyeScan AI frontend (hackathon prototype).

Routes the frontend calls (see eyescan/config.js):
    POST /auth/register   JSON {name, email, password}  -> 201
    POST /auth/login      JSON {email, password}        -> sets a session cookie
    GET  /auth/me                                       -> {name, email}, 401 if not signed in
    POST /auth/logout                                   -> 204

Accounts are stored in a local SQLite file (users.db) with salted PBKDF2 password
hashes. Sessions live in memory, so everyone is signed out when the server restarts.
This is enough for a demo; it is NOT production authentication (no rate limiting,
no password reset, no HTTPS-only cookies).
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

from fastapi import APIRouter, Cookie, HTTPException, Response
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("EYESCAN_DB_PATH", BASE_DIR / "users.db"))

COOKIE_NAME = "eyescan_session"
SESSION_TTL_SECONDS = 8 * 3600
PBKDF2_ITERATIONS = 200_000
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

router = APIRouter(prefix="/auth", tags=["auth"])

# token -> (email, expiry timestamp)
_sessions: Dict[str, Tuple[str, float]] = {}


# --------------------------------------------------------------------------- #
# Storage and password helpers
# --------------------------------------------------------------------------- #
def _connect() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH)


def init_db() -> None:
    with _connect() as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS users ("
            "email TEXT PRIMARY KEY, name TEXT NOT NULL, password_hash TEXT NOT NULL)"
        )


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    return f"{salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, digest_hex = stored.split("$", 1)
        expected = bytes.fromhex(digest_hex)
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    return hmac.compare_digest(actual, expected)


def create_session(email: str) -> str:
    token = secrets.token_urlsafe(32)
    _sessions[token] = (email, time.time() + SESSION_TTL_SECONDS)
    return token


def session_email(token: Optional[str]) -> Optional[str]:
    """Return the signed-in email for a session token, or None if missing/expired."""
    if not token:
        return None
    entry = _sessions.get(token)
    if entry is None:
        return None
    email, expires = entry
    if expires < time.time():
        _sessions.pop(token, None)
        return None
    return email


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"error": code, "message": message})


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class RegisterBody(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: str = Field(max_length=254)
    password: str = Field(min_length=8, max_length=200)


class LoginBody(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=200)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@router.post("/register", status_code=201)
def register(body: RegisterBody):
    email = body.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise _error(422, "invalid_email", "Enter a valid email address.")
    try:
        with _connect() as db:
            db.execute(
                "INSERT INTO users (email, name, password_hash) VALUES (?, ?, ?)",
                (email, body.name.strip(), hash_password(body.password)),
            )
    except sqlite3.IntegrityError as exc:
        raise _error(409, "email_taken", "An account with this email already exists.") from exc
    return {"ok": True}


@router.post("/login")
def login(body: LoginBody, response: Response):
    email = body.email.strip().lower()
    with _connect() as db:
        row = db.execute(
            "SELECT name, password_hash FROM users WHERE email = ?", (email,)
        ).fetchone()

    # Same work whether or not the account exists, so timing does not reveal it.
    stored = row[1] if row else hash_password("not-a-real-password")
    valid = verify_password(body.password, stored) and row is not None
    if not valid:
        raise _error(401, "invalid_credentials", "Incorrect email or password.")

    token = create_session(email)
    response.set_cookie(
        COOKIE_NAME, token, max_age=SESSION_TTL_SECONDS,
        httponly=True, samesite="lax", secure=False,  # secure=True once served over HTTPS
    )
    return {"name": row[0], "email": email}


@router.get("/me")
def me(session: Optional[str] = Cookie(default=None, alias=COOKIE_NAME)):
    email = session_email(session)
    if email is None:
        raise _error(401, "not_authenticated", "Not signed in.")
    with _connect() as db:
        row = db.execute("SELECT name FROM users WHERE email = ?", (email,)).fetchone()
    if row is None:
        raise _error(401, "not_authenticated", "Not signed in.")
    return {"name": row[0], "email": email}


@router.post("/logout", status_code=204)
def logout(session: Optional[str] = Cookie(default=None, alias=COOKIE_NAME)):
    if session:
        _sessions.pop(session, None)
    response = Response(status_code=204)
    response.delete_cookie(COOKIE_NAME)
    return response
