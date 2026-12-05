"""
Darra AI -- user accounts for the personal website (username + password, SQLite).

Security in short
  * passwords: PBKDF2-HMAC-SHA256, 200,000 rounds, a random 16-byte salt per user; the password itself is never stored
  * login: a random token (32 bytes) is returned once; only its SHA-256 is stored, valid for 30 days
  * every /api/me call needs "Authorization: Bearer <token>" and only ever touches that user's rows
  * 5 wrong passwords for a username from one visitor -> wait 15 minutes
"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
from collections import defaultdict, deque
from typing import List, Optional

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from darra import db

router = APIRouter(prefix="/api")

ROUNDS = 200_000
SESSION_DAYS = 30
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,30}$")
MAX_FAILS, FAIL_WINDOW = 5, 15 * 60
_fails: dict = defaultdict(deque)


# ---------------------------------------------------------------------------- helpers
def hash_password(password: str, salt: bytes | None = None):
    salt = salt or secrets.token_bytes(16)
    h = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ROUNDS)
    return h.hex(), salt.hex()


def check_password(password: str, stored_hash: str, salt_hex: str) -> bool:
    h, _ = hash_password(password, bytes.fromhex(salt_hex))
    return hmac.compare_digest(h, stored_hash)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _new_session(con, user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    t = db.now()
    con.execute("DELETE FROM sessions WHERE expires_at < ?", (t,))
    con.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)", (_token_hash(token), user_id, t, t + SESSION_DAYS * 86400))
    return token


def _client(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")


def current_user(con, authorization: Optional[str]):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Please log in.")
    row = con.execute("SELECT u.id, u.username FROM sessions s JOIN users u ON u.id = s.user_id "
                      "WHERE s.token_hash = ? AND s.expires_at > ?",
                      (_token_hash(authorization[7:].strip()), db.now())).fetchone()
    if not row:
        raise HTTPException(401, "Your session has ended. Please log in again.")
    return row


def _me(con, user):
    p = con.execute("SELECT * FROM profiles WHERE user_id = ?", (user["id"],)).fetchone()
    profile = None
    if p:
        profile = {"age": p["age"], "dependents": p["dependents"], "income": p["income"], "instalments": p["instalments"],
                   "living": p["living"], "savings": p["savings"], "late1": p["late1"], "late2": p["late2"],
                   "late3": p["late3"], "hasCard": bool(p["has_card"]), "limit": p["card_limit"]}
    months = [{"key": r["month_key"], "bill": r["bill"], "paid": r["paid"], "status": r["status"]}
              for r in con.execute("SELECT * FROM months WHERE user_id = ? ORDER BY month_key", (user["id"],))]
    return {"username": user["username"], "profile": profile, "months": months[-6:]}


# ---------------------------------------------------------------------------- schemas
class Credentials(BaseModel):
    username: str = Field(..., min_length=3, max_length=30)
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("username")
    @classmethod
    def _name(cls, v):
        v = v.strip()
        if not USERNAME_RE.match(v):
            raise ValueError("username: 3-30 characters, letters, numbers, _ . - only")
        return v


class MonthIn(BaseModel):
    key: str = Field(..., pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    bill: float = Field(..., ge=0)
    paid: float = Field(..., ge=0)
    status: int = Field(..., ge=-2, le=8)


class ProfileIn(BaseModel):
    age: float = Field(..., ge=18, le=100)
    dependents: int = Field(0, ge=0, le=20)
    income: float = Field(..., gt=0)
    instalments: float = Field(0, ge=0)
    living: float = Field(0, ge=0)
    savings: float = Field(0, ge=0)
    late1: int = Field(0, ge=0, le=20)
    late2: int = Field(0, ge=0, le=20)
    late3: int = Field(0, ge=0, le=20)
    hasCard: bool = False
    limit: float = Field(0, ge=0)
    months: Optional[List[MonthIn]] = Field(None, description="if given, replaces the saved card months")


# ---------------------------------------------------------------------------- endpoints
@router.post("/auth/signup")
def signup(c: Credentials):
    con = db.connect()
    try:
        if con.execute("SELECT 1 FROM users WHERE username = ?", (c.username,)).fetchone():
            raise HTTPException(409, "This username is taken. Please choose another one.")
        h, salt = hash_password(c.password)
        cur = con.execute("INSERT INTO users (username, password_hash, salt, created_at) VALUES (?, ?, ?, ?)",
                          (c.username, h, salt, db.now()))
        token = _new_session(con, cur.lastrowid)
        con.commit()
        return {"token": token, "username": c.username}
    finally:
        con.close()


@router.post("/auth/login")
def login(c: Credentials, request: Request):
    key = (_client(request), c.username.lower())
    q, t = _fails[key], time.monotonic()
    while q and t - q[0] > FAIL_WINDOW:
        q.popleft()
    if len(q) >= MAX_FAILS:
        raise HTTPException(429, "Too many wrong passwords. Please wait 15 minutes and try again.")
    con = db.connect()
    try:
        u = con.execute("SELECT * FROM users WHERE username = ?", (c.username,)).fetchone()
        if not u or not check_password(c.password, u["password_hash"], u["salt"]):
            q.append(t)
            raise HTTPException(401, "Wrong username or password.")
        q.clear()
        token = _new_session(con, u["id"])
        con.commit()
        return {"token": token, "username": u["username"]}
    finally:
        con.close()


@router.post("/auth/logout")
def logout(authorization: Optional[str] = Header(None)):
    con = db.connect()
    try:
        if authorization and authorization.lower().startswith("bearer "):
            con.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(authorization[7:].strip()),))
            con.commit()
        return {"ok": True}
    finally:
        con.close()


@router.get("/me")
def me(authorization: Optional[str] = Header(None)):
    con = db.connect()
    try:
        return _me(con, current_user(con, authorization))
    finally:
        con.close()


@router.put("/me/profile")
def save_profile(p: ProfileIn, authorization: Optional[str] = Header(None)):
    con = db.connect()
    try:
        u = current_user(con, authorization)
        t = db.now()
        con.execute("""INSERT INTO profiles (user_id, age, dependents, income, instalments, living, savings, late1, late2,
                       late3, has_card, card_limit, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(user_id) DO UPDATE SET age=excluded.age, dependents=excluded.dependents,
                       income=excluded.income, instalments=excluded.instalments, living=excluded.living,
                       savings=excluded.savings, late1=excluded.late1, late2=excluded.late2, late3=excluded.late3,
                       has_card=excluded.has_card, card_limit=excluded.card_limit, updated_at=excluded.updated_at""",
                    (u["id"], p.age, p.dependents, p.income, p.instalments, p.living, p.savings, p.late1, p.late2,
                     p.late3, int(p.hasCard), p.limit if p.hasCard else 0, t))
        if p.months is not None:
            con.execute("DELETE FROM months WHERE user_id = ?", (u["id"],))
            for m in p.months:
                con.execute("INSERT INTO months VALUES (?, ?, ?, ?, ?, ?)", (u["id"], m.key, m.bill, m.paid, m.status, t))
        con.commit()
        return _me(con, u)
    finally:
        con.close()


@router.put("/me/months")
def save_month(m: MonthIn, authorization: Optional[str] = Header(None)):
    """Monthly check-in: add or replace one month."""
    con = db.connect()
    try:
        u = current_user(con, authorization)
        con.execute("""INSERT INTO months VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(user_id, month_key)
                       DO UPDATE SET bill=excluded.bill, paid=excluded.paid, status=excluded.status, updated_at=excluded.updated_at""",
                    (u["id"], m.key, m.bill, m.paid, m.status, db.now()))
        con.commit()
        return _me(con, u)
    finally:
        con.close()


@router.delete("/me")
def delete_account(authorization: Optional[str] = Header(None)):
    """Delete the account and everything saved for it (profile, months, sessions)."""
    con = db.connect()
    try:
        u = current_user(con, authorization)
        con.execute("DELETE FROM users WHERE id = ?", (u["id"],))   # ON DELETE CASCADE removes the rest
        con.commit()
        return {"deleted": True}
    finally:
        con.close()
