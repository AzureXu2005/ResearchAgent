"""Opaque, revocable HttpOnly sessions with Argon2 password hashing."""

import hashlib
import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import timedelta

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from research_agent.models import LoginSession, User, now

router = APIRouter(prefix="/api/auth", tags=["authentication"])
hasher = PasswordHasher()
# Always verify a hash for unknown accounts too.
dummy_hash = hasher.hash(secrets.token_urlsafe(32))
COOKIE = "research_session"


def database(request: Request):
    with request.app.state.session_factory() as session:
        yield session


def current_user(request: Request, db: Session = Depends(database)) -> User:
    token = request.cookies.get(COOKIE, "")
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    login = db.get(LoginSession, token_hash)
    if not login or login.expires_at <= now():
        raise HTTPException(401, "请先登录")
    user = db.get(User, login.user_id)
    if not user:
        raise HTTPException(401, "登录已失效")
    return user


class AuthLimiter:
    """Single-process login throttle; local runtime only, bounded key count."""

    def __init__(self):
        self.attempts = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key: str):
        with self.lock:
            cutoff = time.monotonic() - 60
            if len(self.attempts) > 10000:
                self.attempts = defaultdict(
                    deque, {k: v for k, v in self.attempts.items() if v and v[-1] > cutoff}
                )
            hits = self.attempts[key]
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= 15:
                raise HTTPException(429, "操作过于频繁，请一分钟后再试")
            hits.append(time.monotonic())


class RegisterInput(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)
    name: str = Field(min_length=1, max_length=80)


class LoginInput(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


def public_user(user: User):
    return {"id": user.id, "email": user.email, "name": user.name}


def login_response(user: User, request: Request, response: Response, db: Session):
    settings = request.app.state.settings
    old_token = request.cookies.get(COOKIE, "")
    if old_token:
        db.execute(
            delete(LoginSession).where(
                LoginSession.token_hash == hashlib.sha256(old_token.encode()).hexdigest()
            )
        )
    db.execute(delete(LoginSession).where(LoginSession.expires_at <= now()))
    token = secrets.token_urlsafe(48)
    db.add(
        LoginSession(
            token_hash=hashlib.sha256(token.encode()).hexdigest(),
            user_id=user.id,
            expires_at=now() + timedelta(days=settings.session_days),
        )
    )
    db.commit()
    response.set_cookie(
        COOKIE,
        token,
        httponly=True,
        secure=settings.secure_cookies,
        samesite="lax",
        max_age=settings.session_days * 86400,
        path="/api",
    )
    return public_user(user)


def throttle(request: Request):
    # Never trust a client-supplied X-Forwarded-For in this local service.
    request.app.state.auth_limiter.check(request.client.host if request.client else "unknown")


@router.post("/register", status_code=201)
def register(
    body: RegisterInput, request: Request, response: Response, db: Session = Depends(database)
):
    throttle(request)
    if not body.name.strip():
        raise HTTPException(422, "姓名不能为空")
    user = User(
        email=str(body.email).lower(),
        name=body.name.strip(),
        password_hash=hasher.hash(body.password),
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "该邮箱已注册") from None
    return login_response(user, request, response, db)


@router.post("/login")
def login(body: LoginInput, request: Request, response: Response, db: Session = Depends(database)):
    throttle(request)
    user = db.scalar(select(User).where(User.email == str(body.email).lower()))
    try:
        hasher.verify(user.password_hash if user else dummy_hash, body.password)
    except (VerificationError, InvalidHashError):
        raise HTTPException(401, "邮箱或密码不正确") from None
    if not user:
        raise HTTPException(401, "邮箱或密码不正确")
    return login_response(user, request, response, db)


@router.get("/me")
def me(user: User = Depends(current_user)):
    return public_user(user)


@router.post("/logout")
def logout(request: Request, response: Response, db: Session = Depends(database)):
    token = request.cookies.get(COOKIE, "")
    db.execute(
        delete(LoginSession).where(
            LoginSession.token_hash == hashlib.sha256(token.encode()).hexdigest()
        )
    )
    db.commit()
    response.delete_cookie(COOKIE, path="/api")
    return {"ok": True}
