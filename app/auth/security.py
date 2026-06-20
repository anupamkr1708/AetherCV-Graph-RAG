import os
from datetime import datetime, timedelta
from typing import Optional

from jose import jwt, JWTError
from passlib.context import CryptContext
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from app.db.session import get_db
from app.db import crud, models


# =========================================================
# CONFIG
# =========================================================

SECRET_KEY = os.getenv("JWT_SECRET_KEY")

if not SECRET_KEY:
    raise RuntimeError("JWT_SECRET_KEY is not set")

ALGORITHM = "HS256"

ACCESS_TOKEN_EXPIRE_MINUTES = int(
    os.getenv(
        "ACCESS_TOKEN_EXPIRE_MINUTES",
        "1440",
    )
)

JWT_ISSUER = os.getenv(
    "JWT_ISSUER",
    "aethercv"
)

JWT_AUDIENCE = os.getenv(
    "JWT_AUDIENCE",
    "aethercv-users"
)

security = HTTPBearer(auto_error=True)

pwd_context = CryptContext(
    schemes=["argon2"],
    deprecated="auto",
)


# =========================================================
# PASSWORDS
# =========================================================

def hash_password(password: str) -> str:
    password = (
        password.encode("utf-8")[:72]
        .decode("utf-8", errors="ignore")
    )
    return pwd_context.hash(password)


def verify_password(
    plain_password: str,
    hashed_password: str
) -> bool:
    plain_password = (
        plain_password.encode("utf-8")[:72]
        .decode("utf-8", errors="ignore")
    )

    return pwd_context.verify(
        plain_password,
        hashed_password,
    )


# =========================================================
# JWT
# =========================================================

def create_access_token(
    data: dict,
    expires_delta: Optional[timedelta] = None,
):
    now = datetime.utcnow()

    expire = now + (
        expires_delta
        or timedelta(
            minutes=ACCESS_TOKEN_EXPIRE_MINUTES
        )
    )

    payload = data.copy()

    payload.update(
        {
            "iat": now,
            "nbf": now,
            "exp": expire,
            "iss": JWT_ISSUER,
            "aud": JWT_AUDIENCE,
        }
    )

    return jwt.encode(
        payload,
        SECRET_KEY,
        algorithm=ALGORITHM,
    )


def decode_token(token: str):

    return jwt.decode(
        token,
        SECRET_KEY,
        algorithms=[ALGORITHM],
        audience=JWT_AUDIENCE,
        issuer=JWT_ISSUER,
    )


# =========================================================
# SSE TOKEN SUPPORT
# =========================================================

def get_user_from_query_token(
    token: str,
    db,
) -> models.User:

    try:

        payload = decode_token(token)

        role = payload.get("role")

        if role not in ["user", "admin"]:
            raise HTTPException(
                status_code=401,
                detail="Invalid role"
            )

        user_id = payload.get("sub")

        if not user_id:
            raise HTTPException(
                status_code=401,
                detail="Invalid token"
            )

    except JWTError:

        raise HTTPException(
            status_code=401,
            detail="Invalid token"
        )

    user = crud.get_user_by_id(
        db,
        user_id,
    )

    if not user:
        raise HTTPException(
            status_code=401,
            detail="User not found"
        )

    if not user.is_active:
        raise HTTPException(
            status_code=403,
            detail="Account disabled"
        )

    return user


# =========================================================
# AUTH USER
# =========================================================

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db=Depends(get_db),
):

    token = credentials.credentials

    try:

        payload = decode_token(token)

        role = payload.get("role")

        if role not in ["user", "admin"]:
            raise HTTPException(
                status_code=401,
                detail="Invalid role"
            )

        user_id = payload.get("sub")

        if not user_id:

            raise HTTPException(
                status_code=401,
                detail="Invalid token"
            )

    except JWTError:

        raise HTTPException(
            status_code=401,
            detail="Invalid token"
        )

    user = crud.get_user_by_id(
        db,
        user_id,
    )

    if not user:
        raise HTTPException(
            status_code=401,
            detail="User not found"
        )

    if not user.is_active:
        raise HTTPException(
            status_code=403,
            detail="Account disabled"
        )

    return user


# =========================================================
# ROLE HELPERS
# =========================================================

def require_admin(
    user=Depends(get_current_user)
):
    if not user.is_admin:

        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required"
        )

    return user


def require_active_user(
    user=Depends(get_current_user)
):
    if not user.is_active:

        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account disabled"
        )

    return user