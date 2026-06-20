from fastapi import APIRouter, Depends, HTTPException, status, Request
from sqlalchemy.orm import Session
from app.db.session import get_db
from app.db import crud
from app.auth.schemas import UserCreate, UserLogin, Token
from app.auth.security import hash_password, verify_password, create_access_token
from app.core.limits import AUTH_RATE_LIMIT,limiter

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/signup",
    response_model=Token,
)
@limiter.limit(
    AUTH_RATE_LIMIT
)
def signup(request: Request,payload: UserCreate, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()

    user = crud.get_user_by_email(
        db,
        email,
    )
    if user:
        raise HTTPException(status_code=400, detail="Email already registered")

    hashed = hash_password(payload.password)
    user = crud.create_user(db, email, hashed)

    token = create_access_token({
        "sub": str(user.id),
        "role": "admin" if user.is_admin else "user",
        "active": user.is_active,
    })
    return {"access_token": token}


@router.post("/login", response_model=Token)
@limiter.limit(
    AUTH_RATE_LIMIT
)
def login(request: Request,payload: UserLogin, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    user = crud.get_user_by_email(
        db,
        email,
    )
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = create_access_token({
        "sub": str(user.id),
        "role": "admin" if user.is_admin else "user",
        "active": user.is_active,
    })
    return {"access_token": token}
