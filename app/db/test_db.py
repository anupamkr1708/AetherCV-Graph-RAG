from app.db.session import SessionLocal
from app.db import crud

db = SessionLocal()

print("Users:", crud.get_user_by_email(db, "test@test.com"))
