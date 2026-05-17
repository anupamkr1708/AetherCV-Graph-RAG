from app.db.session import engine
from app.db.base import Base
from app.db import models

print("Creating tables...")
Base.metadata.create_all(bind=engine)
print("Done.")
