from slowapi import Limiter
from slowapi.util import get_remote_address


# ---------- Rate Limiter ----------

limiter = Limiter(
    key_func=get_remote_address
)


# ---------- Usage Limits ----------

FREE_DAILY_QUERIES = 20
FREE_DAILY_TOKENS = 50_000


# ---------- Auth Protection ----------

AUTH_RATE_LIMIT = "5/minute"