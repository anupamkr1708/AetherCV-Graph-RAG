import time
import uuid
import logging

from fastapi import Request


logger = logging.getLogger("request_logger")


async def request_logger(
    request: Request,
    call_next,
):

    request_id = str(uuid.uuid4())

    start_time = time.time()

    response = await call_next(request)

    process_time = round(
        time.time() - start_time,
        4,
    )

    logger.info(
        "[%s] %s %s -> %s | %.4fs",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        process_time,
    )

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time"] = str(process_time)

    # --------------------------------------------------
    # SECURITY HEADERS
    # --------------------------------------------------

    response.headers["X-Frame-Options"] = "DENY"

    response.headers["X-Content-Type-Options"] = "nosniff"

    response.headers["Referrer-Policy"] = "strict-origin"

    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=()"
    )

    response.headers["Cross-Origin-Opener-Policy"] = (
        "same-origin"
    )

    return response