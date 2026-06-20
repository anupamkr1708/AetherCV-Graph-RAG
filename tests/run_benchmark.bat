@echo off
setlocal

REM ============================================================================
REM ARXIV VISION RAG AGENT - BENCHMARK LAUNCHER v3
REM
REM This script only handles Windows environment concerns.
REM All benchmark logic lives in benchmark_runner.py.
REM ============================================================================

set BASE_URL=http://127.0.0.1:8000
set EMAIL=bench3_%RANDOM%_%RANDOM%@benchmark.local
set PASSWORD=BenchPass3!

REM ---- Locate Python ----------------------------------------------------------
where python >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] python not found on PATH. Please install Python 3.8+ and retry.
    pause
    exit /b 1
)

REM ---- Ensure requests is available -------------------------------------------
python -c "import requests" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [INFO] Installing requests...
    python -m pip install requests --quiet
)

REM ---- Run benchmark ----------------------------------------------------------
echo [LAUNCHER] Starting benchmark runner...
echo [LAUNCHER] API base: %BASE_URL%
echo [LAUNCHER] Test user: %EMAIL%
echo.

python benchmark_runner.py --base-url "%BASE_URL%" --email "%EMAIL%" --password "%PASSWORD%"

echo.
echo [LAUNCHER] benchmark_runner.py exited with code %ERRORLEVEL%
pause